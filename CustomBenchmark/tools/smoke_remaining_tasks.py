"""Exercise additional task assets and scoring in real Isaac physics, without a policy.

Example inside the candidate image::

    python tools/smoke_remaining_tasks.py --assets-root /assets \
      --task restore_compartment_positions --output /validation/restore

The success arrangements are synthetic pose fixtures. Passing this probe proves
environment/scoring behavior, not that a model or robot policy solved the task.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _jsonable(value):
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(_jsonable(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _states(env):
    from custom_benchmark.tasks.common import bounds
    result = {}
    for name, state in env.read_states(0).items():
        result[name] = {
            "position": state.position, "quaternion": state.quaternion,
            "linear_velocity": state.linear_velocity, "angular_velocity": state.angular_velocity,
            "contacts": sorted(state.contacts), "released": state.released,
            "collision_bounds": bounds(state), "collision_vertex_count": len(state.local_vertices),
        }
    return _jsonable(result)


def _advance(native, seconds):
    """Advance real physics; never overwrite contact or success observations."""
    env = native.env
    before = native.physics_time()
    with env.reward_action_context([0]):
        for _ in range(math.ceil(seconds / env.dt)):
            env.sim_step(render=False)
        env.reward_manager.step(env_idx_list=[0])
        assessment = dict(env._assess(0))
        states = _states(env)
    after = native.physics_time()
    if after <= before:
        raise RuntimeError("Fixture sampling did not advance the real physics clock")
    return dict(physics_start_seconds=before, physics_end_seconds=after,
                diagnostic=assessment, states=states)


def _images(native, output, relative):
    import numpy as np
    from PIL import Image
    observation = native.observation()
    target = output / relative
    target.mkdir(parents=True, exist_ok=True)
    result = {}
    for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
        rgb = np.asarray(observation["vision"][camera]["color"])
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Invalid RGB image: {camera} {rgb.shape} {rgb.dtype}")
        path = target / (camera + ".png")
        Image.fromarray(rgb).save(path)
        result[camera] = dict(path=path.relative_to(output).as_posix(), shape=list(rgb.shape),
                              sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              mean=float(rgb.mean()), std=float(rgb.std()))
    return result


def _reset_case(native):
    env = native.env
    poses = {name: {"position": obj["position"], "quaternion": obj.get("quaternion", [1, 0, 0, 0])}
             for name, obj in env.spec.objects.items()}
    # Memory preview is not replayed for each evaluator fixture: goals remain
    # private and only execution objects/card poses are restored.
    poses.update(env.spec.execution_poses)
    env.set_object_poses(poses)
    env.phase = "execution"
    env.reset_evaluator()
    return _advance(native, .6)


def _execution_public_contract(native):
    """Check the policy-visible phase without copying private goals into it."""
    observation = native.observation()
    public = observation.get("additional_info", {}).get("custom_benchmark", {})
    forbidden = {"metadata", "goals", "order", "destinations", "object_states", "solution_poses"}
    return {
        "execution_instruction_selected": observation.get("instruction") == native.env.spec.instruction,
        "execution_detailed_instruction_selected": observation.get("extra_info", {}).get("detailed_instruction") == native.env.spec.instruction,
        "private_goal_fields_absent": not bool(forbidden.intersection(public)),
        "phase": public.get("phase"),
    }


def _memory_visual_evidence(task_id, initial, current):
    """Task-specific RGB checks for the fixed head view, not an image hash.

    Regions cover the order card or memory tray in the benchmark head camera.
    The white card must give way to tabletop; old tray object pixels must lose
    their chroma, and all four colored objects must appear in the front area.
    This is validation-only evidence, never a policy observation or GT hint.
    """
    import numpy as np
    before=np.asarray(initial,dtype=float);after=np.asarray(current,dtype=float)
    if before.shape!=after.shape or before.ndim!=3 or before.shape[-1]!=3:
        raise ValueError("Memory RGB images must have matching HxWx3 shapes")
    height,width=before.shape[:2]
    def region(x0,y0,x1,y1):
        mask=np.zeros((height,width),bool)
        mask[int(height*y0):int(height*y1),int(width*x0):int(width*x1)]=True
        return mask
    if task_id=='remembered_order_sorting':
        mask=region(.30,.17,.70,.36)&(before.min(axis=2)>190)&(np.ptp(before,axis=2)<25)
        count=int(mask.sum());metrics={'initial_card_pixels':count}
        if count<max(50,int(height*width*.003)):return {'verified':False,**metrics}
        ys,xs=np.where(mask)
        background=before[max(0,int(ys.min())-10):max(1,int(ys.min())-3),int(xs.min()):int(xs.max())+1]
        reference=np.median(background.reshape(-1,3),axis=0)
        observed=np.median(after[mask],axis=0)
        delta=float(np.abs(after[mask]-before[mask]).mean())
        background_error=float(np.abs(observed-reference).mean())
        remaining_white=float(((after.min(axis=2)>190)&(np.ptp(after,axis=2)<25))[mask].mean())
        metrics.update(card_rgb_change=delta,background_rgb_error=background_error,
                       remaining_white_fraction=remaining_white,reference_table_rgb=reference.tolist(),
                       current_card_region_rgb=observed.tolist())
        return {'verified':bool(delta>=50 and background_error<=30 and remaining_white<=.05),**metrics}
    if task_id!='restore_compartment_positions':raise ValueError('Not a memory task')
    def colors(rgb):
        red,green,blue=np.moveaxis(rgb,-1,0)
        return {'red':(red>180)&(red-green>35)&(red-blue>35)&(np.abs(green-blue)<20),
                'blue':(blue-red>20)&(blue-green>5),
                'yellow':(red>150)&(green>150)&(np.minimum(red,green)-blue>35),
                'green':(green-red>15)&(green-blue>15)}
    tray=region(.28,.23,.68,.52);front=region(.12,.55,.88,.87)
    before_colors=colors(before);after_colors=colors(after);details={};passed=[]
    for color,mask in before_colors.items():
        original=mask&tray;count=int(original.sum())
        residual=float((np.ptp(after,axis=2)[original]>15).mean()) if count else 1.
        moved=int((after_colors[color]&front).sum())
        details[color]={'initial_pixels':count,'old_position_colored_fraction':residual,'front_pixels':moved}
        passed.append(count>=20 and residual<=.05 and moved>=20)
    return {'verified':bool(all(passed)),'colors':details}


def _preview_visibility(native):
    spec=native.env.spec;layout=native.env.scene_manager.layout_manager
    return {label:bool(layout.get_scene_object(0,layout.get_instance_name(0,label)).get_visibility())
            for label in spec.execution_poses
            if not spec.objects[label].get('dynamic',True)
            and not any(part.get('collision',True) for part in spec.objects[label]['parts'])}


def _physics_configuration(env):
    """Record the resolved engine config and the actual USD scene attributes."""
    physx=env.sim_cfg.sim.physx
    keys=("solver_type","min_position_iteration_count","max_position_iteration_count",
          "min_velocity_iteration_count","max_velocity_iteration_count","enable_stabilization",
          "enable_external_forces_every_iteration","enable_ccd")
    scenes={}
    for prim in env.stage.Traverse():
        attributes={}
        for attribute in prim.GetAttributes():
            name=attribute.GetName()
            if name.startswith("physxScene:") and any(token in name.lower() for token in ("iteration", "solver", "stabilization")):
                value=attribute.Get()
                if value is not None:attributes[name]=value
        if attributes:scenes[str(prim.GetPath())]=attributes
    return {"dt_seconds":float(env.sim_cfg.sim.dt),
            "resolved_physx_config":{key:getattr(physx,key,None) for key in keys},
            "usd_scene_attributes":scenes}


def _body_physics_configuration(env):
    """Capture live PhysX mass properties and wrapper/view identity read-only."""
    layout=env.scene_manager.layout_manager
    result={}
    for label in env.spec.objects:
        row={}
        result[label]=row
        try:
            name=layout.get_instance_name(0,label)
            obj=layout.get_scene_object(0,name)
            view=obj._rigid_prim_view
            row.update(instance_name=name,prim_path=str(obj._prim_path),
                       wrapper_class=type(obj).__name__,view_class=type(view).__name__,
                       wrapper_prim_view_is_rigid_view=getattr(obj,"_prim_view",None) is view,
                       physics_handle_valid=bool(view.is_physics_handle_valid()),
                       view_count=int(view.count),view_prim_paths=list(view.prim_paths))
            com_positions,com_orientations=view.get_coms()
            row.update(masses_kg=_jsonable(view.get_masses()),
                       inertias_kg_m2=_jsonable(view.get_inertias()),
                       center_of_mass_positions_m=_jsonable(com_positions),
                       center_of_mass_orientations=_jsonable(com_orientations))
            prim=env.stage.GetPrimAtPath(obj._prim_path)
            names=("physics:mass","physics:centerOfMass","physics:diagonalInertia","physics:principalAxes")
            authored={}
            for name in names:
                attribute=prim.GetAttribute(name)
                value=attribute.Get() if attribute else None
                if value is None:continue
                if hasattr(value,"GetReal"):
                    value=[float(value.GetReal()),*[float(v) for v in value.GetImaginary()]]
                elif not isinstance(value,(str,float,int,bool)):
                    value=[float(v) for v in value]
                authored[name]=value
            row["usd_mass_properties"]=authored
        except Exception as exc:
            # Diagnostics must not replace an otherwise available physics
            # result; a failed read remains explicit in the report.
            row["error"]=f"{type(exc).__name__}: {exc}"
    return result


def _refresh_report_status(report):
    """Intermediate progress must never be mistaken for completed acceptance."""
    checks = report.get("checks", {})
    selected = report.get("selected_cases", [])
    cases = report.get("cases", [])
    names = [case.get("name") for case in cases]
    cases_complete = (bool(selected) and len(selected) == len(set(selected))
                      and len(cases) == len(selected) and set(names) == set(selected)
                      and all(case.get("passed") is True and not case.get("error") for case in cases))
    report["checks_passed"] = sum(bool(value) for value in checks.values())
    report["checks_total"] = len(checks)
    report["passed"] = bool(
        report.get("finished_at") and cases_complete and checks and all(checks.values())
        and not any(report.get(key) for key in ("error", "cleanup_error", "app_cleanup_error")))


def main(argv=None):
    import faulthandler
    faulthandler.enable()
    faulthandler.dump_traceback_later(120, repeat=True)
    from custom_benchmark.tasks.catalog import TASK_IDS, build_task, validation_cases
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--task", required=True, choices=TASK_IDS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layout", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", default=[],
                        help="Run only the named validation case; repeat to select several")
    args = parser.parse_args(argv)
    spec = build_task(args.task, args.seed, args.layout)
    cases = validation_cases(spec)
    total_case_count = len(cases)
    known = {case["name"] for case in cases}
    if set(args.case) - known:
        parser.error("Unknown --case: " + ", ".join(sorted(set(args.case) - known)))
    if args.case:
        cases = [case for case in cases if case["name"] in set(args.case)]
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "kind": "additional_tasks_real_physics_smoke", "task_id": args.task,
        "seed": args.seed, "layout": args.layout,
        "synthetic_fixture": True, "policy_executed": False, "llm_requests": 0,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "checks": {}, "cases": [], "selected_cases": [case["name"] for case in cases],
        "available_case_count": total_case_count, "case_filter_applied": bool(args.case),
        "full_task_validation": not bool(args.case),
        "limitations": ["Synthetic poses validate geometry, contact and scoring; they are not policy success.",
                        "This report covers only the specified seed/layout."]}
    app = native = None
    started = time.monotonic()

    def save():
        report["wall_seconds"] = round(time.monotonic() - started, 3)
        _refresh_report_status(report)
        _save(args.output / "report.json", report)

    try:
        from custom_benchmark.simulation.bootstrap import asset_preflight
        from custom_benchmark.simulation.config import launch_app
        from custom_benchmark.simulation.episode import EpisodeConfig
        report["asset_preflight"] = asset_preflight(args.assets_root)
        assets = Path(report["asset_preflight"]["assets_root"])
        layout = assets / "Eval_Layout/CustomBenchmark/arx_x5" / str(args.seed) / f"{args.task}_{args.layout}.json"
        layout = layout.resolve(strict=True)
        report["layout_sha256"] = hashlib.sha256(layout.read_bytes()).hexdigest()
        print("Launching isolated physics app", flush=True)
        app = launch_app("cpu")
        from custom_benchmark.simulation.native import NativeEpisode
        config = EpisodeConfig(assets_root=assets, layout_path=layout, output_dir=args.output,
                               task_id=args.task, seed=args.seed, step_limit=spec.step_limit,
                               device="cpu", record_video=False)
        print("Initializing task scene: " + args.task, flush=True)
        native = NativeEpisode(config, app)
        print("Task scene initialized", flush=True)
        env = native.env
        report["physics_configuration"] = _physics_configuration(env)
        report["body_physics_configuration"] = _body_physics_configuration(env)
        report["initial"] = dict(phase=env.phase, diagnostic=env._assess(0), states=_states(env),
                                 images=_images(native, args.output, "initial"))
        report["checks"]["initial_not_successful"] = not bool(report["initial"]["diagnostic"]["stable_complete"])
        report["checks"]["initial_three_rgb_views"] = len(report["initial"]["images"]) == 3
        if spec.preview_instruction:
            import numpy as np
            from PIL import Image
            initial_visibility=_preview_visibility(native)
            report['initial']['preview_visibility']=initial_visibility
            switched = env.begin_execution()
            after = _advance(native, .6)
            after["images"] = _images(native, args.output, "after_preview")
            after["phase"] = env.phase
            report["after_preview"] = after
            report["checks"]["preview_acknowledgement_switches_phase"] = bool(switched and env.phase == "execution")
            report["checks"]["execution_not_already_successful"] = not bool(after["diagnostic"]["stable_complete"])
            public = _execution_public_contract(native)
            after["public_contract"] = public
            report["checks"]["hidden_goals_not_in_execution_observation"] = (
                public["execution_instruction_selected"] and public["execution_detailed_instruction_selected"]
                and public["private_goal_fields_absent"] and public["phase"] == "execution")
            report["checks"]["preview_image_changed_after_hiding"] = (
                report["initial"]["images"]["cam_head"]["sha256"] != after["images"]["cam_head"]["sha256"])
            after['preview_visibility']=_preview_visibility(native)
            report['checks']['memory_preview_visibility_applied']=(
                all(initial_visibility.values()) and not any(after['preview_visibility'].values()))
            report['checks']['memory_transition_physical_state_applied']=all(
                np.linalg.norm(np.asarray(after['states'][label]['position'])-pose['position'])<.015
                for label,pose in spec.execution_poses.items())
            first=Image.open(args.output/report['initial']['images']['cam_head']['path'])
            latest=Image.open(args.output/after['images']['cam_head']['path'])
            after['visual_evidence']=_memory_visual_evidence(args.task,np.asarray(first),np.asarray(latest))
            after['teleport_render_passes']=getattr(env,'_last_teleport_render_passes',0)
            after['teleport_history_reset']=getattr(env,'_last_teleport_history_reset',None)
            after['teleport_history_reset_consumed']=getattr(env,'_last_teleport_history_reset_consumed',False)
            report['checks']['memory_transition_rgb_verified']=after['visual_evidence']['verified']
        save()
        for index, case in enumerate(cases):
            name = case["name"]
            print("Validating fixture: " + name, flush=True)
            if not name or not all(char.isalnum() or char in "_-" for char in name):
                raise ValueError("Invalid fixture case name")
            case_report = dict(name=name, expect_complete=bool(case["expect_complete"]), stages=[])
            report["cases"].append(case_report)
            try:
                case_report["reset"] = _reset_case(native)
                for stage_index, stage in enumerate(case["sequence"]):
                    phase = stage.get("phase", "execution")
                    if phase not in ("preview", "execution"):
                        raise ValueError("Invalid fixture phase")
                    env.phase = phase
                    env.set_object_poses(stage.get("poses", {}))
                    stage_report = dict(index=stage_index, phase=phase,
                                        commanded_poses=stage.get("poses", {}), samples=[])
                    case_report["stages"].append(stage_report)
                    repeats = stage.get("repeat", 3)
                    if type(repeats) is not int or not 1 <= repeats <= 20:
                        raise ValueError("Fixture repeat must be an integer in 1..20")
                    for _ in range(repeats):
                        stage_report["samples"].append(_advance(native, .2))
                case_report["stability_samples"] = [_advance(native, .2) for _ in range(5)]
                final = case_report["stability_samples"][-1]
                case_report["final_diagnostic"] = final["diagnostic"]
                case_report["final_states"] = final["states"]
                case_report["images"] = _images(native, args.output, f"cases/{index:02d}_{name}")
                actual = bool(final["diagnostic"]["stable_complete"])
                case_report["actual_complete"] = actual
                case_report["passed"] = actual == bool(case["expect_complete"])
                report["checks"][name] = case_report["passed"]
                report["checks"][name + "_three_rgb_views"] = len(case_report["images"]) == 3
            except Exception as exc:
                case_report["error"] = f"{type(exc).__name__}: {exc}"
                case_report["traceback"] = traceback.format_exc()
                case_report["passed"] = False
                report["checks"][name] = False
            save()
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        report["checks"]["runtime_completed"] = False
    finally:
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        # Isaac cleanup may call SystemExit/os._exit. Persist evidence first.
        save()
        print(json.dumps({"task":args.task, "passed":report["passed"],
                          "checks_passed":report["checks_passed"], "checks_total":report["checks_total"],
                          "report":str(args.output / "report.json")}), flush=True)
        if native is not None:
            try:
                native.close()
            except Exception as exc:
                report["cleanup_error"] = f"{type(exc).__name__}: {exc}"
                save()
        if app is not None:
            try:
                app.close()
            except Exception as exc:
                report["app_cleanup_error"] = f"{type(exc).__name__}: {exc}"
                save()
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
