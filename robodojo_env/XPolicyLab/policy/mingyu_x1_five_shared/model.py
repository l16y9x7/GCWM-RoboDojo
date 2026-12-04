"""The policy server's side of the robodojo adapter.

There are no weights to load.  The "model" is an episode of robodojo: a language model
writes Python against the ``robo`` API, one cell at a time, and each motion call becomes native
joint actions.  XPolicyLab's two calls reach it through a bridge
(``robodojo.hosts.xpolicylab_bridge``): ``update_obs`` hands the program its next observation,
``get_action`` answers with the next action it has asked for, or with "wait" while it is
thinking, or with nothing once it has finished.

One episode at a time: ``reset`` ends whatever is running and the first observation after it
starts the next.  The policy is not told the task's name, the eval seed or the layout:
``deploy.py`` does not send them, and the task's name and eval seed the server was started
with only name the episode's records.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import sys
# Use the read-only version snapshot for decisions, the shared client for segmentation.
from pathlib import Path
_strategy_root = Path('/data4/mingyu/RoboDojo/versions/M3')
_xpl = Path('/data4/robodojo/GCWM-RoboDojo/robodojo_env/XPolicyLab')
sys.path[:0] = [str(_strategy_root / 'src'), str(_xpl.parent), str(_xpl)]
from robodojo.hosts import sam3_local
from .shared_sam3 import RemoteSam3

def _shared_sam3(checkpoint=None, cuda_device=None):
    return RemoteSam3(os.environ.get("ROBODOJO_SAM3_API_URL") or "http://127.0.0.1:25552")
sam3_local.shared = _shared_sam3

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.result_paths import allocate_result_directory

from robodojo.features import PolicyFeatures
from robodojo.hosts import xpolicylab_robodojo as host
from robodojo.hosts.xpolicylab_bridge import STATUS_KEY, Bridge

#: What the kinematics behind ``robo`` drive: two six-joint arms, one gripper joint each.
ARM_DIM, EE_DIM = [6, 6], [1, 1]
#: The robot of this adapter: colour images and the robot's state, no depth image.
ROBOT = "robodojo_xpl_rgb"


def _hold(obs: dict[str, Any]) -> dict[str, list[float]]:
    """The native action that keeps every joint and gripper where the observation has it."""

    state = obs.get("state") or {}
    return {
        key: [float(v) for v in getattr(value, "tolist", lambda value=value: value)()]
        for key, value in state.items()
        if key.endswith(("arm_joint_state", "ee_joint_state"))
    }


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = dict(model_cfg or {})
        self.poll_s = float(self.cfg.get("poll_s") or 20.0)
        self.wrap_up_s = float(self.cfg.get("wrap_up_s") or 30.0)
        self.bridge = Bridge(poll_s=self.poll_s)
        # fixed now: an episode makes its workspace the working directory
        self.result_dir = Path(
            os.environ.get("ROBODOJO_RESULT_DIR") or self.cfg.get("result_dir") or "results"
        ).resolve()
        self._episode: threading.Thread | None = None
        self.results: list[dict[str, Any]] = []
        #: XPolicyLab's wiring check (EVAL_ENV_TYPE=debug) has no simulator behind it and no
        #: task to do: the policy then holds the robot where the observation has it, which
        #: runs the closed loop without a model writing programs
        self.debug = str(os.environ.get("EVAL_ENV_TYPE") or "").lower() == "debug"
        self._seen: dict[str, Any] = {}
        self._check_embodiment()

    def _check_embodiment(self) -> None:
        """Joint targets for the ARX-X5 pair are all this policy sends."""

        action_type = self.cfg.get("action_type")
        if action_type not in (None, "joint"):
            raise ValueError(
                f"robodojo sends joint targets: action_type must be 'joint', got {action_type!r}"
            )
        env_cfg_type = self.cfg.get("env_cfg_type")
        if not env_cfg_type:
            return
        from XPolicyLab.utils.process_data import get_robot_action_dim_info

        dims = get_robot_action_dim_info(env_cfg_type)
        if list(dims["arm_dim"]) != ARM_DIM or list(dims["ee_dim"]) != EE_DIM:
            raise ValueError(
                f"robodojo drives two six-joint arms with one gripper joint each (arx_x5); "
                f"{env_cfg_type} has arm_dim {dims['arm_dim']} and ee_dim {dims['ee_dim']}"
            )

    # -- what XPolicyLab's policy server calls -------------------------------------------------

    def reset(self) -> None:
        if self.debug:
            self._seen = {}
            return
        # whatever was running belongs to an episode the client has left
        self.bridge.abandon()
        self.bridge = Bridge(poll_s=self.poll_s)
        self._episode = None
        self.bridge.reset()

    def update_obs(self, obs: dict[str, Any]) -> None:
        if self.debug:
            self._seen = obs
            return
        first = self._episode is None
        robot = self._robot() if first else ""
        additional = dict(obs.get("additional_info") or {})
        identity = additional.pop("robodojo_go_identity", None)
        self.bridge.update_obs({**obs, "additional_info": additional})
        if first:
            info = additional.get(STATUS_KEY) or {}
            self._episode = threading.Thread(
                target=self._play,
                args=(self.bridge, dict(info), robot, identity or {}),
                name="robodojo-episode",
                daemon=True,
            )
            self._episode.start()

    def get_action(self) -> list[dict[str, Any]]:
        if self.debug:
            return [_hold(self._seen)]
        return self.bridge.get_action()

    def on_trial_end(self, result: dict[str, Any] | None = None) -> bool:
        """The benchmark's verdict, reported by ``deploy.py`` when the episode is over.

        Answered once the episode's record is on disk, or after ``wrap_up_s``: after its
        last trial the client exits, and the script that started this server stops it at
        once.  The wait must stay far below the client's request timeout (120 s): a late
        answer there is an exception in the client, and the trial is not recorded.
        """

        if self.debug:
            return True
        self.bridge.episode_end(result)
        episode = self._episode
        if episode is not None and episode is not threading.current_thread():
            episode.join(self.wrap_up_s)
        return True

    def update_obs_batch(self, obs_list: Any) -> None:
        raise NotImplementedError("one conversation drives one environment: eval_batch is false")

    def get_action_batch(self, env_idx_list: Any = None) -> Any:
        raise NotImplementedError("one conversation drives one environment: eval_batch is false")

    # -- the episode ---------------------------------------------------------------------------

    def _robot(self) -> str:
        """The robot the programs are written against (``robot`` of ``deploy.yml``)."""

        return str(self.cfg.get("robot") or ROBOT)

    def _play(
        self, bridge: Bridge, info: dict[str, Any], robot: str, identity: dict[str, Any]
    ) -> None:
        from robodojo.play import play_episode

        # Evaluator metadata is recorded outside the model workspace. The run directory
        # has an opaque name so paths cannot carry the task or seed into tool output.
        task = str(self.cfg.get("task_name") or "unknown")
        layout = -1
        gpu = self.cfg.get("gpu_id")
        cell = host.Cell(
            suite=str(self.cfg.get("env_cfg_type") or "arx_x5"),
            task=task,
            seed=layout,
            cuda_device=int(gpu) if gpu not in (None, "") else None,
        )
        run_id = identity.get("simulation_run_id") or os.environ.get("ROBODOJO_RUN_ID", "")
        runtime = {
            **{k: identity[k] for k in (
                "policy_id", "policy_instance_id", "policy_session_id", "workstation_id",
                "node_id", "resource_pool_id", "gpu_id", "config_version",
            ) if k in identity},
            "batch_id": identity.get("batch_id") or os.environ.get("BATCH_ID", ""),
            "execution_id": identity.get("execution_id") or os.environ.get("BATCH_EXECUTION_ID", ""),
            "item_id": identity.get("item_id") or os.environ.get("BATCH_ITEM_ID", ""),
            # Keep both names: RoboDojo calls this native identity
            # ``evaluation_id`` while the batch control plane calls it
            # ``simulation_run_id``.  They must remain equal for result,
            # timing and video correlation.
            "run_id": run_id,
            "simulation_run_id": run_id,
            "evaluation_id": run_id,
            "control_run_id": os.environ.get("ROBODOJO_CONTROL_RUN_ID", ""),
            "task": task,
            "model": str(self.cfg.get("model") or os.environ.get("ROBODOJO_MODEL") or ""),
            "reasoning_effort": str(
                (self.cfg.get("openai_options") or {}).get("extra_body", {}).get("reasoning_effort")
                or ""
            ),
        }
        out = allocate_result_directory(
            self.result_dir, runtime, task=task, layout=layout, seed=info.get('eval_seed', 0),
            opaque_workspace=True,
        )
        if runtime["batch_id"] or runtime["item_id"]:
            (out / "batch_runtime.json").write_text(
                json.dumps(runtime, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        try:
            host_options = {"bridge": bridge}
            if self.cfg.get("require_detailed_instruction"):
                host_options["require_detailed_instruction"] = True
            result = play_episode(
                cell,
                out,
                model=str(self.cfg.get("model") or os.environ["ROBODOJO_MODEL"]),
                robot=robot,
                images=str(self.cfg.get("images") or "on-motion"),
                review_method=str(self.cfg.get("review_method") or "off"),
                review_trigger=str(self.cfg.get("review_trigger", "after_cell")),
                feedback=str(self.cfg.get("feedback") or "pure"),
                max_turns=int(self.cfg.get("max_turns") or 100),
                budget_s=float(self.cfg.get("budget_s") or 5400.0),
                base_url=os.environ.get("ROBODOJO_BASE_URL"),
                api_key_env=os.environ.get("ROBODOJO_API_KEY_ENV"),
                boot_options=host_options,
                openai_options=dict(self.cfg.get("openai_options") or {}),
                features=PolicyFeatures.from_mapping(self.cfg.get("policy_features")),
                independent_review=self.cfg.get("independent_review", False),
            )
            self.results.append(
                {k: result.get(k) for k in ("status", "environment_success", "task", "robot")}
            )
            print(
                f"[Model] {task}: status {result.get('status')}, "
                f"success {result.get('environment_success')}  ({out})",
                flush=True,
            )
        finally:
            # whatever happened, the client must not wait for an action that will not come
            bridge.finish()

# Follow the team's observation boundary even for the frozen adapter's fallback card.
from robodojo import arms as _arms
from robodojo.prompt import TaskCard as _TaskCard
_arms.ENDING_NOTES.update(wall="- The episode ends after {budget_s} s of wall clock or when the environment ends it.",calls="- The number of {tool} calls is limited. The environment may also end the episode.")
_original_card_render = _TaskCard.render
def _card_with_public_observations(self):
    rendered = _original_card_render(self)
    before, marker, description = rendered.partition("<<<")
    before = "".join(line for line in before.splitlines(keepends=True)
                     if not line.startswith(("- native action budget:", "- simulator step budget:")))
    return before + marker + description
_TaskCard.render = _card_with_public_observations

_FrozenModel = Model

class Model(_FrozenModel):
    def reset(self):
        self._active_execution = None
        return super().reset()

    def update_obs(self, obs):
        if self.debug:
            return super().update_obs(obs)
        from .team_meter import BASE, bind
        additional = dict(obs.get('additional_info') or {})
        identity = additional['robodojo_go_identity']
        execution = identity['execution_id']
        status = dict(additional.get('robodojo') or {})
        if getattr(self,'_active_execution',None) != execution:
            row = json.loads((BASE/'items.json').read_bytes())[identity['item_id']]
            self.cfg.update(policy_features={**{k:v for k,v in row['factors'].items() if k != 'review'},'step_budget':False},
                            independent_review=True,review_method='uniform6' if row['factors']['review'] else 'off',
                            review_trigger='on_error',task_name=row['task'])
            bind(identity['item_id'],execution)
            self._active_execution=execution
        extra = dict(obs.get('extra_info') or {})
        text = extra.get('detailed_instruction') or json.loads(Path(__file__).with_name('task-cards.json').read_bytes())['description'][self.cfg['task_name']]
        if isinstance(text,(list,tuple)):
            text='\n'.join(text)
        for key in ('task_name','eval_seed','layout','step_limit'):
            status.pop(key,None)
        extra['detailed_instruction']=text
        additional['robodojo']=status
        return super().update_obs(dict(obs,instruction=text,extra_info=extra,additional_info=additional))
