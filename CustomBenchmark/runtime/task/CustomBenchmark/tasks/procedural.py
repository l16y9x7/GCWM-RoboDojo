"""Shared physical task host; goals and object states stay in the evaluator."""
import numpy as np
from env.environment.task_env import TaskEnv
from env.reward_manager.reward_manager import RewardManager
from env.scene_manager.contact_monitor import to_numpy
from custom_benchmark.tasks.catalog import build_task,make_evaluator
from custom_benchmark.tasks.common import BodyState,EvalContext,object_vertices,quiet
from custom_benchmark.simulation.task_contacts import TaskContactMonitor
from .arrange_tableware_relations import ArrangeTablewareRelationsCommon


class ProceduralTask(TaskEnv):
    def __init__(self,config,app,**kwargs):
        self.spec=build_task(config.eval_cfg.task_name,int(config.eval_cfg.seed),int(config.eval_cfg.custom_layout_id))
        self.phase='preview' if self.spec.preview_instruction else 'execution'
        super().__init__(config,app,**kwargs)
        self.reward_manager=RewardManager(self.num_envs)
        self.step_lim=self.spec.step_limit
        self.scene_manager.set_physics_overrides({name:{'collision':any(p.get('collision',True) for p in obj['parts']),
                 'authored_colliders_only':True,
                 'contact_report':True,'kinematic':not obj.get('dynamic',True)} for name,obj in self.spec.objects.items()})
        self.enable_placement_monitor({name:'table' for name in self.spec.objects})
        old=self.placement_monitor
        old.stop()
        self.placement_monitor=TaskContactMonitor(self.num_envs,{name:'table' for name in self.spec.objects},
                                                  after_substep=self._assess)
        self.reset_evaluator()

    def _post_setup_scene(self,sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self,seed=None,options=None):
        super().reset(seed=seed,options=options)
        self.reward_manager.reset()
        self.phase='preview' if self.spec.preview_instruction else 'execution'
        self.reset_evaluator()
        self._set_preview_visibility(True)

    def reset_evaluator(self):
        self.evaluators=[make_evaluator(self.spec) for _ in range(self.num_envs)]
        self._assessment_cache={};self._stable_since={};self._stable_samples={}
        self._geometry_cache={}

    _physics_time=ArrangeTablewareRelationsCommon._physics_time
    _grippers_open=ArrangeTablewareRelationsCommon._grippers_open

    def table_origin(self,idx=0):
        table=self.scene_manager.layout_manager.table_info[idx]
        return np.array([*table['pos'][:2],float(table['height'])])

    def read_states(self,idx=0):
        layout=self.scene_manager.layout_manager;origin=self.table_origin(idx);states={}
        for label,spec in self.spec.objects.items():
            name=layout.get_instance_name(idx,label)
            obj=layout.get_scene_object(idx,name)
            pos,quat=layout.get_instance_pose(env_idx=idx,inst_name=name)
            # Geometry is static for an episode; avoid extracting collider meshes
            # at physics frequency. A scene/body replacement gets a new key.
            cache=self.__dict__.setdefault('_geometry_cache',{})
            key=(idx,name,id(obj))
            if key not in cache:
                vertices=np.asarray(obj.local_collision_vertices)
                if not len(vertices) and not any(p.get('collision',True) for p in spec['parts']):
                    vertices=object_vertices(spec,collision_only=False)
                cache[key]=vertices
            vertices=cache[key]
            states[label]=BodyState(to_numpy(pos).reshape(-1)-origin,to_numpy(quat).reshape(-1),vertices,
                to_numpy(obj.get_linear_velocity()).reshape(-1),to_numpy(obj.get_angular_velocity()).reshape(-1),
                frozenset(self.placement_monitor.contacts[idx].get(label,())),not self.placement_monitor.is_held(idx,label))
        return states

    def set_object_poses(self,poses,idx=0):
        layout=self.scene_manager.layout_manager;origin=self.table_origin(idx)
        env_origin=np.asarray(to_numpy(self.scene_manager.env_origins[idx]))
        for label,pose in poses.items():
            name=layout.get_instance_name(idx,label);obj=layout.get_scene_object(idx,name)
            # Isaac's torch-backed SingleRigidPrim setters require tensors even
            # with CPU physics; convert using that object's own backend/device.
            convert=lambda value: obj._backend_utils.convert(
                np.asarray(value,dtype=np.float32),device=obj._device)
            obj.set_world_pose(position=convert(np.asarray(pose['position'])+origin+env_origin),
                               orientation=convert(pose.get('quaternion',[1,0,0,0])))
            if self.spec.objects[label].get('dynamic',True):
                obj.set_linear_velocity(convert(np.zeros(3)));obj.set_angular_velocity(convert(np.zeros(3)))
        self._assessment_cache.clear()
        if poses:self._teleport_render_pending=True

    def _set_preview_visibility(self,visible):
        # PhysX teleporting a kinematic visual-only body does not necessarily
        # update its USD transform. Explicit USD visibility removes the card
        # from every camera; reset must restore it for the next preview.
        if not self.spec.preview_instruction:return
        labels=[label for label in self.spec.execution_poses
                if not self.spec.objects[label].get('dynamic',True)
                and not any(part.get('collision',True) for part in self.spec.objects[label]['parts'])]
        if not labels:return
        layout=self.scene_manager.layout_manager
        for label in labels:
            for idx in range(self.num_envs):
                name=layout.get_instance_name(idx,label)
                layout.get_scene_object(idx,name).set_visibility(bool(visible))
            self._teleport_render_pending=True

    def begin_execution(self):
        if self.phase!='preview':return False
        self.set_object_poses(self.spec.execution_poses)
        self._set_preview_visibility(False)
        self.phase='execution';self.reset_evaluator()
        return True

    def _assess(self,idx):
        stamp=self._physics_time();cached=self._assessment_cache.get(idx)
        if cached and cached[0]==stamp:return cached[1]
        if stamp is None or not np.isfinite(stamp):
            self._assessment_cache.pop(idx,None)
            self._stable_since.pop(idx,None);self._stable_samples[idx]=0
            return dict(complete=False,stable_complete=False,score=0.,progress_score=0.,completion_bonus=0.,
                        reasons=['physics_clock_unavailable'],stable_samples=0,physics_time_seconds=None,phase=self.phase)
        if cached and stamp<cached[0]:
            self._stable_since.pop(idx,None);self._stable_samples[idx]=0
        states=self.read_states(idx)
        opened=self._grippers_open(idx)
        result=dict(self.evaluators[idx].evaluate(states,EvalContext(stamp,self.phase,opened)))
        dynamics=[state for name,state in states.items() if self.spec.objects[name].get('dynamic',True)]
        all_quiet=all(quiet(s) and s.released for s in dynamics)
        complete=bool(result.get('complete') and all_quiet and self.phase=='execution')
        if complete:
            self._stable_since.setdefault(idx,stamp)
            self._stable_samples[idx]=self._stable_samples.get(idx,0)+1
        else:
            self._stable_since.pop(idx,None);self._stable_samples[idx]=0
        required_s, required_samples = 0.3, 3
        elapsed_s = float(stamp-self._stable_since[idx]) if complete else 0.0
        stable=bool(complete and self._stable_samples[idx]>=required_samples and elapsed_s>=required_s-1e-8)
        result['stability'] = dict(
            eligible=complete, elapsed_s=elapsed_s, required_s=required_s,
            remaining_s=0.0 if stable else max(0.0, required_s-elapsed_s),
            required_samples=required_samples, all_quiet_and_released=bool(all_quiet))
        if complete and not stable:
            result['reasons'] = [*result.get('reasons', []), 'awaiting_stability']
        elif result.get('complete') and not all_quiet:
            result['reasons'] = [*result.get('reasons', []), 'objects_not_quiet_or_released']
        raw_score=float(result.get('score',0.))
        progress=float(result.get('progress_score',raw_score))
        bonus=float(result.get('completion_bonus',0.))
        result.update(score=progress+(bonus if stable else 0.),raw_score=raw_score,
                      completion_bonus_awarded=bonus if stable else 0.,
                      awaiting_stability=bool(complete and not stable),stable_complete=stable,
                      stable_samples=self._stable_samples[idx],physics_time_seconds=stamp,phase=self.phase)
        self._assessment_cache[idx]=(stamp,result)
        return result

    def _complete(self,idx):return float(self._assess(idx)['stable_complete'])

    def run_reward(self):
        self.placement_monitor.bind_scene()
        self.reward_manager.check([self._complete])

    def get_score(self):self.reward_manager.score([[self._complete]],[100],score_mode='paired')

    def gen_instruction(self,env_idx):
        return [self.spec.preview_instruction if self.phase=='preview' else self.spec.instruction]

    def gen_detailed_instruction(self,env_idx):
        return self.gen_instruction(env_idx)[0]
