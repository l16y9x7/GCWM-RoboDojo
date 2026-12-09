"""Current-physics-step contact evidence for independent task evaluators.

Unlike the shared action-window monitor, support and grasp evidence expires on
every physics substep. The evaluator runs only after that step's contacts have
been collected, so transient violations cannot disappear between policy actions.
"""
from collections import defaultdict
import numpy as np
from env.scene_manager.placement_monitor import PlacementContactMonitor


class TaskContactMonitor(PlacementContactMonitor):
    def __init__(self, *args, after_substep=None, **kwargs):
        self.after_substep = after_substep
        super().__init__(*args, **kwargs)

    def _clear_state(self):
        super()._clear_state()
        self.contacts=[defaultdict(set) for _ in range(self.num_envs)]

    def begin_action(self,env_idx_list,ended_flags=None):
        super().begin_action(env_idx_list,ended_flags)
        for idx in env_idx_list:self.contacts[idx].clear()

    def record_substep(self):
        if not self._active:return
        for idx in self._active:
            self.contacts[idx].clear()
            self._held[idx].clear()
            self._support_points[idx].clear()
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools
        headers,data=get_physx_simulation_interface().get_contact_report()
        pads=defaultdict(set)
        for header in headers:
            if not header.num_contact_data:continue
            first=self._find_actor(str(PhysicsSchemaTools.intToSdfPath(header.actor0)))
            second=self._find_actor(str(PhysicsSchemaTools.intToSdfPath(header.actor1)))
            if first is None or second is None:continue
            idx,a=first; other,b=second
            if idx!=other or idx not in self._active:continue
            points=list(self._contact_points(data,header))
            if not points:continue
            for label,support in ((a,b),(b,a)):
                if label not in self.item_supports:continue
                if isinstance(support,tuple):
                    robot,finger=support;pads[idx,label,robot].add(finger)
                else:
                    self.contacts[idx][label].add(support)
                    if support=='table':
                        self._support_points[idx].setdefault(label,[]).extend(point-self._origins[idx] for point in points)
        for (idx,label,_),fingers in pads.items():
            if len(fingers)>=2:self._held[idx].add(label)

    def _on_post_physics_step(self):
        super()._on_post_physics_step()
        if self.after_substep is not None:
            for idx in sorted(self._active):
                self.after_substep(idx)
