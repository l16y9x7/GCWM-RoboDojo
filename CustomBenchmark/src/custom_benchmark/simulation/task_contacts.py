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
        self._subscription = None
        super().__init__(*args, **kwargs)

    def _clear_state(self):
        super()._clear_state()
        self.contacts=[defaultdict(set) for _ in range(self.num_envs)]
        self._pending = []
        self._report_error = None
        self.contact_substeps = 0

    def subscribe_scene_reports(self, simulation):
        # PhysX's polling API reads the default scene. The event subscription
        # receives reports from each fetched scene, including non-default ones.
        if self._subscription is None:
            self._subscription = simulation.subscribe_contact_report_events(self._receive)
        if self._subscription is None:
            raise RuntimeError("Could not subscribe to PhysX contact reports")

    def stop(self):
        # Dropping the PhysX subscription unregisters the callback before reuse.
        self._subscription = None
        super().stop()

    def _receive(self, headers, data):
        if not self._active:
            return
        try:
            self._pending.extend(self._pairs(headers, data))
        except Exception as exc:
            # PhysX catches callback exceptions. Surface them at the step boundary.
            self._report_error = exc

    def begin_action(self,env_idx_list,ended_flags=None):
        self._pending.clear()
        super().begin_action(env_idx_list,ended_flags)
        for idx in env_idx_list:self.contacts[idx].clear()

    def _pairs(self, headers, data):
        from pxr import PhysicsSchemaTools
        for header in headers:
            if not header.num_contact_data:continue
            first=self._find_actor(str(PhysicsSchemaTools.intToSdfPath(header.actor0)))
            second=self._find_actor(str(PhysicsSchemaTools.intToSdfPath(header.actor1)))
            if first is None or second is None:continue
            idx,a=first; other,b=second
            if idx!=other or idx not in self._active:continue
            # PhysX owns the callback buffers. Keep only detached, qualifying
            # points from pairs whose two actor paths belong to this station.
            points = [point.copy() for point in self._contact_points(data,header)]
            if points:
                yield idx, a, b, points

    def record_substep(self):
        if not self._active:return
        for idx in self._active:
            self.contacts[idx].clear()
            self._held[idx].clear()
            self._support_points[idx].clear()
        if self._report_error is not None:
            raise RuntimeError("PhysX contact callback failed") from self._report_error
        if self._subscription is None:
            from omni.physx import get_physx_simulation_interface
            pairs = list(self._pairs(*get_physx_simulation_interface().get_contact_report()))
        else:
            # Consume all batches from this fetch once. Silence on the next
            # substep means no evidence, even if the previous pose was stable.
            pairs, self._pending = self._pending, []
        if pairs:
            self.contact_substeps += 1
        pads=defaultdict(set)
        for idx, a, b, points in pairs:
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
