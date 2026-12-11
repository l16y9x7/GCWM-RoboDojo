"""Offline regressions for actual containment, matching and protected objects."""
from dataclasses import asdict, replace
import json
import math
import unittest

import numpy as np

from custom_benchmark.tasks.common import EvalContext, rotation_matrix, state_from_spec, validate_spec
from custom_benchmark.tasks.generalization import TASK_IDS, build_task, make_evaluator, solved_poses, validation_cases


def states_for(spec, solved=False):
    poses = solved_poses(spec) if solved else {}
    states = {}
    for name, obj in spec.objects.items():
        contact = 'table'
        if spec.task_id == TASK_IDS[0] and name.startswith('lid_') and solved:
            contact = next(p['container'] for p in spec.metadata['pairs'] if p['lid']==name)
        elif spec.task_id == TASK_IDS[1] and name.startswith('rack_item_'):
            contact = 'receiving_tray' if solved and name==spec.metadata['target'] else 'rack'
        elif spec.task_id == TASK_IDS[2] and name in spec.metadata['initial']:
            if solved and name in spec.metadata['assignments']:
                contact = spec.metadata['assignments'][name]
            elif spec.metadata['initial'][name]['inside_source']:
                contact = 'source_tray'
        states[name] = state_from_spec(obj, contacts=[contact], **poses.get(name, {}))
    return states


def assess(spec, states, *, evaluator=None, grippers_open=True):
    return (evaluator or make_evaluator(spec)).evaluate(states,EvalContext(1.0,grippers_open=grippers_open))


class GeneralizationTaskTests(unittest.TestCase):
    def test_all_twenty_seven_variants_are_reproducible_and_initially_unsolved(self):
        for task in TASK_IDS:
            serializations=set()
            for seed in range(3):
                for layout in range(3):
                    with self.subTest(task=task,seed=seed,layout=layout):
                        spec=validate_spec(build_task(task,seed,layout))
                        encoded=json.dumps(asdict(spec),sort_keys=True)
                        self.assertEqual(encoded,json.dumps(asdict(build_task(task,seed,layout)),sort_keys=True))
                        serializations.add(encoded)
                        self.assertFalse(assess(spec,states_for(spec))['complete'])
                        result=assess(spec,states_for(spec,True))
                        self.assertTrue(result['complete'],result)
                        self.assertEqual(result['score'],100)
            self.assertEqual(len(serializations),9)

    def test_hollow_geometry_has_no_solid_block_filling_container_or_tray(self):
        for task in TASK_IDS:
            spec=build_task(task,0,0)
            for name,obj in spec.objects.items():
                if name.startswith('container_') or name in {'source_tray','zone_a','zone_b','receiving_tray','reference_cup'}:
                    self.assertEqual(len(obj['parts']),5)
                    self.assertTrue(all(min(part['size'][:2])<=.007 for part in obj['parts'][1:]))

    def test_contact_release_open_grippers_and_physical_quiet_are_required(self):
        for task in TASK_IDS:
            spec=build_task(task,0,0)
            target = ('lid_0' if task==TASK_IDS[0] else spec.metadata['target'] if task==TASK_IDS[1]
                      else next(iter(spec.metadata['assignments'])))
            for change in ({'contacts':frozenset()}, {'released':False},
                           {'linear_velocity':np.array([.05,0,0])}, {'angular_velocity':np.array([0,0,.4])}):
                with self.subTest(task=task,change=change):
                    states=states_for(spec,True)
                    states[target]=replace(states[target],**change)
                    self.assertFalse(assess(spec,states)['complete'])
            self.assertEqual(assess(spec,states_for(spec,True),grippers_open=False)['complete'], task == TASK_IDS[1])

    def test_matching_rejects_wrong_lid_orientation_height_and_pair(self):
        spec=build_task(TASK_IDS[0],0,0)
        for name,delta in [('lid_0',[.02,0,0]),('lid_1',[0,0,.02]),('container_0',[0,0,.04])]:
            states=states_for(spec,True)
            states[name]=replace(states[name],position=states[name].position+delta)
            self.assertFalse(assess(spec,states)['complete'])
        states=states_for(spec,True)
        states['lid_1']=replace(states['lid_1'],quaternion=np.array([math.cos(math.pi/4),0,0,math.sin(math.pi/4)]))
        self.assertFalse(assess(spec,states)['complete'])
        states=states_for(spec,True)
        p1,p2=states['lid_1'].position.copy(),states['lid_2'].position.copy()
        states['lid_1']=replace(states['lid_1'],position=p2,contacts=frozenset(['container_2']))
        states['lid_2']=replace(states['lid_2'],position=p1,contacts=frozenset(['container_1']))
        self.assertFalse(assess(spec,states)['complete'])

    def test_rack_target_must_be_wholly_in_tray_on_floor(self):
        spec=build_task(TASK_IDS[1],0,0)
        for delta in ([.14,0,0],[0,0,.04],[0,0,-.02]):
            states=states_for(spec,True);name=spec.metadata['target']
            states[name]=replace(states[name],position=states[name].position+delta)
            self.assertFalse(assess(spec,states)['complete'])

    def test_rack_accepts_sideways_block_but_not_sideways_cylinder(self):
        q = np.array([math.sqrt(.5), math.sqrt(.5), 0, 0])
        for layout, shape in [(0, 'block'), (1, 'cylinder')]:
            with self.subTest(shape=shape):
                spec = build_task(TASK_IDS[1], 0, layout)
                name = spec.metadata['target']
                self.assertEqual(spec.metadata['initial'][name]['shape'], shape)
                states = states_for(spec, True)
                tray = states[spec.metadata['tray']]
                vertices = states[name].local_vertices @ rotation_matrix(q).T
                position = tray.position.copy()
                position[2] += spec.metadata['tray_floor'] - vertices[:, 2].min()
                states[name] = replace(states[name], quaternion=q, position=position)
                result = assess(spec, states)
                detail = result['metrics']['delivery']
                self.assertAlmostEqual(detail['tilt_degrees'], 90)
                self.assertEqual(detail['failed_criteria'], [] if shape == 'block' else ['upright'])
                self.assertEqual(result['score'], 100 if shape == 'block' else 25)
                states[name] = replace(states[name], position=position + [.2, 0, 0])
                self.assertFalse(assess(spec, states)['checks']['target_delivered'])

    def test_rack_reports_missing_support_separately_from_disturbance(self):
        spec = build_task(TASK_IDS[1], 0, 1)
        states = states_for(spec, True)
        evaluator = make_evaluator(spec)
        first, *_, last = spec.metadata['protected']
        states[first].contacts = frozenset()
        states[last].released = False
        result = assess(spec, states, evaluator=evaluator)
        self.assertEqual(result['score'], 50)
        details = result['metrics']['neighbors']
        self.assertEqual(details[first]['contacts'], [])
        self.assertFalse(details[first]['ever_displaced_or_held'])
        restored = assess(spec, states_for(spec, True), evaluator=evaluator)
        self.assertTrue(restored['metrics']['neighbors'][first]['preserved'])
        self.assertTrue(restored['metrics']['neighbors'][last]['ever_displaced_or_held'])
        self.assertFalse(restored['checks']['neighbors_preserved'])

    def test_protected_objects_cannot_be_removed_then_restored(self):
        for task in TASK_IDS:
            spec=build_task(task,0,0);states=states_for(spec,True);evaluator=make_evaluator(spec)
            name=spec.metadata['protected'][0]
            original=states[name]
            states[name]=replace(original,position=original.position+[.08,0,0])
            self.assertFalse(assess(spec,states,evaluator=evaluator)['complete'])
            states[name]=original
            self.assertFalse(assess(spec,states,evaluator=evaluator)['complete'])
            evaluator.reset()
            self.assertTrue(assess(spec,states,evaluator=evaluator)['complete'])

    def test_sorting_uses_initial_containment_and_varies_comparison_direction(self):
        first,second=build_task(TASK_IDS[2],0,0),build_task(TASK_IDS[2],0,1)
        self.assertTrue(first.metadata['outside_taller'])
        self.assertFalse(second.metadata['outside_taller'])
        self.assertNotEqual(first.metadata['assignments'],second.metadata['assignments'])
        for spec in (first,second):
            self.assertIn('initially',spec.instruction)
            for name,zone in spec.metadata['assignments'].items():
                row=spec.metadata['initial'][name]
                tall=row['height']>spec.metadata['reference_height']
                self.assertEqual(zone,'zone_b' if row['inside_source'] else 'zone_a')
                self.assertEqual(tall,spec.metadata['outside_taller'] if zone=='zone_a' else not spec.metadata['outside_taller'])
            states=states_for(spec,True)
            name=next(iter(spec.metadata['assignments']))
            wrong='zone_b' if spec.metadata['assignments'][name]=='zone_a' else 'zone_a'
            states[name]=replace(states[name],position=np.asarray(spec.objects[wrong]['position'])+[0,0,.009],contacts=frozenset([wrong]))
            self.assertFalse(assess(spec,states)['complete'])

    def test_stacking_selected_objects_in_destination_fails(self):
        spec=build_task(TASK_IDS[2],0,0);states=states_for(spec,True)
        targets=[name for name,zone in spec.metadata['assignments'].items() if zone=='zone_a']
        self.assertGreaterEqual(len(targets),2)
        states[targets[1]]=replace(states[targets[1]],position=states[targets[0]].position.copy())
        self.assertFalse(assess(spec,states)['complete'])

    def test_sorting_accepts_wall_contact_but_rejects_overhang(self):
        spec = build_task(TASK_IDS[2], 0, 0)
        states = states_for(spec, True)
        name = 'sort_item_2'
        tray = states[spec.metadata['assignments'][name]]
        body = replace(states[name], quaternion=np.array([math.cos(.2), 0, 0, math.sin(.2)]))
        vertices = body.local_vertices @ rotation_matrix(body.quaternion).T
        for gap in (.003019, 0., -.0001):
            with self.subTest(gap=gap):
                pos = body.position.copy()
                pos[1] = tray.position[1] - spec.metadata['tray_inner'][1]/2 - vertices[:,1].min() + gap
                states[name] = replace(body, position=pos)
                detail = assess(spec, states)['metrics']['deliveries'][name]
                self.assertAlmostEqual(detail['wall_clearance_m'], gap)
                self.assertEqual(detail['required_wall_margin_m'], 0.)
                self.assertEqual(detail['failed_criteria'], [] if gap >= 0 else ['inside_xy'])

    def test_sorting_near_walls_still_requires_quiet_and_rack_keeps_margin(self):
        spec = build_task(TASK_IDS[2], 0, 0)
        states = states_for(spec, True)
        for name, gap in [('sort_item_2', .003019), ('sort_item_5', .003889)]:
            tray = states[spec.metadata['assignments'][name]]
            body = states[name]
            vertices = body.local_vertices @ rotation_matrix(body.quaternion).T
            pos = body.position.copy()
            pos[1] = tray.position[1] - spec.metadata['tray_inner'][1]/2 - vertices[:,1].min() + gap
            states[name] = replace(body, position=pos)
        self.assertEqual(assess(spec, states)['score'], 100)
        states['sort_item_3'] = replace(states['sort_item_3'], linear_velocity=np.array([.08155, 0, 0]))
        self.assertEqual(assess(spec, states)['score'], 45)

        rack = build_task(TASK_IDS[1], 0, 0)
        self.assertEqual(assess(rack, states_for(rack, True))['metrics']['delivery']['required_wall_margin_m'], .004)

    def test_comparative_fixture_uses_rear_interior_without_moving_trays(self):
        for seed in range(3):
            for layout in range(3):
                with self.subTest(seed=seed,layout=layout):
                    spec=build_task(TASK_IDS[2],seed,layout)
                    placements=solved_poses(spec)
                    self.assertEqual(set(placements),set(spec.metadata['assignments']))
                    result=assess(spec,states_for(spec,True))
                    self.assertTrue(result['complete'],result)
                    for name,zone in spec.metadata['assignments'].items():
                        relative=np.asarray(placements[name]['position'])-spec.objects[zone]['position']
                        self.assertAlmostEqual(relative[1],.04)
                        detail=result['metrics']['deliveries'][name]
                        self.assertGreater(detail['minimum_xy_clearance_m'],.01)
                        self.assertEqual(detail['failed_criteria'],[])

    def test_sorted_block_can_rest_on_its_side_and_cylinder_needs_a_circular_end(self):
        spec = build_task(TASK_IDS[2], 0, 0)
        quarter_turn = [math.sqrt(.5), math.sqrt(.5), 0, 0]
        for name, quaternion, passes in [('sort_item_2', quarter_turn, True),
                                         ('sort_item_3', quarter_turn, False),
                                         ('sort_item_3', [0, 1, 0, 0], True)]:
            with self.subTest(name=name, quaternion=quaternion):
                states = states_for(spec, True)
                tray = spec.metadata['assignments'][name]
                # Centre the rotated object on the tray floor so only orientation varies.
                body = replace(states[name], quaternion=np.array(quaternion))
                vertices = body.local_vertices @ rotation_matrix(quaternion).T
                low, high = vertices.min(axis=0), vertices.max(axis=0)
                position = body.position.copy()
                position[1] = states[tray].position[1] - (low[1] + high[1])/2
                position[2] = states[tray].position[2] + spec.metadata['tray_floor'] - low[2]
                states[name] = replace(body, position=position)
                result = assess(spec, states)
                self.assertEqual(result['checks'][name+'_sorted'], passes)
                self.assertEqual(result['metrics']['deliveries'][name]['failed_criteria'],
                                 [] if passes else ['upright'])

    def test_actual_tilted_jittering_cargo_reports_motion_not_missing_contact(self):
        spec=build_task(TASK_IDS[2],0,0);states=states_for(spec,True)
        # Recorded seed 0/layout 0 state while the old centre-line fixture
        # overlapped the parked left gripper. It must remain a scoring failure.
        states['sort_item_3']=replace(states['sort_item_3'],
            position=np.array([-.3287978768348694,-.22679529786109925,.012154803276061998]),
            quaternion=np.array([.9933835864067078,.06019143387675285,.08879505097866058,.04100598394870758]),
            linear_velocity=np.array([.2694135308265686,-.08424139022827148,.006232874002307653]),
            angular_velocity=np.array([.7269309163093567,3.3581619262695312,-5.180701732635498]))
        result=assess(spec,states)
        self.assertFalse(result['complete']);self.assertFalse(result['checks']['sort_item_3_sorted'])
        detail=result['metrics']['deliveries']['sort_item_3']
        self.assertEqual(detail['failed_criteria'],['quiet','upright'])
        self.assertTrue(detail['criteria']['support_contact']);self.assertTrue(detail['criteria']['on_floor'])
        self.assertTrue(detail['criteria']['inside_xy']);self.assertTrue(detail['criteria']['released'])
        self.assertAlmostEqual(detail['tilt_degrees'],12.31632,places=4)
        self.assertAlmostEqual(detail['linear_speed_m_s'],.28234573,places=6)
        self.assertAlmostEqual(detail['angular_speed_rad_s'],6.21653847,places=6)
        self.assertGreater(detail['minimum_xy_clearance_m'],0)

    def test_delivery_metrics_remain_json_safe_for_invalid_velocity(self):
        spec=build_task(TASK_IDS[2],0,0);states=states_for(spec,True)
        states['sort_item_3']=replace(states['sort_item_3'],linear_velocity=np.array([np.nan,0,0]))
        result=assess(spec,states)
        self.assertFalse(result['complete'])
        self.assertIsNone(result['metrics']['deliveries']['sort_item_3']['linear_speed_m_s'])
        json.dumps(result,allow_nan=False)

    def test_invalid_or_missing_ground_truth_fails_closed(self):
        for task in TASK_IDS:
            spec=build_task(task,0,0);states=states_for(spec,True)
            name=next(iter(states));del states[name]
            self.assertFalse(assess(spec,states)['complete'])
            states=states_for(spec,True)
            states[name]=replace(states[name],position=np.array([np.nan,0,0]))
            result=assess(spec,states)
            self.assertFalse(result['complete']);self.assertEqual(result['score'],0)

    def test_physics_validation_cases_include_positive_and_negative_fixtures(self):
        for task in TASK_IDS:
            cases=validation_cases(build_task(task,0,0))
            self.assertTrue(any(c['expect_complete'] for c in cases))
            self.assertGreaterEqual(sum(not c['expect_complete'] for c in cases),2)
            self.assertTrue(all(c['sequence'] for c in cases))


if __name__=='__main__':
    unittest.main()
