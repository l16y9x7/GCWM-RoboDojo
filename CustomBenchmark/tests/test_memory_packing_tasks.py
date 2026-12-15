"""Offline geometry and temporal regressions for memory and packing tasks."""
from copy import deepcopy
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from custom_benchmark.tasks.common import EvalContext, rotation_matrix, state_from_spec, validate_spec
from custom_benchmark.tasks.memory_packing import TASK_IDS, build_task, make_evaluator, validation_cases


def initial_states(spec, *, execution=True):
    states = {label:state_from_spec(obj, contacts=('table',)) for label,obj in spec.objects.items()}
    if execution:
        set_poses(spec, states, spec.execution_poses)
    return states


def set_poses(spec, states, poses):
    for label, pose in poses.items():
        contacts = {'table'}
        if spec.metadata['kind']=='restore' and label in spec.metadata['goals']:
            contacts.add('memory_tray')
        if spec.metadata['kind']=='order' and label in spec.metadata['labels']:
            # Use geometric basket proximity, not the expected destination, so
            # wrong-basket tests exercise the actual relationship.
            for basket in ('basket_blue','basket_orange'):
                if np.linalg.norm(np.asarray(pose['position'])[:2] - spec.objects[basket]['position'][:2]) < .13:
                    contacts.add(basket)
        if spec.metadata['kind']=='packing' and label in {'pack_lid', *spec.metadata['parts'], *spec.metadata['dividers']}:
            contacts.add('pack_box')
        states[label] = state_from_spec(spec.objects[label], position=pose['position'],
                                       quaternion=pose.get('quaternion',[1,0,0,0]), contacts=contacts)


def apply_case(spec, case):
    states=initial_states(spec)
    evaluator=make_evaluator(spec)
    stamp=0.0
    result=None
    for stage in case['sequence']:
        set_poses(spec,states,stage['poses'])
        for _ in range(stage.get('repeat',1)):
            stamp+=.2
            result=evaluator.evaluate(states,EvalContext(stamp,phase=stage.get('phase','execution')))
    return states,evaluator,result,stamp


class SceneTests(unittest.TestCase):
    def test_all_variants_are_deterministic_and_keep_real_geometry(self):
        for task in TASK_IDS:
            variants=set()
            for seed in range(3):
                for layout in range(3):
                    with self.subTest(task=task,seed=seed,layout=layout):
                        spec=validate_spec(build_task(task,seed,layout))
                        other=build_task(task,seed,layout)
                        self.assertEqual(spec,other)
                        variants.add(json.dumps(spec.objects,sort_keys=True))
                        self.assertGreaterEqual(spec.step_limit,1200)
                        self.assertTrue(all(any(part.get('collision',True) for part in obj['parts'])
                                            for obj in spec.objects.values() if obj.get('dynamic',True)))
            self.assertEqual(len(variants),9)

    def test_memory_goals_are_not_repeated_in_execution_language(self):
        restore=build_task(TASK_IDS[0],0,0)
        order=build_task(TASK_IDS[1],0,2)
        self.assertTrue(restore.preview_instruction)
        self.assertTrue(order.preview_instruction)
        self.assertEqual(len(restore.execution_poses),4)
        self.assertEqual(order.execution_poses['order_card']['position'],[0,0,-2])
        self.assertNotIn('item_0',restore.instruction)
        self.assertNotIn('parcel_0',order.instruction)
        for task in (restore,order):
            result=make_evaluator(task).evaluate(initial_states(task,execution=False),EvalContext(0,phase='preview'))
            self.assertFalse(result['complete'])
            self.assertEqual(result['score'],0)

    def test_container_assets_have_open_compound_walls_and_detached_parts(self):
        restore=build_task(TASK_IDS[0],0,0)
        self.assertEqual(len(restore.objects['memory_tray']['parts']),7)
        packing=build_task(TASK_IDS[2],0,0)
        self.assertTrue(packing.objects['pack_box']['dynamic'])
        self.assertTrue(packing.objects['pack_lid']['dynamic'])
        self.assertGreater(len(packing.objects['pack_box']['parts']),10)
        self.assertGreater(len(packing.objects['pack_lid']['parts']),4)
        self.assertEqual(len(packing.metadata['dividers']),2)
        self.assertEqual(len(packing.metadata['parts']),3)

    def test_invalid_seed_layout_and_task_are_rejected(self):
        for args in [('unknown',0,0),(TASK_IDS[0],-1,0),(TASK_IDS[0],0,3),(TASK_IDS[0],False,0)]:
            with self.subTest(args=args),self.assertRaises(ValueError):build_task(*args)


class ScoringTests(unittest.TestCase):
    def test_every_validation_case_across_all_variants(self):
        for task in TASK_IDS:
            for seed in range(3):
                for layout in range(3):
                    spec=build_task(task,seed,layout)
                    for case in validation_cases(spec):
                        with self.subTest(task=task,seed=seed,layout=layout,case=case['name']):
                            _,_,result,_=apply_case(spec,case)
                            self.assertEqual(result['complete'],case['expect_complete'],result)
                            self.assertGreaterEqual(result['score'],0)
                            self.assertLessEqual(result['score'],100)

    def test_positive_fixtures_allow_actual_support_height_after_settling(self):
        # Fixtures start 1mm above their supporting floor to avoid penetrating
        # collision meshes. Contact settling must not invalidate the goal pose.
        for task in TASK_IDS:
            for seed in range(3):
                for layout in range(3):
                    spec=build_task(task,seed,layout)
                    case=deepcopy(next(case for case in validation_cases(spec) if case['expect_complete']))
                    for stage in case['sequence']:
                        for label,pose in stage['poses'].items():
                            if label not in {'pack_box','pack_lid'}:
                                pose['position'][2]-=.001
                    with self.subTest(task=task,seed=seed,layout=layout):
                        _,_,result,_=apply_case(spec,case)
                        self.assertTrue(result['complete'],result)

    def test_restoration_requires_floor_contact_release_height_and_full_footprint(self):
        spec=build_task(TASK_IDS[0],0,0)
        states,evaluator,result,stamp=apply_case(spec,validation_cases(spec)[1])
        self.assertTrue(result['complete'])
        original=states['item_0']
        for reason,change in [('support_contact',dict(contacts=frozenset())),('released',dict(released=False)),
                              ('on_floor',dict(position=original.position+[0,0,.04])),
                              ('inside_xy',dict(position=original.position+[.07,0,0])),
                              ('quiet',dict(linear_velocity=np.array([.1,0,0])))]:
            with self.subTest(change=change):
                changed=dict(states);changed['item_0']=replace(original,**change)
                result=evaluator.evaluate(changed,EvalContext(stamp+.2))
                self.assertFalse(result['complete'])
                self.assertEqual(result['metrics']['items']['item_0']['failed_criteria'],[reason])
        self.assertTrue(evaluator.evaluate(states,EvalContext(stamp+.4,grippers_open=False))['complete'])

    def test_restored_block_can_rest_on_any_face_but_cylinder_must_stand(self):
        spec=build_task(TASK_IDS[0],0,0)
        states,evaluator,_,stamp=apply_case(spec,validation_cases(spec)[1])
        for label,angle,score in [('item_2',90,100),('item_2',180,100),('item_1',90,60)]:
            with self.subTest(label=label,angle=angle):
                half=np.deg2rad(angle)/2
                q=np.array([np.cos(half),np.sin(half),0,0])
                body=states[label]
                vertices=body.local_vertices @ rotation_matrix(q).T
                center=states['memory_tray'].position.copy()
                center[:2]+=spec.metadata['goals'][label]-(vertices.min(0)+vertices.max(0))[:2]/2
                center[2]+=spec.metadata['floor']-vertices[:,2].min()
                changed=dict(states)
                changed[label]=replace(body,position=center,quaternion=q)
                result=evaluator.evaluate(changed,EvalContext(stamp+.2))
                json.dumps(result,allow_nan=False)
                self.assertEqual(result['score'],score)
                detail=result['metrics']['items'][label]
                self.assertAlmostEqual(detail['tilt_degrees'],angle)
                self.assertAlmostEqual(detail['floor_height_error_m'],0)
                self.assertGreater(detail['minimum_xy_clearance_m'],0)
                self.assertEqual(detail['failed_criteria'],[] if score==100 else ['upright'])
                self.assertEqual('upright' in detail['criteria'],label=='item_1')
                if label=='item_2':
                    self.assertEqual(detail['color'],'yellow')
                    changed[label]=replace(changed[label],position=center+[.085,0,0])
                    outside=evaluator.evaluate(changed,EvalContext(stamp+.3))
                    self.assertEqual(outside['metrics']['items'][label]['failed_criteria'],['inside_xy'])

    def test_final_sort_is_binary_and_allows_correction(self):
        spec=build_task(TASK_IDS[1],0,0)
        states,evaluator,result,stamp=apply_case(spec,validation_cases(spec)[2])
        self.assertEqual(result['score'],100)
        extra=spec.metadata['distractors'][0]
        old=states[extra]
        states[extra]=replace(old,contacts=frozenset())
        failed=evaluator.evaluate(states,EvalContext(stamp+.2))
        self.assertEqual(failed['score'],0)
        self.assertEqual(failed['metrics']['items'][extra]['failed_criteria'],['support_contact'])
        self.assertEqual(set(failed['metrics']['items']),set(spec.metadata['labels']))
        states[extra]=replace(old,position=old.position+[.02,0,0])
        self.assertEqual(evaluator.evaluate(states,EvalContext(stamp+.4))['score'],100)

    def test_packing_partial_credit_per_installed_part(self):
        spec=build_task(TASK_IDS[2],0,0)
        self.assertNotIn('shipping_zone',spec.objects)
        sequence=validation_cases(spec)[1]['sequence']
        case={'sequence':[sequence[0]]}
        for stage,label,score in [(1,'divider_1',10),(2,'part_0',20),(2,'part_1',30)]:
            case['sequence'].append({'poses':{label:sequence[stage]['poses'][label]}})
            self.assertEqual(apply_case(spec,case)[2]['score'],score)

    def test_packing_equivalent_ends_preserve_partial_and_complete_scores(self):
        for seed in range(3):
            for layout in range(3):
                spec = build_task(TASK_IDS[2], seed, layout)
                full = validation_cases(spec)[1]
                parts_only = {'sequence': [full['sequence'][0], full['sequence'][2]]}
                for case, expected in ((parts_only, 30), (full, 100)):
                    states, evaluator, baseline, stamp = apply_case(spec, case)
                    self.assertEqual(baseline['score'], expected)
                    for label in spec.metadata['parts']:
                        with self.subTest(seed=seed, layout=layout, label=label, score=expected):
                            body = states[label]
                            # Local origins lie on the base. Rotate about the geometric centre.
                            vertices = body.local_vertices
                            z_shift = vertices[:, 2].min() + vertices[:, 2].max()
                            inverted = replace(body, position=body.position+[0, 0, z_shift],
                                               quaternion=np.array([0., 1., 0., 0.]))
                            original = vertices + body.position
                            flipped = vertices @ rotation_matrix(inverted.quaternion).T + inverted.position
                            self.assertEqual(set(map(tuple, original.round(9))), set(map(tuple, flipped.round(9))))
                            result = evaluator.evaluate({**states, label: inverted}, EvalContext(stamp+.2))
                            self.assertEqual(result['score'], expected)
                            self.assertEqual(result['complete'], baseline['complete'])
                            metrics = result['metrics']
                            self.assertEqual(metrics['scoring_version'], 'partition_pack_close_box.v2')
                            self.assertEqual(metrics['parts'], baseline['metrics']['parts'])
                            detail = metrics['items'][label]
                            self.assertTrue(detail['equivalent_ends'])
                            self.assertEqual(detail['quaternion_wxyz'], [0, 1, 0, 0])
                            self.assertEqual(detail['up_dot'], -1)
                            self.assertAlmostEqual(detail['tilt_degrees'], 0)
                            self.assertEqual(detail['failed_criteria'], [])
                            json.dumps(result, allow_nan=False)

    def test_packing_requires_a_vertical_axis_at_either_end(self):
        spec = build_task(TASK_IDS[2], 0, 0)
        states, evaluator, _, stamp = apply_case(spec, validation_cases(spec)[1])
        for label, goal in spec.metadata['parts'].items():
            body = states[label]
            for angle in (11.9, 12.1, 90., 167.9, 168.1):
                with self.subTest(label=label, angle=angle):
                    half = np.deg2rad(angle)/2
                    q = np.array([np.cos(half), np.sin(half), 0, 0])
                    points = body.local_vertices @ rotation_matrix(q).T
                    pos = states['pack_box'].position + goal
                    pos[:2] -= (points.min(0) + points.max(0))[:2]/2
                    pos[2] -= points[:, 2].min()
                    changed = {**states, label: replace(body, position=pos, quaternion=q)}
                    result = evaluator.evaluate(changed, EvalContext(stamp+.2))
                    detail = result['metrics']['items'][label]
                    tilt = min(angle, 180-angle)
                    self.assertAlmostEqual(detail['tilt_degrees'], tilt)
                    self.assertEqual(detail['failed_criteria'], [] if tilt <= 12 else ['upright'])
                    self.assertEqual(result['score'], 100 if tilt <= 12 else 40)

    def test_only_explicitly_symmetric_packing_parts_accept_inversion(self):
        for task, label in ((TASK_IDS[0], 'item_1'), (TASK_IDS[2], 'part_1')):
            with self.subTest(task=task):
                spec = build_task(task, 0, 0)
                if task == TASK_IDS[2]:
                    spec.metadata['equivalent_ends'].remove(label)
                states, evaluator, _, stamp = apply_case(spec, validation_cases(spec)[1])
                body = states[label]
                states[label] = replace(body, position=body.position+[0, 0, body.local_vertices[:, 2].max()],
                                        quaternion=np.array([0., 1., 0., 0.]))
                result = evaluator.evaluate(states, EvalContext(stamp+.2))
                self.assertEqual(result['metrics']['items'][label]['failed_criteria'], ['upright'])

    def test_packing_records_independent_failure_reasons_for_inverted_part(self):
        spec = build_task(TASK_IDS[2], 0, 0)
        states, evaluator, _, stamp = apply_case(spec, validation_cases(spec)[1])
        body = states['part_1']
        pos = body.position + [0, 0, body.local_vertices[:, 2].max()]
        inverted = replace(body, position=pos, quaternion=np.array([0., 1., 0., 0.]))
        for failures, changes in [
            (['inside_xy'], dict(position=pos+[.03, 0, 0])),
            (['on_floor'], dict(position=pos+[0, 0, .01])),
            (['on_floor', 'below_ceiling'], dict(position=pos+[0, 0, .03])),
            (['released'], dict(released=False)),
            (['support_contact'], dict(contacts=frozenset())),
            (['quiet'], dict(angular_velocity=np.array([0, 0, .2]))),
        ]:
            with self.subTest(failures=failures):
                changed = {**states, 'part_1': replace(inverted, **changes)}
                result = evaluator.evaluate(changed, EvalContext(stamp+.2))
                self.assertFalse(result['metrics']['parts']['part_1'])
                detail = result['metrics']['items']['part_1']
                self.assertEqual(detail['failed_criteria'], failures)
                self.assertTrue(detail['criteria']['upright'])
                self.assertAlmostEqual(detail['ceiling_m'], spec.metadata['box_height']-.006)
                self.assertEqual(result['score'], 40)

    def test_packing_requires_real_support_and_fully_seated_lid(self):
        spec=build_task(TASK_IDS[2],0,0)
        case=validation_cases(spec)[1]
        for label,change in [('pack_lid',dict(contacts=frozenset())),
                             ('part_0',dict(released=False)),
                             ('divider_0',dict(contacts=frozenset())),
                             ('pack_box',dict(contacts=frozenset()))]:
            with self.subTest(label=label):
                states,evaluator,_,stamp=apply_case(spec,case)
                states[label]=replace(states[label],**change)
                self.assertFalse(evaluator.evaluate(states,EvalContext(stamp+.2))['complete'])
        states,evaluator,_,stamp=apply_case(spec,case)
        states['pack_lid']=replace(states['pack_lid'],position=states['pack_lid'].position+[0,0,.025])
        self.assertFalse(evaluator.evaluate(states,EvalContext(stamp+.2))['complete'])

    def test_identical_dividers_are_interchangeable(self):
        for seed in range(3):
            for layout in range(3):
                spec=build_task(TASK_IDS[2],seed,layout)
                swapped=next(case for case in validation_cases(spec) if case['name']=='interchanged_dividers')
                with self.subTest(seed=seed,layout=layout):
                    states,evaluator,result,stamp=apply_case(spec,swapped)
                    self.assertTrue(result['complete'],result)
                    # A flipped unmarked cuboid occupies the same geometry.
                    for label in spec.metadata['dividers']:
                        states[label]=replace(states[label],position=states[label].position+[0,0,.06],
                                              quaternion=np.array([0.,1.,0.,0.]))
                    result=evaluator.evaluate(states,EvalContext(stamp+.2))
                    self.assertTrue(result['complete'],result)

    def test_two_dividers_in_one_slot_cannot_satisfy_two_slots(self):
        spec=build_task(TASK_IDS[2],0,0)
        case=deepcopy(validation_cases(spec)[1])
        case['sequence']=case['sequence'][:2]
        case['sequence'][1]['poses']['divider_1']=deepcopy(case['sequence'][1]['poses']['divider_0'])
        _,evaluator,result,_=apply_case(spec,case)
        self.assertEqual(sum(result['metrics']['dividers'].values()),1)
        self.assertFalse(result['complete'])
        states,evaluator,_,stamp=apply_case(spec,validation_cases(spec)[1])
        states['divider_1']=replace(states['divider_1'],position=states['divider_0'].position.copy())
        result=evaluator.evaluate(states,EvalContext(stamp+.2))
        self.assertFalse(result['complete'])
        self.assertIn('dividers',result['reasons'])

    def test_bad_scene_state_fails_closed(self):
        for task in TASK_IDS:
            spec=build_task(task,0,0)
            states=initial_states(spec)
            dynamic=next(label for label,obj in spec.objects.items() if obj.get('dynamic',True))
            for mutation in ('missing','nan'):
                changed=dict(states)
                if mutation=='missing':changed.pop(dynamic)
                else:changed[dynamic]=replace(states[dynamic],position=np.array([np.nan,0,0]))
                with self.subTest(task=task,mutation=mutation):
                    result=make_evaluator(spec).evaluate(changed,EvalContext(.2))
                    self.assertFalse(result['complete']);self.assertEqual(result['score'],0)


class SmokeContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=Path(__file__).resolve().parents[1]/'tools'/'smoke_remaining_tasks.py'
        spec=importlib.util.spec_from_file_location('smoke_remaining_tasks_contract_test',path)
        cls.tool=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.tool)

    def test_visual_card_disappearance_rejects_tiny_hash_changes(self):
        background=np.full((480,640,3),[145,100,70],dtype=np.uint8)
        preview=background.copy();preview[100:140,270:370]=240
        wrong=preview.copy();wrong[0,0,0]+=1
        self.assertFalse(self.tool._memory_visual_evidence('remembered_order_sorting',preview,wrong)['verified'])
        self.assertTrue(self.tool._memory_visual_evidence('remembered_order_sorting',preview,background)['verified'])

    def test_visual_restoration_rejects_old_colored_ghosts(self):
        preview=np.full((480,640,3),[145,100,70],dtype=np.uint8)
        preview[110:250,179:435]=210
        colors=([240,100,100],[100,180,240],[240,230,100],[120,220,150])
        correct=preview.copy()
        for i,color in enumerate(colors):
            preview[145:165,230+40*i:250+40*i]=color
            correct[320:340,200+45*i:220+45*i]=color
        self.assertTrue(self.tool._memory_visual_evidence('restore_compartment_positions',preview,correct)['verified'])
        ghost=correct.copy()
        for i,color in enumerate(colors):
            ghost[145:165,230+40*i:250+40*i]=np.array(color)*.4+210*.6
        self.assertFalse(self.tool._memory_visual_evidence('restore_compartment_positions',preview,ghost)['verified'])

    def test_execution_probe_rejects_stale_instruction_and_private_goal_payload(self):
        instruction='The order card is hidden.'
        observation={'instruction':instruction,'extra_info':{'detailed_instruction':instruction},
                     'additional_info':{'custom_benchmark':{'phase':'execution'}}}
        native=SimpleNamespace(env=SimpleNamespace(spec=SimpleNamespace(instruction=instruction)),
                               observation=lambda:observation)
        result=self.tool._execution_public_contract(native)
        self.assertTrue(result['execution_instruction_selected'])
        self.assertTrue(result['execution_detailed_instruction_selected'])
        self.assertTrue(result['private_goal_fields_absent'])
        observation['extra_info']['detailed_instruction']='PREVIEW: memorize the card'
        self.assertFalse(self.tool._execution_public_contract(native)['execution_detailed_instruction_selected'])
        observation['additional_info']['custom_benchmark']['order']=['parcel_0']
        self.assertFalse(self.tool._execution_public_contract(native)['private_goal_fields_absent'])

    def test_smoke_cannot_pass_before_every_selected_case_has_finished(self):
        report={'checks':{'initial_not_successful':True},'selected_cases':['positive','negative'],'cases':[]}
        self.tool._refresh_report_status(report)
        self.assertFalse(report['passed'])
        report['cases']=[{'name':'positive','passed':True},{'name':'negative','passed':True}]
        self.tool._refresh_report_status(report)
        self.assertFalse(report['passed'])
        report['finished_at']='2026-12-08T00:00:00+00:00'
        self.tool._refresh_report_status(report)
        self.assertTrue(report['passed'])
        complete=deepcopy(report)
        for cases in ([],[{'name':'positive','passed':True}],
                      [{'name':'positive','passed':True},{'name':'positive','passed':True}],
                      [{'name':'positive','passed':True},{'name':'negative','passed':False}],
                      [{'name':'positive','passed':True},{'name':'negative'}]):
            with self.subTest(cases=cases):
                candidate=deepcopy(complete);candidate['cases']=cases
                self.tool._refresh_report_status(candidate)
                self.assertFalse(candidate['passed'])
        for key in ('error','cleanup_error','app_cleanup_error'):
            with self.subTest(key=key):
                candidate=deepcopy(complete);candidate[key]='runtime failure'
                self.tool._refresh_report_status(candidate)
                self.assertFalse(candidate['passed'])
        complete['checks']['initial_not_successful']=False
        self.tool._refresh_report_status(complete)
        self.assertFalse(complete['passed'])


if __name__=='__main__':unittest.main()
