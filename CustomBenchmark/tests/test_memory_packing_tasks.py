"""Offline geometry and temporal regressions for memory and packing tasks."""
from copy import deepcopy
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from custom_benchmark.tasks.common import EvalContext, state_from_spec, validate_spec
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
        for change in [dict(contacts=frozenset()),dict(released=False),
                       dict(position=original.position+[0,0,.04]),
                       dict(position=original.position+[.07,0,0]),dict(linear_velocity=np.array([.1,0,0]))]:
            with self.subTest(change=change):
                changed=dict(states);changed['item_0']=replace(original,**change)
                self.assertFalse(evaluator.evaluate(changed,EvalContext(stamp+.2))['complete'])
        self.assertFalse(evaluator.evaluate(states,EvalContext(stamp+.4,grippers_open=False))['complete'])

    def test_order_distractor_moved_then_returned_stays_invalid(self):
        spec=build_task(TASK_IDS[1],0,0)
        states=initial_states(spec);evaluator=make_evaluator(spec)
        label=spec.metadata['distractors'][0];original=states[label]
        states[label]=replace(original,position=original.position+[.06,0,0])
        evaluator.evaluate(states,EvalContext(.2));states[label]=original
        stamp=.2
        for stage in validation_cases(spec)[1]['sequence']:
            set_poses(spec,states,stage['poses']);stamp+=.2
            result=evaluator.evaluate(states,EvalContext(stamp))
        self.assertFalse(result['complete'])
        self.assertTrue(any('non-order item moved' in reason for reason in result['reasons']))

    def test_completed_order_item_cannot_be_repeated_or_removed(self):
        spec=build_task(TASK_IDS[1],1,1)
        states,evaluator,result,stamp=apply_case(spec,validation_cases(spec)[1])
        self.assertTrue(result['complete'])
        label=spec.metadata['order'][0];original=states[label]
        states[label]=replace(original,released=False)
        evaluator.evaluate(states,EvalContext(stamp+.2));states[label]=original
        result=evaluator.evaluate(states,EvalContext(stamp+.4))
        self.assertFalse(result['complete'])
        self.assertTrue(any('removed or repeated' in reason for reason in result['reasons']))

    def test_same_physics_time_does_not_complete_two_order_entries(self):
        spec=build_task(TASK_IDS[1],0,0)
        states=initial_states(spec);evaluator=make_evaluator(spec)
        stages=validation_cases(spec)[1]['sequence']
        set_poses(spec,states,stages[0]['poses']);evaluator.evaluate(states,EvalContext(.2))
        self.assertEqual(len(evaluator.completed),1)
        set_poses(spec,states,stages[1]['poses']);evaluator.evaluate(states,EvalContext(.2))
        self.assertEqual(len(evaluator.completed),1)

    def test_packing_requires_open_install_fill_close_order(self):
        spec=build_task(TASK_IDS[2],0,0)
        correct=validation_cases(spec)[1]
        for skip in (0,1,2,3):
            with self.subTest(skip=skip):
                case=deepcopy(correct);case['sequence'].pop(skip)
                _,_,result,_=apply_case(spec,case)
                self.assertFalse(result['complete'],result)

    def test_packing_allows_motion_but_not_lost_contents_during_transport(self):
        spec=build_task(TASK_IDS[2],0,0)
        correct=validation_cases(spec)[1]
        partial=deepcopy(correct);partial['sequence']=partial['sequence'][:-1]
        states,evaluator,_,stamp=apply_case(spec,partial)
        carried={'pack_box','pack_lid',*spec.metadata['parts'],*spec.metadata['dividers']}
        for label in carried:
            states[label]=replace(states[label],position=states[label].position+[.08,0,.08],
                                  linear_velocity=np.array([.1,0,0]),contacts=frozenset(),
                                  released=label!='pack_box')
        evaluator.evaluate(states,EvalContext(stamp+.2,grippers_open=False))
        self.assertEqual(evaluator.violations,[])
        set_poses(spec,states,correct['sequence'][-1]['poses'])
        result=evaluator.evaluate(states,EvalContext(stamp+.4))
        self.assertTrue(result['complete'],result)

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

    def test_packing_cannot_fill_before_partition_then_recover_sequence(self):
        spec=build_task(TASK_IDS[2],0,0)
        case=deepcopy(validation_cases(spec)[1])
        case['sequence'][1],case['sequence'][2]=case['sequence'][2],case['sequence'][1]
        _,_,result,_=apply_case(spec,case)
        self.assertFalse(result['complete'])
        self.assertTrue(any('before divider' in reason for reason in result['reasons']))

    def test_identical_dividers_are_interchangeable_including_during_transport(self):
        for seed in range(3):
            for layout in range(3):
                spec=build_task(TASK_IDS[2],seed,layout)
                swapped=next(case for case in validation_cases(spec) if case['name']=='interchanged_dividers_deliver')
                with self.subTest(seed=seed,layout=layout):
                    states,evaluator,result,stamp=apply_case(spec,swapped)
                    self.assertTrue(result['complete'],result)
                    # A flipped unmarked cuboid occupies the same geometry.
                    for label in spec.metadata['dividers']:
                        states[label]=replace(states[label],position=states[label].position+[0,0,.06],
                                              quaternion=np.array([0.,1.,0.,0.]))
                    result=evaluator.evaluate(states,EvalContext(stamp+.2))
                    self.assertTrue(result['complete'],result)
                    self.assertEqual(evaluator.violations,[])

    def test_two_dividers_in_one_slot_cannot_satisfy_two_slots(self):
        spec=build_task(TASK_IDS[2],0,0)
        case=deepcopy(validation_cases(spec)[1])
        case['sequence']=case['sequence'][:2]
        case['sequence'][1]['poses']['divider_1']=deepcopy(case['sequence'][1]['poses']['divider_0'])
        _,evaluator,result,_=apply_case(spec,case)
        self.assertFalse(evaluator.dividers_seen)
        self.assertEqual(sum(result['metrics']['dividers'].values()),1)
        self.assertFalse(result['complete'])
        states,evaluator,_,stamp=apply_case(spec,validation_cases(spec)[1])
        states['divider_1']=replace(states['divider_1'],position=states['divider_0'].position.copy())
        result=evaluator.evaluate(states,EvalContext(stamp+.2))
        self.assertFalse(result['complete'])
        self.assertTrue(any('lost during transport' in reason for reason in result['reasons']))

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
