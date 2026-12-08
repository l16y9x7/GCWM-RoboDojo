"""Assembly scoring and geometric counterexamples; no simulator or assets written."""
from copy import deepcopy
import json
import math
import unittest
import numpy as np

from custom_benchmark.tasks.assembly import TASKS, build_task, make_evaluator, solution_poses, validation_cases
from custom_benchmark.tasks.common import EvalContext, part_vertices, rotation_matrix, state_from_spec, validate_spec


def states_for(spec,poses=None):
    poses=poses or {}
    contacts={}
    if spec.task_id==TASKS[0]:contacts={'slider':('rail',),'rail':('table',)}
    elif spec.task_id==TASKS[1]:contacts={'lower_plate':('table',),'upper_plate':('lower_plate',),'pin':('upper_plate',)}
    else:
        contacts={'base':('table',),'upper_panel':tuple(f'post_{i}' for i in range(4)),
                  'lower_load':('base',),'upper_load':('upper_panel',)}
        contacts.update({f'post_{i}':('base',) for i in range(4)})
        contacts.update({f'cap_{i}':(f'post_{i}',) for i in range(4)})
    return {name:state_from_spec(obj,contacts=contacts.get(name,('table',)),**poses.get(name,{}))
            for name,obj in spec.objects.items()}


class AssemblyTaskTests(unittest.TestCase):
    def test_nine_variants_per_task_are_deterministic_unsolved_and_have_open_geometry(self):
        for task in TASKS:
            signatures=set()
            for seed in range(3):
                for layout in range(3):
                    spec=build_task(task,seed,layout)
                    validate_spec(spec)
                    self.assertEqual(spec,build_task(task,seed,layout))
                    signatures.add(json.dumps(spec.objects,sort_keys=True))
                    self.assertFalse(make_evaluator(spec).evaluate(states_for(spec),EvalContext(0))['complete'])
                    for obj in spec.objects.values():
                        for part in obj['parts']:
                            self.assertTrue(np.isfinite(part_vertices(part)).all())
            self.assertEqual(len(signatures),9)

    def test_all_fixture_sequences_and_negative_cases(self):
        for task in TASKS:
            for seed in range(3):
                for layout in range(3):
                    spec=build_task(task,seed,layout)
                    for case in validation_cases(spec):
                        with self.subTest(task=task,seed=seed,layout=layout,case=case['name']):
                            evaluator=make_evaluator(spec)
                            poses={};stamp=0
                            for stage in case['sequence']:
                                poses.update(stage['poses'])
                                for _ in range(stage.get('repeat',1)):
                                    result=evaluator.evaluate(states_for(spec,poses),EvalContext(stamp,stage.get('phase','execution')))
                                    stamp+=.2
                            self.assertEqual(result['complete'],case['expect_complete'],result)
                            self.assertLessEqual(result['score'],100)
                            self.assertGreaterEqual(result['score'],0)

    def test_rail_requires_observed_end_entry_and_cannot_enter_from_top(self):
        spec=build_task(TASKS[0],0,1)
        evaluator=make_evaluator(spec)
        solved=solution_poses(spec)
        states=states_for(spec,solved)
        self.assertFalse(evaluator.evaluate(states,EvalContext(0))['complete'])
        self.assertFalse(evaluator.evaluate(states,EvalContext(2))['checks']['entered_from_end'])
        # A backward jump from goal to entrance is not an entry trajectory.
        front=deepcopy(solved);front['slider']['position'][1]=spec.objects['rail']['position'][1]+spec.metadata['entry_y']-.01
        evaluator.evaluate(states_for(spec,front),EvalContext(3))
        self.assertFalse(evaluator.evaluate(states,EvalContext(4))['checks']['entered_from_end'])

    def test_rail_lips_retain_flange_and_leave_narrow_neck_slot(self):
        spec=build_task(TASKS[0],0,0)
        m=spec.metadata
        self.assertLess(m['top_opening'],m['slider_width'])
        self.assertGreater(m['channel_width'],m['slider_width'])
        self.assertGreater(m['lip_bottom_z']-m['floor_z'],m['flange_height'])
        # No central collider fills the channel above its floor.
        for part in spec.objects['rail']['parts']:
            vertices=part_vertices(part);lo,hi=vertices.min(0),vertices.max(0)
            if lo[2]<.025<hi[2] and lo[1]<0<hi[1]:
                self.assertFalse(lo[0]<0<hi[0])

    def test_pin_rejects_wrong_heading_lifted_held_and_missing_contact(self):
        spec=build_task(TASKS[1],1,0)
        solved=solution_poses(spec)
        good=states_for(spec,solved)
        self.assertTrue(make_evaluator(spec).evaluate(good,EvalContext(0))['complete'])
        for change in ('tilt','held','moving','no_contact','one_plate','missing'):
            with self.subTest(change=change):
                states=deepcopy(good)
                if change=='tilt':states['pin'].quaternion=np.array([math.cos(.15),math.sin(.15),0,0])
                elif change=='held':states['pin'].released=False
                elif change=='moving':states['pin'].linear_velocity=np.array([.1,0,0])
                elif change=='no_contact':states['pin'].contacts=frozenset()
                elif change=='one_plate':states['lower_plate'].position[0]+=.10
                else:del states['upper_plate']
                self.assertFalse(make_evaluator(spec).evaluate(states,EvalContext(0))['complete'])

    def test_both_pin_plates_have_clear_through_holes(self):
        spec=build_task(TASKS[1],0,0)
        for name in ('lower_plate','upper_plate'):
            for part in spec.objects[name]['parts']:
                points=part_vertices(part);lo,hi=points.min(0),points.max(0)
                self.assertFalse(lo[0]<0<hi[0] and lo[1]<0<hi[1])

    def test_shelf_requires_all_posts_caps_and_true_tier_contacts(self):
        spec=build_task(TASKS[2],2,2)
        good=states_for(spec,solution_poses(spec))
        self.assertTrue(make_evaluator(spec).evaluate(good,EvalContext(0))['complete'])
        for name in ('post_0','post_1','post_2','post_3','cap_0','cap_1','cap_2','cap_3','upper_load','lower_load'):
            with self.subTest(name=name):
                states=deepcopy(good);states[name].contacts=frozenset()
                self.assertFalse(make_evaluator(spec).evaluate(states,EvalContext(0))['complete'])
        states=deepcopy(good);states['upper_panel'].contacts=frozenset({'post_0','post_1'})
        self.assertFalse(make_evaluator(spec).evaluate(states,EvalContext(0))['complete'])
        self.assertFalse(make_evaluator(spec).evaluate(good,EvalContext(0,grippers_open=False))['complete'])

    def test_shelf_cap_diagnostics_distinguish_contact_from_motion(self):
        spec=build_task(TASKS[2],0,0)
        states=states_for(spec,solution_poses(spec))
        states['cap_0'].angular_velocity=np.array([0,.3,0])
        states['cap_1'].contacts=frozenset({'upper_panel'})
        result=make_evaluator(spec).evaluate(states,EvalContext(1))
        self.assertEqual(result['metrics']['cap_checks'],[False,False,True,True])
        motion,contact=result['metrics']['cap_details'][:2]
        self.assertTrue(motion['post_contact'])
        self.assertFalse(motion['quiet'])
        self.assertTrue(contact['quiet'])
        self.assertTrue(contact['panel_contact'])
        self.assertFalse(contact['post_contact'])
        self.assertFalse(result['checks']['released_complete'])

    def test_shelf_fixture_settles_supports_before_caps_and_loads(self):
        spec=build_task(TASKS[2],0,0)
        sequence=validation_cases(spec)[0]['sequence']
        self.assertEqual([set(stage['poses']) for stage in sequence],
                         [{'base',*(f'post_{i}' for i in range(4))},{'upper_panel'},
                          {f'cap_{i}' for i in range(4)},{'lower_load','upper_load'}])
        solved=solution_poses(spec)
        for stage in sequence[1:]:
            self.assertGreaterEqual(stage['repeat'],5)
            for name,pose in stage['poses'].items():
                self.assertGreater(pose['position'][2],solved[name]['position'][2])
                self.assertEqual(pose['position'][:2],solved[name]['position'][:2])

    def test_shelf_cap_roof_seats_on_tip_with_clearance_above_panel(self):
        # Prevent the old zero-clearance, competing cap/panel and cap/post
        # support planes from returning. Actual dynamic stability is checked
        # separately by the Isaac fixture, not by this geometry invariant.
        for seed in range(3):
            for layout in range(3):
                with self.subTest(seed=seed,layout=layout):
                    spec=build_task(TASKS[2],seed,layout)
                    poses=solution_poses(spec)
                    m=spec.metadata
                    self.assertAlmostEqual(m['cap_roof'],.020)
                    panel_top=poses['upper_panel']['position'][2]+m['panel_thickness']
                    for i in range(4):
                        cap=spec.objects[f'cap_{i}']
                        z=poses[f'cap_{i}']['position'][2]
                        post_tip=poses[f'post_{i}']['position'][2]+m['post_tip']
                        roof=cap['parts'][-1]
                        roof_bottom=part_vertices(roof)[:,2].min()
                        bottom=min(part_vertices(part)[:,2].min() for part in cap['parts'])
                        self.assertAlmostEqual(z+roof_bottom,post_tip)
                        self.assertAlmostEqual(z+bottom-panel_top,.002)
                        self.assertGreater(z+bottom-panel_top,.001)  # two 0.5 mm contact offsets
                        for wall in cap['parts'][:-1]:
                            vertices=part_vertices(wall)
                            lo,hi=vertices.min(0),vertices.max(0)
                            self.assertFalse(lo[0]<0<hi[0] and lo[1]<0<hi[1])
                            self.assertAlmostEqual(hi[2],m['cap_roof'])

    def test_no_phase_or_invalid_state_can_succeed(self):
        for task in TASKS:
            spec=build_task(task,0,0)
            self.assertFalse(make_evaluator(spec).evaluate({},EvalContext(0))['complete'])
            self.assertFalse(make_evaluator(spec).evaluate(states_for(spec,solution_poses(spec)),EvalContext(0,phase='preview'))['complete'])

    def test_interchangeable_posts_and_caps_do_not_require_hidden_index_matching(self):
        spec=build_task(TASKS[2],0,1)
        states=states_for(spec,solution_poses(spec))
        states['post_0'],states['post_2']=states['post_2'],states['post_0']
        states['cap_0'].contacts=frozenset({'post_2'})
        states['cap_2'].contacts=frozenset({'post_0'})
        states['cap_1'],states['cap_3']=states['cap_3'],states['cap_1']
        self.assertTrue(make_evaluator(spec).evaluate(states,EvalContext(0))['complete'])

    def test_geometrically_identical_rotations_are_accepted(self):
        spec=build_task(TASKS[2],0,1)
        states=states_for(spec,solution_poses(spec))
        for name in ['post_0','post_2','cap_1','lower_load']:
            states[name].quaternion=np.array([math.sqrt(.5),0,0,math.sqrt(.5)])
        states['upper_panel'].quaternion=np.array([0,0,0,1])
        self.assertTrue(make_evaluator(spec).evaluate(states,EvalContext(0))['complete'])

    def test_physics_negative_fixtures_do_not_become_correct_by_falling_straight_down(self):
        # This is a geometry safeguard, not a substitute for the Isaac smoke:
        # negatives must retain a horizontal/path error after vertical settling.
        for seed in range(3):
            for layout in range(3):
                pin=build_task(TASKS[1],seed,layout)
                cases={c['name']:c for c in validation_cases(pin)}
                rim=cases['pin_resting_on_rim_rejected']['sequence'][0]['poses']
                poses=deepcopy(rim)
                poses['pin']['position'][2]=solution_poses(pin)['pin']['position'][2]
                result=make_evaluator(pin).evaluate(states_for(pin,poses),EvalContext(1))
                self.assertFalse(result['complete'])
                self.assertFalse(result['checks']['through_both_plates'])
                delta=np.asarray(rim['pin']['position'])-rim['upper_plate']['position']
                local=rotation_matrix(rim['upper_plate']['quaternion']).T@delta
                self.assertAlmostEqual(local[0],.040)
                self.assertAlmostEqual(local[2]-pin.metadata['shaft_length'],pin.metadata['upper_thickness'])

                shelf=build_task(TASKS[2],seed,layout)
                case=next(c for c in validation_cases(shelf) if c['name']=='upper_load_left_on_table_rejected')
                poses=case['sequence'][0]['poses']
                states=states_for(shelf,poses)
                states['upper_load'].contacts=frozenset({'table'})
                result=make_evaluator(shelf).evaluate(states,EvalContext(1))
                self.assertFalse(result['complete'])
                self.assertFalse(result['checks']['upper_load_placed'])
                bottom=states['upper_load'].position[2]+states['upper_load'].local_vertices[:,2].min()
                self.assertAlmostEqual(bottom,0)


if __name__=='__main__':
    unittest.main()
