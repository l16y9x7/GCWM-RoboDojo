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
        contacts={'base':('table',),'upper_panel':tuple(f'post_{i}' for i in range(4))}
        contacts.update({f'post_{i}':('base',) for i in range(4)})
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

    def test_pin_wall_contact_and_bounded_penetration(self):
        spec=build_task(TASKS[1],0,0)
        evaluator=make_evaluator(spec)
        margin=(spec.metadata['hole_width']-spec.metadata['shaft_width'])/2
        for extra,ok in ((0,True),(.0005,True),(.00051,False)):
            with self.subTest(extra=extra):
                states=states_for(spec,solution_poses(spec))
                axis=rotation_matrix(states['lower_plate'].quaternion)[:,0]
                states['upper_plate'].position+=axis*.003
                states['pin'].position+=axis*(margin+extra)
                result=evaluator.evaluate(states,EvalContext(0))
                self.assertEqual(result['complete'],ok,result)
                self.assertTrue(result['checks']['head_seated'])
                holes=result['metrics']['holes']
                self.assertTrue(holes['upper_plate']['passes'])
                self.assertEqual(holes['lower_plate']['passes'],ok)
                self.assertAlmostEqual(min(holes['lower_plate']['face_clearance_m']),-extra)
                json.dumps(result)

    def test_pin_head_tip_and_passage_are_independent(self):
        spec=build_task(TASKS[1],0,0)
        evaluator=make_evaluator(spec)
        for lift,through,seated,protrudes,above_table in (
            (0,True,True,True,True),(.005,True,False,True,True),
            (.015,False,False,False,True),(-.012,False,False,True,False)):
            with self.subTest(lift=lift):
                states=states_for(spec,solution_poses(spec))
                states['pin'].position[2]+=lift
                checks=evaluator.evaluate(states,EvalContext(0))['checks']
                self.assertEqual(checks['through_both_plates'],through)
                self.assertEqual(checks['head_seated'],seated)
                self.assertEqual(checks['tip_protrudes'],protrudes)
                self.assertEqual(checks['tip_clear_of_table'],above_table)

    def test_both_pin_plates_have_clear_through_holes(self):
        spec=build_task(TASKS[1],0,0)
        for name in ('lower_plate','upper_plate'):
            for part in spec.objects[name]['parts']:
                points=part_vertices(part);lo,hi=points.min(0),points.max(0)
                self.assertFalse(lo[0]<0<hi[0] and lo[1]<0<hi[1])

    def test_rail_gate_uses_clearance_at_the_crossing(self):
        spec=build_task(TASKS[0],0,1)  # rail aligned with world axes
        origin=np.asarray(spec.objects['rail']['position'])+[0,spec.metadata['entry_y'],0]
        def score_path(samples):
            evaluator=make_evaluator(spec)
            for stamp,(x,y,z,yaw) in enumerate(samples):
                half=math.radians(yaw)/2
                pose={'position':origin+[x,y,z],'quaternion':[math.cos(half),0,0,math.sin(half)]}
                result=evaluator.evaluate(states_for(spec,{'slider':pose}),EvalContext(stamp))
            return result['score']

        for x,z,yaw,expected in [(0,.016,0,30), (0,.010,12,30), (.005,.010,7,0),
                                 (0,.025,0,0), (0,.010,90,0)]:
            with self.subTest(x=x,z=z,yaw=yaw):
                self.assertEqual(score_path([(x,-.01,z,yaw),(x,.01,z,yaw)]),expected)
        # Finishes centering before the crossing versus lowering from above after it.
        self.assertEqual(score_path([(.008,-.040,.010,0),(0,.002,.010,0)]),30)
        self.assertEqual(score_path([(0,-.002,.060,0),(0,.035,.010,0)]),0)

    def test_rail_entry_credit_survives_withdrawal_but_full_score_requires_valid_reentry(self):
        spec=build_task(TASKS[0],0,2)  # rotated rail
        rail=spec.objects['rail']
        origin=np.asarray(rail['position'])
        rotation=rotation_matrix(rail['quaternion'])
        entry=spec.metadata['entry_y']
        terminal=spec.metadata['terminal_y']
        evaluator=make_evaluator(spec)
        def score(t,y,z=.010,phase='execution'):
            pose={'position':origin+rotation@[0,y,z],'quaternion':rail['quaternion']}
            return evaluator.evaluate(states_for(spec,{'slider':pose}),EvalContext(t,phase))['score']

        self.assertEqual(score(0,entry-.02),0)
        self.assertEqual(score(1,entry+.01),30)
        self.assertEqual(score(2,entry+.02,.016),30)
        self.assertEqual(score(3,entry-.04),30)
        self.assertEqual(score(4,terminal,.080),30)
        self.assertEqual(score(5,terminal),30)
        self.assertEqual(score(6,entry-.02),30)
        self.assertEqual(score(7,entry+.01),30)
        self.assertEqual(score(8,terminal,.016),30)
        self.assertEqual(score(9,terminal),100)
        self.assertEqual(score(0,terminal),0)

    def test_shelf_scores_each_distinct_seated_post_and_all_four_supports(self):
        spec=build_task(TASKS[2],2,2)
        self.assertEqual(set(spec.objects),{'base','upper_panel',*(f'post_{i}' for i in range(4))})
        for n in range(5):
            goals=solution_poses(spec)
            subset={name:goals[name] for name in ['base',*(f'post_{i}' for i in range(n))]}
            result=make_evaluator(spec).evaluate(states_for(spec,subset),EvalContext(0))
            self.assertEqual(result['score'],n*10)
        states=states_for(spec,goals)
        self.assertEqual(make_evaluator(spec).evaluate(states,EvalContext(0))['score'],100)
        states['upper_panel'].contacts=frozenset({'post_0','post_1','post_2'})
        self.assertEqual(make_evaluator(spec).evaluate(states,EvalContext(0))['score'],40)

    def test_no_phase_or_invalid_state_can_succeed(self):
        for task in TASKS:
            spec=build_task(task,0,0)
            self.assertFalse(make_evaluator(spec).evaluate({},EvalContext(0))['complete'])
            self.assertFalse(make_evaluator(spec).evaluate(states_for(spec,solution_poses(spec)),EvalContext(0,phase='preview'))['complete'])

    def test_interchangeable_posts_do_not_require_hidden_index_matching(self):
        spec=build_task(TASKS[2],0,1)
        states=states_for(spec,solution_poses(spec))
        states['post_0'],states['post_2']=states['post_2'],states['post_0']
        self.assertTrue(make_evaluator(spec).evaluate(states,EvalContext(0))['complete'])

    def test_geometrically_identical_rotations_are_accepted(self):
        spec=build_task(TASKS[2],0,1)
        states=states_for(spec,solution_poses(spec))
        for name in ['post_0','post_2']:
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



if __name__=='__main__':
    unittest.main()
