"""Offline integration checks around the shared procedural simulation boundary.

Isaac imports are replaced only at import boundaries. Real task specs, geometry,
contact monitor implementation and NativeEpisode methods are exercised.
"""
import ast
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from custom_benchmark.tasks.catalog import TASK_IDS, build_task, validation_cases
from custom_benchmark.tasks.common import SceneSpec, box_part, object_vertices
from custom_benchmark.simulation.native import NativeEpisode
from custom_benchmark.simulation.episode import EpisodeConfig, run_episode
from custom_benchmark.simulation.protocols import PolicyResponse


PROJECT = Path(__file__).resolve().parents[1]


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, PROJECT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _module(name, **members):
    value=ModuleType(name)
    value.__dict__.update(members)
    return value


def _contacts_class():
    contact = _load('_contract_contact_helpers','runtime/env/scene_manager/contact_monitor.py')
    with patch.dict(sys.modules, {'env.scene_manager.contact_monitor':contact}):
        placement = _load('_contract_placement','runtime/env/scene_manager/placement_monitor.py')
    with patch.dict(sys.modules, {'env.scene_manager.placement_monitor':placement}):
        return _load('_contract_task_contacts','src/custom_benchmark/simulation/task_contacts.py').TaskContactMonitor


def _procedural_class():
    package='_contract_tasks'
    base=type('TaskEnv',(),{})
    common=type('ArrangeTablewareRelationsCommon',(),{'_physics_time':lambda self:0.0,
                                                    '_grippers_open':lambda self,idx:True})
    modules={
        'env.environment.task_env':_module('env.environment.task_env',TaskEnv=base),
        'env.reward_manager.reward_manager':_module('env.reward_manager.reward_manager',RewardManager=object),
        'env.scene_manager.contact_monitor':_module('env.scene_manager.contact_monitor',to_numpy=np.asarray),
        'custom_benchmark.simulation.task_contacts':_module('custom_benchmark.simulation.task_contacts',TaskContactMonitor=object),
        package:_module(package),
        package+'.arrange_tableware_relations':_module(package+'.arrange_tableware_relations',ArrangeTablewareRelationsCommon=common),
    }
    with patch.dict(sys.modules, modules):
        return _load(package+'.procedural','runtime/task/CustomBenchmark/tasks/procedural.py').ProceduralTask


class SceneContractTests(unittest.TestCase):
    def test_stability_reports_remaining_simulation_time_without_early_credit(self):
        cls = _procedural_class()
        env = cls.__new__(cls)
        env.phase = 'execution'
        env.spec = SimpleNamespace(objects={})
        env.read_states = lambda idx: {}
        env._assessment_cache, env._stable_since, env._stable_samples = {}, {}, {}
        env.evaluators = [SimpleNamespace(evaluate=lambda *_: dict(
            complete=True, score=100., progress_score=0., completion_bonus=100., reasons=[]))]
        env._physics_time = Mock(side_effect=[1., 1.15, 1.30])
        env._assess(0)
        pending = env._assess(0)
        self.assertEqual(pending['reasons'], ['awaiting_stability'])
        self.assertAlmostEqual(pending['stability']['remaining_s'], .15)
        self.assertEqual(pending['score'], 0)
        done = env._assess(0)
        self.assertEqual(done['stability']['remaining_s'], 0)
        self.assertEqual(done['reasons'], [])
        self.assertEqual(done['score'], 100)

    def test_all_81_scenes_and_physics_sequences_are_json_safe(self):
        for task in TASK_IDS:
            for seed in range(3):
                for layout in range(3):
                    with self.subTest(task=task,seed=seed,layout=layout):
                        scene=build_task(task,seed,layout)
                        json.dumps(asdict(scene),allow_nan=False)
                        cases=validation_cases(scene)
                        json.dumps(cases,allow_nan=False)
                        self.assertTrue(any(c['expect_complete'] for c in cases))
                        self.assertTrue(any(not c['expect_complete'] for c in cases))
                        for case in cases:
                            for row in case['sequence']:
                                self.assertTrue(set(row.get('poses',{}))<=set(scene.objects))
                                for pose in row.get('poses',{}).values():
                                    self.assertEqual(len(pose['position']),3)
                                    self.assertTrue(np.isfinite(pose['position']).all())
                                    self.assertEqual(len(pose.get('quaternion',[1,0,0,0])),4)

    def test_memory_execution_text_does_not_repeat_private_goals(self):
        for task in ('restore_compartment_positions','remembered_order_sorting'):
            variants=[build_task(task,seed,layout) for seed in range(3) for layout in range(3)]
            self.assertTrue(all(spec.preview_instruction and spec.execution_poses for spec in variants))
            self.assertEqual(len({spec.instruction for spec in variants}),1)
            for spec in variants:
                private=spec.metadata.get('goals',spec.metadata.get('destinations'))
                self.assertIsInstance(private,dict)
                self.assertNotIn(json.dumps(private),spec.instruction)
                self.assertNotIn(json.dumps(private),spec.preview_instruction)


class NativeBoundaryTests(unittest.TestCase):
    def native(self, phase):
        native=NativeEpisode.__new__(NativeEpisode)
        native.actions_executed=0;native.layout_id=1;native.seed=2
        native.task_id='remembered_order_sorting';native.control_steps=2
        spec=build_task(native.task_id,2,1)
        native.env=SimpleNamespace(spec=spec,phase=phase,robot_manager=SimpleNamespace(robot_list=[]),
            _physics_time=lambda:1.0,
            gen_instruction=lambda idx:[spec.preview_instruction if native.env.phase=='preview' else spec.instruction],
            gen_detailed_instruction=lambda idx:spec.preview_instruction if native.env.phase=='preview' else spec.instruction)
        payload={'vision':{name:{'color':[[[0,0,0]]]} for name in ('cam_head','cam_left_wrist','cam_right_wrist')},
                 'state':{},'additional_info':{'frequency':25},'instruction':'cached preview text',
                 'extra_info':{'detailed_instruction':'cached preview details'}}
        native.obs=SimpleNamespace(render_for_capture=Mock(),get_obs=lambda **kw:[deepcopy(payload)])
        return native

    def test_phase_instruction_replaces_cached_description_without_private_metadata(self):
        native=self.native('preview')
        first=native.observation()
        self.assertIn('For the first 3 seconds, observe',first['instruction'])
        self.assertIn('0.04 seconds of simulation time',first['instruction'])
        native.env.phase='execution'
        second=native.observation()
        self.assertTrue(second['instruction'].startswith('Now '))
        self.assertEqual(second['instruction'],native.env.spec.instruction)
        self.assertEqual(second['extra_info']['detailed_instruction'],native.env.spec.instruction)
        self.assertNotIn('PREVIEW ONLY',json.dumps(second))
        self.assertEqual(second['additional_info']['custom_benchmark']['phase'],'execution')
        self.assertNotIn('destinations',json.dumps(second))
        self.assertNotIn('execution_poses',json.dumps(second))
        self.assertNotIn('metadata',json.dumps(second))
        self.assertEqual(set(second['vision']),{'cam_head','cam_left_wrist','cam_right_wrist'})

    def test_three_second_preview_advances_without_robot_actions(self):
        native=self.native('preview')
        native.env.dt=.01
        native.env.begin_execution=Mock(return_value=True)
        native.env.reward_action_context=lambda indices:nullcontext()
        native.env.sim_step=Mock()
        native.diagnostics=Mock(return_value={'complete':False,'score':0,'success':False})
        with patch('custom_benchmark.simulation.native.control_sequence') as sequence:
            native.finish_preview(3.0)
            sequence.assert_not_called()
        self.assertEqual(native.env.sim_step.call_count,350)
        self.assertEqual(native.actions_executed,0)
        native.env.begin_execution.assert_called_once()

    def test_missing_view_or_physics_advancement_is_rejected(self):
        native=self.native('execution')
        native.obs.get_obs=lambda **kw:[{'vision':{},'state':{},'additional_info':{}}]
        with self.assertRaisesRegex(RuntimeError,'three camera'):
            native.observation()
        native=self.native('execution')
        native.env._physics_time=Mock(side_effect=[1,1.01])
        with self.assertRaisesRegex(RuntimeError,'advanced physics'):
            native.observation()

    def test_teleport_drains_render_history_once_without_changing_normal_capture(self):
        native=self.native('execution');native.env._teleport_render_pending=True
        order=[]
        reset=Mock(side_effect=lambda *a:order.append('reset'))
        drain=Mock(side_effect=lambda *a,**kw:order.append('render') or 8)
        module=_module('env.camera_manager.capture.render_sync',wait_for_latest_cameras=drain)
        settings=SimpleNamespace(set=reset,get=Mock(return_value=False))
        carb_settings=_module('carb.settings',get_settings=lambda:settings)
        with patch.dict(sys.modules,{'env.camera_manager.capture.render_sync':module,
                                     'carb':_module('carb',settings=carb_settings),'carb.settings':carb_settings}):
            native.observation();native.observation()
        reset.assert_called_once_with('/rtx-transient/post/dlss/forceParamReset',True)
        drain.assert_called_once_with(native.env,min_passes=8,max_passes=24)
        self.assertEqual(order,['reset','render'])
        self.assertEqual(native.obs.render_for_capture.call_count,2)
        self.assertFalse(native.env._teleport_render_pending)
        self.assertEqual(native.env._last_teleport_render_passes,8)
        self.assertEqual(native.env._last_teleport_history_reset,'/rtx-transient/post/dlss/forceParamReset')
        self.assertTrue(native.env._last_teleport_history_reset_consumed)


class ProceduralHostTests(unittest.TestCase):
    def test_order_card_is_explicitly_hidden_and_preview_can_restore_it(self):
        cls=_procedural_class();host=cls.__new__(cls)
        host.spec=build_task('remembered_order_sorting',0,0);host.phase='preview';host.num_envs=1
        card=SimpleNamespace(set_visibility=Mock())
        layout=SimpleNamespace(get_instance_name=lambda idx,label:label,
                               get_scene_object=lambda idx,name:card)
        host.scene_manager=SimpleNamespace(layout_manager=layout)
        host.set_object_poses=Mock();host.reset_evaluator=Mock()
        self.assertTrue(host.begin_execution())
        card.set_visibility.assert_called_once_with(False)
        self.assertTrue(host._teleport_render_pending)
        host._set_preview_visibility(True)
        self.assertEqual(card.set_visibility.call_args.args,(True,))

    def test_begin_execution_is_single_transition_and_resets_private_evaluator(self):
        cls=_procedural_class();host=cls.__new__(cls)
        host.spec=build_task('restore_compartment_positions',0,0);host.phase='preview'
        host.set_object_poses=Mock();host.reset_evaluator=Mock()
        self.assertTrue(host.begin_execution())
        host.set_object_poses.assert_called_once_with(host.spec.execution_poses)
        host.reset_evaluator.assert_called_once()
        self.assertEqual(host.phase,'execution')
        self.assertFalse(host.begin_execution())
        self.assertEqual(host.set_object_poses.call_count,1)

    def test_read_states_subtracts_table_frame_and_keeps_contact_labels(self):
        cls=_procedural_class();host=cls.__new__(cls)
        visual={'position':[0,0,-2],'dynamic':False,'parts':[box_part([.1,.1,.01],collision=False)]}
        solid={'position':[.2,.1,.03],'parts':[box_part([.05,.05,.06])]}
        host.spec=SceneSpec('test',{'item':solid,'card':visual},'test',{})
        origin=np.array([.1,-.2,.765]);poses={'item':np.array(solid['position'])+origin,'card':np.array(visual['position'])+origin}
        bodies={name:SimpleNamespace(local_collision_vertices=object_vertices(obj) if name=='item' else np.empty((0,3)),
                    get_linear_velocity=lambda:np.array([.01,0,0]),get_angular_velocity=lambda:np.zeros(3))
                for name,obj in host.spec.objects.items()}
        layout=SimpleNamespace(table_info=[{'pos':[.1,-.2,0],'height':.765}],
            get_instance_name=lambda idx,label:label,get_scene_object=lambda idx,name:bodies[name],
            get_instance_pose=lambda env_idx,inst_name:(poses[inst_name],[1,0,0,0]))
        host.scene_manager=SimpleNamespace(layout_manager=layout)
        host.placement_monitor=SimpleNamespace(contacts=[{'item':{'receiving_tray','table'}}],is_held=lambda idx,label:label=='item')
        states=host.read_states()
        np.testing.assert_allclose(states['item'].position,solid['position'])
        self.assertEqual(states['item'].contacts,frozenset({'receiving_tray','table'}))
        self.assertFalse(states['item'].released)
        self.assertTrue(states['card'].released)
        self.assertGreater(len(states['card'].local_vertices),0)

    def test_pose_teleport_uses_each_body_backend_and_world_frame(self):
        cls=_procedural_class();host=cls.__new__(cls)

        class BackendArray:
            def __init__(self,value,device):
                self.value=value.copy();self.device=device

        converted={}

        def body(name,device):
            converted[name]=[]

            def convert(value,*,device):
                self.assertIsInstance(value,np.ndarray)
                self.assertEqual(value.dtype,np.dtype('float32'))
                result=BackendArray(value,device)
                converted[name].append(result)
                return result

            return SimpleNamespace(_backend_utils=SimpleNamespace(convert=Mock(side_effect=convert)),
                                   _device=device,set_world_pose=Mock(),set_linear_velocity=Mock(),
                                   set_angular_velocity=Mock())

        bodies={'item':body('item','cpu'),'card':body('card','cuda:3')}
        host.spec=SceneSpec('test',{'item':{'dynamic':True},'card':{}},'test')
        layout=SimpleNamespace(table_info=[{'pos':[0,0,0],'height':0},
                                         {'pos':[.1,-.2,0],'height':.765}],
            get_instance_name=Mock(side_effect=lambda idx,label:label),
            get_scene_object=Mock(side_effect=lambda idx,name:bodies[name]))
        host.scene_manager=SimpleNamespace(layout_manager=layout,
                                           env_origins=[np.zeros(3),np.array([10,-3,.5])])
        host._assessment_cache={1:('stale','stale')}
        poses={'item':{'position':[.2,.1,.03],'quaternion':[0,0,0,1]},
               'card':{'position':[-.1,.2,-2]}}
        host.set_object_poses(poses,idx=1)
        for name,obj in bodies.items():
            with self.subTest(body=name):
                self.assertEqual(obj._backend_utils.convert.call_count,4)
                self.assertEqual(len(converted[name]),4)
                position,orientation=([obj.set_world_pose.call_args.kwargs[key]
                                      for key in ('position','orientation')])
                linear=obj.set_linear_velocity.call_args.args[0]
                angular=obj.set_angular_velocity.call_args.args[0]
                for actual,expected in zip((position,orientation,linear,angular),converted[name]):
                    self.assertIs(actual,expected)
                    self.assertEqual(actual.device,obj._device)
                np.testing.assert_allclose(position.value,np.array(poses[name]['position'])+[10.1,-3.2,1.265],rtol=1e-6)
                np.testing.assert_allclose(orientation.value,poses[name].get('quaternion',[1,0,0,0]))
                np.testing.assert_array_equal(linear.value,np.zeros(3))
                np.testing.assert_array_equal(angular.value,np.zeros(3))
        self.assertEqual([call.args[0] for call in layout.get_instance_name.call_args_list],[1,1])
        self.assertEqual([call.args[0] for call in layout.get_scene_object.call_args_list],[1,1])
        self.assertFalse(host._assessment_cache)

    def test_kinematic_preview_card_moves_without_velocity_setters(self):
        cls=_procedural_class();host=cls.__new__(cls)
        host.spec=SceneSpec('test',{'card':{'dynamic':False}},'test')
        convert=Mock(side_effect=lambda value,device:SimpleNamespace(value=value.copy(),device=device))
        card=SimpleNamespace(_backend_utils=SimpleNamespace(convert=convert),_device='cpu',
                             set_world_pose=Mock(),
                             set_linear_velocity=Mock(side_effect=AssertionError('Kinematic velocity setter')),
                             set_angular_velocity=Mock(side_effect=AssertionError('Kinematic velocity setter')))
        layout=SimpleNamespace(table_info=[{'pos':[0,0,0],'height':.765}],
                               get_instance_name=lambda idx,label:label,get_scene_object=lambda idx,name:card)
        host.scene_manager=SimpleNamespace(layout_manager=layout,env_origins=[np.zeros(3)])
        host._assessment_cache={0:('old','old')}
        host.set_object_poses({'card':{'position':[0,0,-2]}})
        self.assertEqual(convert.call_count,2)
        card.set_world_pose.assert_called_once()
        np.testing.assert_allclose(card.set_world_pose.call_args.kwargs['position'].value,[0,0,-1.235])
        np.testing.assert_allclose(card.set_world_pose.call_args.kwargs['orientation'].value,[1,0,0,0])
        card.set_linear_velocity.assert_not_called();card.set_angular_velocity.assert_not_called()
        self.assertFalse(host._assessment_cache)


class EpisodePreviewTests(unittest.TestCase):
    def test_preview_transitions_before_first_action_request(self):
        def command(value):
            return {'left_arm_joint_state':[value]*6,'right_arm_joint_state':[value]*6,
                    'left_ee_joint_state':[1.0],'right_ee_joint_state':[1.0]}

        fresh=command(.3)
        applied=[];seen=[];requests=[]
        native=Mock(actions_executed=0)
        phase=['preview']
        native.physics_time.side_effect=lambda:float(native.actions_executed)
        native.observation.side_effect=lambda:{'additional_info':{'custom_benchmark':{'phase':phase[0]}}}
        native.finish_preview.side_effect=lambda seconds:phase.__setitem__(0,'execution')
        native.diagnostics.side_effect=lambda:{'score':100 if native.actions_executed>=2 else 0,
                                               'success':native.actions_executed>=2}

        def apply(action):
            applied.append(action)
            native.actions_executed+=1
            return {'score':100,'success':True}

        native.apply_action.side_effect=apply
        policy=Mock(probe_kind=None)
        policy.update_obs.side_effect=lambda obs:seen.append(obs['additional_info']['custom_benchmark']['phase'])
        responses=iter([PolicyResponse('actions',[fresh])])

        def get_action():
            requests.append(list(seen))
            return next(responses)

        policy.get_action.side_effect=get_action
        recorder=Mock()
        recorder.close.return_value={}
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            layout=root/'Eval_Layout/CustomBenchmark/arx_x5/0/remembered_order_sorting_0.json'
            layout.parent.mkdir(parents=True);layout.write_text('{}',encoding='utf-8')
            config=EpisodeConfig(root,layout,root/'output',task_id='remembered_order_sorting',
                                 record_video=False)
            with patch('custom_benchmark.simulation.episode.asset_preflight',return_value={'assets_root':str(root)}), \
                 patch('custom_benchmark.simulation.native.NativeEpisode',return_value=native), \
                 patch('custom_benchmark.simulation.episode.EpisodeRecorder',return_value=recorder):
                result=run_episode(config,policy,app=object())
            self.assertTrue(result['success'],result.get('reason'))
            self.assertEqual(result['executed_action_steps'],1)
            self.assertEqual(applied,[fresh])
            self.assertEqual(seen,['preview','execution','execution'])
            self.assertEqual(requests,[['preview','execution']])
            self.assertEqual(recorder.begin_action.call_count,1)


class AuthoredColliderTests(unittest.TestCase):
    def construct(self,physics):
        # Execute the real wrapper class with only SDK dependencies substituted.
        # In particular the real constructor chooses how geometry is authored.
        path=PROJECT/'runtime/env/scene_manager/objects/rigid.py'
        tree=ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
        definition=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='RigidObject')
        geometry_calls=[]

        class Geometry:
            def __init__(self,**kwargs):
                geometry_calls.append(kwargs)

        class Rigid:
            def __init__(self,**kwargs):
                pass

        prim=Mock();prim.IsValid.return_value=True
        prim.GetStage.return_value.GetPrimAtPath.return_value=prim
        collision_api=object()
        enable_tree=Mock();disable_nested=Mock();contact_report=Mock()
        namespace=dict(SingleGeometryPrim=Geometry,SingleRigidPrim=Rigid,DictConfig=dict,
            torch=SimpleNamespace(Tensor=type('Tensor',(),{}),tensor=Mock(side_effect=np.asarray)),np=np,
            UsdPhysics=SimpleNamespace(MassAPI=object(),CollisionAPI=collision_api),
            UsdShade=SimpleNamespace(MaterialBindingAPI=object(),Tokens=SimpleNamespace(strongerThanDescendants='strong')),
            LayoutManager=SimpleNamespace(decode_inst_name=lambda name:('component',0)),
            get_prim_at_path=lambda path:prim,find_unique_string_name=lambda name,predicate:name,
            is_prim_path_valid=lambda path:False,PhysicsMaterial=Mock(),get_or_apply_api=Mock(),
            enable_collision_tree=enable_tree,disable_nested_rigid_bodies=disable_nested,
            enable_contact_report=contact_report,set_kinematic_body=Mock(),MAX_RIGID_MASS=.5)
        exec(compile(ast.Module(body=[definition],type_ignores=[]),str(path),'exec'),namespace)
        cls=namespace['RigidObject']
        with patch.multiple(cls,_find_mass_api_prim=Mock(return_value=None),
                            _read_asset_mass=Mock(return_value=None),_read_asset_diagonal_inertia=Mock(return_value=None),
                            _read_mass_attribute=Mock(return_value=None),_setup_physics=Mock()):
            self.rigid_instance=cls('/World/components/component_0000',None,{'physics':physics},[0,0,0],[0,0,0],[1,0,0,0],[1,1,1])
        return geometry_calls,prim,collision_api,enable_tree,disable_nested,contact_report

    def test_authored_compound_never_enables_root_or_visual_collision(self):
        for collision in (False,True):
            with self.subTest(collision=collision):
                calls,prim,api,tree,disable,report=self.construct(
                    {'collision':collision,'authored_colliders_only':True,'contact_report':True})
                self.assertIs(calls[0]['collision'],False)
                prim.RemoveAPI.assert_called_once_with(api)
                tree.assert_not_called()
                disable.assert_called_once_with(prim)
                report.assert_called_once_with(prim,threshold=0.0,include_colliders=False)

    def test_existing_collision_behavior_is_unchanged_without_opt_in(self):
        for collision in (False,True):
            with self.subTest(collision=collision):
                calls,prim,api,tree,disable,report=self.construct({'collision':collision})
                self.assertIs(calls[0]['collision'],collision)
                prim.RemoveAPI.assert_not_called()
                if collision:tree.assert_called_once_with(prim)
                else:tree.assert_not_called()

    def test_default_velocity_reset_skips_kinematics_but_keeps_dynamic_defaults(self):
        for physics in ({'kinematic':True},{'kinematic':False},{}):
            with self.subTest(physics=physics):
                self.construct(physics)
                obj=self.rigid_instance
                obj.set_linear_velocity=Mock();obj.set_angular_velocity=Mock()
                obj._default_linear_velocity=[.1,.2,.3];obj._default_angular_velocity=[.4,.5,.6]
                obj._apply_default_velocities()
                if physics.get('kinematic',False):
                    obj.set_linear_velocity.assert_not_called();obj.set_angular_velocity.assert_not_called()
                else:
                    obj.set_linear_velocity.assert_called_once();obj.set_angular_velocity.assert_called_once()
                    np.testing.assert_allclose(obj.set_linear_velocity.call_args.args[0],[.1,.2,.3])
                    np.testing.assert_allclose(obj.set_angular_velocity.call_args.args[0],[.4,.5,.6])
                    obj.set_linear_velocity.reset_mock();obj.set_angular_velocity.reset_mock()
                    obj._default_linear_velocity=None
                    obj._apply_default_velocities()
                    obj.set_linear_velocity.assert_not_called();obj.set_angular_velocity.assert_called_once()


class TaskContactMonitorTests(unittest.TestCase):
    def monitor(self, root='/World/env0'):
        monitor=_contacts_class()(1,{'item':'table','tray':'table'})
        layout=SimpleNamespace(get_instance_name=lambda env_idx,label:label,
                              get_scene_object=lambda idx,name:SimpleNamespace(prim_path=root+'/'+name))
        scene=SimpleNamespace(layout_manager=layout,env_roots=[root],env_origins=[np.array([10,0,0])],
                              _tables=[SimpleNamespace(prim_path=root+'/Table')])
        robot=SimpleNamespace(type='target',SceneCfg=SimpleNamespace(prim_path=root+'/robot'),
                              gripper_finger_links=('finger1','finger2'))
        sim=SimpleNamespace(post_physics_step_callback=Mock())
        old_callback=sim.post_physics_step_callback
        monitor.start(sim,scene,SimpleNamespace(robot_list=[robot]));monitor.bind_scene()
        return monitor,sim,old_callback

    def test_attach_reset_and_stop_restore_callback_and_clear_evidence(self):
        monitor,sim,old=self.monitor()
        self.assertEqual(sim.post_physics_step_callback,monitor._on_post_physics_step)
        monitor.contacts[0]['item'].add('tray');monitor._held[0].add('item')
        monitor.reset()
        self.assertEqual(dict(monitor.contacts[0]),{});self.assertFalse(monitor.is_held(0,'item'))
        self.assertTrue(monitor._bound)
        monitor.stop()
        self.assertIs(sim.post_physics_step_callback,old)
        self.assertFalse(monitor._bound)

    def test_object_contacts_and_two_finger_hold_are_real_action_window_evidence(self):
        monitor,sim,old=self.monitor();monitor.begin_action([0],[False])
        pairs=[('item','tray'),('item','Table'),('item','robot/finger1'),('item','robot/finger2')]
        headers=[SimpleNamespace(actor0='/World/env0/'+a+'/mesh',actor1='/World/env0/'+b+'/mesh',
                                 num_contact_data=1,contact_data_offset=i) for i,(a,b) in enumerate(pairs)]
        data=[SimpleNamespace(impulse=[0,0,.1],position=[10.1,0,.8]) for _ in pairs]
        physx=_module('omni.physx',get_physx_simulation_interface=lambda:SimpleNamespace(get_contact_report=lambda:(headers,data)))
        pxr=_module('pxr',PhysicsSchemaTools=SimpleNamespace(intToSdfPath=lambda x:x))
        with patch.dict(sys.modules,{'omni.physx':physx,'pxr':pxr}):
            sim.post_physics_step_callback()
        old.assert_called_once()
        self.assertEqual(monitor.contacts[0]['item'],{'tray','table'})
        self.assertEqual(monitor.contacts[0]['tray'],{'item'})
        self.assertTrue(monitor.is_held(0,'item'))
        np.testing.assert_allclose(monitor.get_support_points(0,'item','table')[0],[.1,0,.8])
        monitor.end_action();monitor.begin_action([0],[False])
        self.assertFalse(monitor.is_held(0,'item'));self.assertFalse(monitor.contacts[0])
        monitor.stop()

    def test_shared_reports_follow_physical_actor_paths_and_expire_each_substep(self):
        monitors = [self.monitor('/World/envs/env_' + str(i)) for i in range(2)]
        callbacks = []
        def subscribe(callback):
            callbacks.append(callback)
            return object()
        simulation = SimpleNamespace(subscribe_contact_report_events=subscribe)
        for monitor, _, _ in monitors:
            self.addCleanup(monitor.stop)
            monitor.subscribe_scene_reports(simulation)
            monitor.begin_action([0])
        (first, clock0, _), (second, clock1, _) = monitors
        pxr = _module('pxr', PhysicsSchemaTools=SimpleNamespace(intToSdfPath=str))
        def report(slot, support, impulse=.1, other=None):
            header = SimpleNamespace(actor0=f'/World/envs/env_{slot}/item/mesh',
                                     actor1=f'/World/envs/env_{other if other is not None else slot}/{support}',
                                     num_contact_data=1, contact_data_offset=0)
            point = SimpleNamespace(impulse=[0,0,impulse], position=np.array([10.1,0,.8]))
            for callback in callbacks:
                callback([header],[point])
            point.position[:] = 0  # simulate reuse of the native buffer
        with patch.dict(sys.modules, {'pxr':pxr}):
            report(0, 'tray')
            clock0.post_physics_step_callback()
            report(1, 'Table')
            report(1, 'tray', other=0)
            report(1, 'tray', impulse=0)
            report(1, 'robot/finger1')
            report(1, 'robot/finger2')
            clock1.post_physics_step_callback()
            self.assertEqual(second.contacts[0]['item'], {'table'})
            self.assertTrue(second.is_held(0, 'item'))
            np.testing.assert_allclose(second.get_support_points(0,'item','table')[0], [.1,0,.8])
            clock1.post_physics_step_callback()
            self.assertFalse(second.contacts[0])
            self.assertFalse(second.is_held(0,'item'))
            self.assertEqual(second.contact_substeps, 1)
            self.assertEqual(first.contacts[0]['item'], {'tray'})
            report(1, 'tray')
            second.reset()
            second.begin_action([0])
            clock1.post_physics_step_callback()
            self.assertFalse(second.contacts[0])
            self.assertEqual(second.contact_substeps, 0)

    def test_shared_report_errors_reach_simulation_instead_of_scoring_empty_contacts(self):
        monitor, clock, _ = self.monitor()
        self.addCleanup(monitor.stop)
        with self.assertRaisesRegex(RuntimeError, 'subscribe'):
            monitor.subscribe_scene_reports(SimpleNamespace(subscribe_contact_report_events=lambda cb: None))
        monitor.subscribe_scene_reports(SimpleNamespace(subscribe_contact_report_events=lambda cb: cb))
        monitor.begin_action([0])
        with patch.dict(sys.modules, {'pxr':_module('pxr', PhysicsSchemaTools=object())}):
            monitor._subscription([object()], [])
        with self.assertRaisesRegex(RuntimeError, 'contact callback failed'):
            clock.post_physics_step_callback()
        monitor.stop()
        self.assertIsNone(monitor._subscription)


if __name__=='__main__':
    unittest.main()
