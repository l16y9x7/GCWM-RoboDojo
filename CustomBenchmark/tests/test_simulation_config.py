"""Task-specific solver configuration, without importing the Isaac runtime."""
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from custom_benchmark.simulation.config import build_config


class AttrDict(dict):
    __getattr__=dict.__getitem__
    __setattr__=dict.__setitem__

    def setdefault(self,key,default=None):
        return super().setdefault(key,as_config(default))


def as_config(value):
    if isinstance(value,dict):return AttrDict({key:as_config(item) for key,item in value.items()})
    if isinstance(value,list):return [as_config(item) for item in value]
    return value


def module(name,**members):
    value=ModuleType(name)
    value.__dict__.update(members)
    return value


class SimulationConfigTests(unittest.TestCase):
    def config(self,task):
        def load_yaml(path):
            if path.name=='arx_x5.yml':
                return {'config':{key:'test' for key in ('sim','scene','camera','robot')},
                        'observation':{'collect_freq':25}}
            if path.parent.name=='sim':
                return {'dt':.004,'decimation':1,'scene':{'num_envs':10},
                        'physx':{'enable_stabilization':False,'solver_type':1,
                                 'enable_external_forces_every_iteration':False}}
            if path.parent.name=='robot':return {'robots':[{'need_planner':True}]}
            return {}
        modules={
            'omegaconf':module('omegaconf',OmegaConf=SimpleNamespace(create=as_config)),
            'utils.load_file':module('utils.load_file',load_yaml=load_yaml),
            'utils.pipeline_utils':module('utils.pipeline_utils',process_randomization=lambda cfg:cfg,
                process_config=lambda cfg,task:(cfg,None)),
            'custom_benchmark.tasks.catalog':module('custom_benchmark.tasks.catalog',
                TASK_IDS=('assemble_two_level_shelf','insert_slider_into_rail','match_containers_and_lids'),
                build_task=lambda *args:SimpleNamespace(objects={})),
        }
        with patch.dict(sys.modules,modules):return build_config(task)

    def test_shelf_uses_pgs_without_changing_timestep_or_stabilization(self):
        cfg=self.config('assemble_two_level_shelf')
        self.assertEqual(cfg.sim.physx.min_position_iteration_count,64)
        self.assertEqual(cfg.sim.physx.min_velocity_iteration_count,4)
        self.assertEqual(cfg.sim.physx.solver_type,0)
        self.assertFalse(cfg.sim.physx.enable_stabilization)
        self.assertTrue(cfg.sim.physx.enable_external_forces_every_iteration)
        self.assertEqual((cfg.sim.dt,cfg.sim.decimation),(.004,1))
        self.assertEqual(cfg.sim.device,'cpu')

    def test_other_tasks_keep_the_original_solver_configuration(self):
        for task in ('insert_slider_into_rail','match_containers_and_lids','arrange_tableware_relations'):
            with self.subTest(task=task):
                cfg=self.config(task)
                self.assertEqual(dict(cfg.sim.physx),{'enable_stabilization':False,'solver_type':1,
                                                    'enable_external_forces_every_iteration':False})
                self.assertEqual(cfg.sim.dt,.004)


if __name__=='__main__':unittest.main()
