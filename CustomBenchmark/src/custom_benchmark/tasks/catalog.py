"""Explicit routing for the nine additional task implementations."""
from importlib import import_module
from .common import validate_spec

MODULE_TASKS = {
    'generalization': ('match_containers_and_lids','retrieve_from_storage_rack','sort_by_comparative_conditions'),
    'memory_packing': ('restore_compartment_positions','remembered_order_sorting','partition_pack_close_box'),
    'assembly': ('insert_slider_into_rail','connect_plates_with_pin','assemble_two_level_shelf'),
}
TASK_IDS=tuple(task for names in MODULE_TASKS.values() for task in names)

def module_for(task_id):
    for module,names in MODULE_TASKS.items():
        if task_id in names:return import_module('.'+module,__package__)
    raise ValueError('Unknown implemented task: '+str(task_id))

def build_task(task_id,seed=0,layout_id=0):
    if type(seed)!=int or type(layout_id)!=int or seed not in (0,1,2) or layout_id not in (0,1,2):
        raise ValueError('Additional tasks provide seeds 0..2 and layouts 0..2')
    return validate_spec(module_for(task_id).build_task(task_id,seed,layout_id))

def make_evaluator(spec):
    return module_for(spec.task_id).make_evaluator(spec)

def validation_cases(spec):
    return module_for(spec.task_id).validation_cases(spec)
