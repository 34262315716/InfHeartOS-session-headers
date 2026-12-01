"""Focused practice routes with explicit objects, plans and recovery evidence.

The recovery exercise is entirely local. Its prepared mistake never submits a
model request, and stopping future practice actions does not undo past changes.
"""
from __future__ import annotations

import json

from .capabilities import JsonValue, get_capability
from .course_types import JourneyCourse, JourneyStep, MaterialInput


def _input(step: JourneyStep, name: str = '') -> MaterialInput:
    return MaterialInput(name or step.output_id, step.id, step.output_id, step.output_type)


def _step(step_id: str, title: str, instruction: str, capability_id: str, *,
          parameters: dict[str, JsonValue] | None = None,
          inputs: tuple[MaterialInput, ...] = (), after: tuple[str, ...] = (),
          hint: str = '', target: str = '', action: str = 'Continue practice') -> JourneyStep:
    capability = get_capability(capability_id)
    return JourneyStep(step_id, title, instruction, hint, capability.event, target, action,
        requires_task=capability.requires_task, requires_artifact=bool(capability.output_type),
        capability_id=capability_id, parameters_json=json.dumps(parameters or {}, sort_keys=True),
        depends_on=tuple(dict.fromkeys((*after, *(item.step_id for item in inputs)))),
        inputs=inputs, output_id=step_id if capability.output_type else '', output_type=capability.output_type)


_build_plan = _step('build_plan', 'Prepare a small practice scene',
    'Read the plan for a base and an oversized sign in this separate practice scene.', 'genesis.plan',
    parameters={'goal': 'Create two separate editable cubes in the practice scene: a base with dimensions '
        '(2, 0.6, 1.2) at (0, 0, 0.6), and an intentionally oversized sign with dimensions '
        '(3, 0.1, 0.6) at (0, -0.35, 1.4). Keep the sign oversized for the later revision exercise. '
        'Do not transform either object in this first plan.'},
    target='genesis.plan', action='Prepare the Agent Mode task',
    hint='Agent Mode requires your configured service. Review the plan before approving any scene changes.')
_build_approval = _step('build_approve', 'Approve the practice scene',
    'Approve creation of only the base and sign described in the plan.', 'genesis.approve',
    inputs=(_input(_build_plan),), target='genesis.approve', action='Review the plan card')
_base = _step('base', 'Create the practice base',
    'Let the approved plan create the base, then check its dimensions.', 'scene.create_primitive',
    parameters={'shape': 'cube', 'dimensions': [2, .6, 1.2], 'location': [0, 0, .6], 'name': 'Practice base'},
    inputs=(_input(_build_plan),), after=(_build_approval.id,),
    target='genesis.results', action='Inspect the Agent Mode result')
_sign = _step('sign', 'Create the oversized sign',
    'Keep this sign oversized so you can practice changing one selected part.', 'scene.create_primitive',
    parameters={'shape': 'cube', 'dimensions': [3, .1, .6], 'location': [0, -.35, 1.4], 'name': 'Practice sign'},
    inputs=(_input(_build_plan),), after=(_build_approval.id, _base.id),
    target='genesis.results', action='Inspect the Agent Mode result')
_select = _step('select', 'Select the part to change',
    'Select the oversized sign and check that the base is not the active target.', 'scene.select',
    inputs=(_input(_sign),), target='scene.selection', action='Select the sign')
_reference = _step('reference', 'Reference the selected object',
    'Attach this sign to the training conversation as the object to revise.', 'scene.reference',
    inputs=(_input(_sign),), after=(_select.id,), target='genesis.attachments',
    action='Reference the selected sign',
    hint='The reference identifies this exact practice object. It does not select every object in the scene.')
_revision_plan = _step('revision_plan', 'Plan one local correction',
    'Review a new plan that reduces the sign width while preserving the base.', 'genesis.plan',
    parameters={'goal': 'Transform only the referenced Practice sign. Set its scale to (0.6, 1, 1), '
        'keeping location (0, -0.35, 1.4) and rotation (0, 0, 0). Its width becomes 1.8 Blender units. '
        'Do not recreate the sign, change the Practice base, or add other objects.'},
    inputs=(_input(_sign),), after=(_reference.id,),
    target='genesis.plan', action='Prepare the Agent Mode task',
    hint='This is a new approval for a specific change. The earlier approval only covered creating the two objects.')
_revision_approval = _step('revision_approve', 'Approve only the selected change',
    'Confirm that this plan only changes the sign width, then approve it.', 'genesis.approve',
    inputs=(_input(_revision_plan),), target='genesis.approve', action='Review the plan card')
_resize = _step('resize', 'Apply the sign correction',
    'Let the approved plan reduce only the sign width.', 'scene.transform_object',
    parameters={'scale': [.6, 1, 1], 'location': [0, -.35, 1.4], 'rotation': [0, 0, 0]},
    inputs=(_input(_sign), _input(_revision_plan)), after=(_revision_approval.id,),
    target='genesis.results', action='Inspect the Agent Mode result')
_compare = _step('compare', 'Compare the object before and after',
    'Compare the saved sign dimensions and transforms before and after the correction.', 'material.compare',
    inputs=(_input(_sign, 'before'), _input(_resize, 'after')),
    target='training.comparison', action='Compare both versions',
    hint='The comparison uses two verified snapshots of the same object, not a generated illustration.')
_check_base = _step('check_base', 'Check the part that should stay',
    'Inspect the base: its dimensions should remain 2 by 0.6 by 1.2 Blender units.', 'material.inspect',
    inputs=(_input(_base),), after=(_compare.id,), target='scene.selection', action='Inspect the result',
    hint='Check both the intended correction and the part the plan was meant to preserve.')
_revision_project = _step('project', 'Keep the editable work',
    'Save the corrected sign and its base in a separate practice project.', 'export.project',
    inputs=(_input(_base), _input(_resize)), after=(_check_base.id,),
    target='training.export.project', action='Save practice project')
_revision_delivery = _step('delivery', 'Find your saved work',
    'Open and check the files from this practice.', 'export.verify', inputs=(_input(_revision_project),),
    target='training.export.location', action='Verify saved files')

LOCAL_REVISION = JourneyCourse('skill_local_revision', 'S2', 'Local changes and result checks',
    'Select one object, approve a bounded correction, and compare the actual result.',
    'About 5–10 minutes', 'emblem', (
        _build_plan, _build_approval, _base, _sign, _select, _reference, _revision_plan,
        _revision_approval, _resize, _compare, _check_base, _revision_project, _revision_delivery,
    ), live_supported=True,
    goal='Select one object, approve a bounded correction, and compare the actual result.')


_sample = _step('sample', 'Prepare an offline recovery exercise',
    'Place the local course image in this separate practice scene.', 'scene.sample',
    target='scene.selection', action='Place training sample',
    hint='This entire exercise runs locally. No model request or service account is needed.')
_checkpoint = _step('checkpoint', 'Save a known good state',
    'Save a checkpoint before changing the practice object.', 'checkpoint.save', after=(_sample.id,),
    target='training.checkpoint', action='Save a checkpoint',
    hint='This checkpoint contains only objects owned by this practice attempt.')
_mistake = _step('mistake', 'Make a recoverable practice change',
    'Move the practice image away from its saved position to demonstrate an unwanted change.',
    'scene.practice_transform', parameters={'location': [2, 0, 1]},
    inputs=(_input(_sample),), after=(_checkpoint.id,), target='scene.selection',
    action='Apply the local practice change',
    hint='This prepared local change affects only the bound practice object.')
_stop = _step('stop', 'Stop further practice actions',
    'Stop new actions in this practice before restoring its saved state.', 'practice.stop', after=(_mistake.id,),
    target='genesis.stop', action='Stop further actions',
    hint='Stopping prevents further practice dispatch. It does not undo completed changes or guarantee cancellation of requests already sent.')
_restore = _step('restore', 'Restore the practice checkpoint',
    'Restore the checkpoint after practice actions have stopped.', 'checkpoint.restore',
    inputs=(_input(_checkpoint),), after=(_stop.id,),
    target='training.checkpoint', action='Restore the checkpoint',
    hint='Only this attempt’s practice objects are restored. The rest of your project is outside this checkpoint.')
_restored_check = _step('inspect', 'Inspect the restored object',
    'Check that the practice image is back at the position saved before the change.', 'material.inspect',
    inputs=(_input(_sample),), after=(_restore.id,), target='scene.selection', action='Inspect the result')
_recovery_project = _step('project', 'Save the recovered practice',
    'Save the restored scene as a separate practice project.', 'export.project',
    inputs=(_input(_sample),), after=(_restored_check.id,),
    target='training.export.project', action='Save practice project')

RECOVERY = JourneyCourse('skill_recovery', 'S3', 'Task stopping and recovery',
    'Practice stopping new actions and restoring a local scene checkpoint.',
    'About 3–5 minutes', 'threshold', (
        _sample, _checkpoint, _mistake, _stop, _restore, _restored_check, _recovery_project,
    ), live_supported=True,
    goal='Practice stopping new actions and restoring a local scene checkpoint.')

SPECIALIZED_COURSES = (LOCAL_REVISION, RECOVERY)
