"""Finite, versioned training capabilities; this catalog never executes model code."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import re
from typing import TypeAlias

JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]

CATALOG_VERSION = 1
ARTIFACT_TYPES = frozenset({'image', 'object', 'scene', 'plan', 'project', 'checkpoint', 'model', 'report'})
_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$')


@dataclass(frozen=True)
class Parameter:
    type: str
    required: bool = False
    choices: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    max_length: int = 256


@dataclass(frozen=True)
class Capability:
    id: str
    event: str
    output_type: str = ''
    requires_task: bool = False
    parameters: tuple[tuple[str, Parameter], ...] = ()
    input_types: tuple[str, ...] = ()
    version: int = 1


_TEXT = Parameter('string', max_length=4000)
_VECTOR = Parameter('vector3', minimum=-20, maximum=20)
_NATIVE_PARAMETERS = (
    ('skill', Parameter('string', True, ('select', 'move', 'extrude', 'bevel', 'material', 'camera', 'light', 'render'))),
    ('mode', Parameter('string', True, ('guided', 'challenge'))),
)
CAPABILITY_CATALOG = (
    Capability('native.prepare', 'native_prepared', parameters=_NATIVE_PARAMETERS),
    Capability('native.observe', 'native_observed', parameters=_NATIVE_PARAMETERS),
    Capability('native.save', 'native_project_saved', 'project', parameters=_NATIVE_PARAMETERS),
    Capability('native.finish', 'native_finished', parameters=_NATIVE_PARAMETERS, input_types=('project',)),
    Capability('image_edit.prepare', 'prepare'),
    Capability('image_edit.select', 'select'),
    Capability('image_edit.open', 'open'),
    Capability('image_edit.change', 'change'),
    Capability('image_edit.undo', 'undo'),
    Capability('image_edit.redo', 'redo'),
    Capability('image_edit.export', 'export', 'image'),
    Capability('image_edit.save', 'save', 'project'),
    Capability('image_edit.apply', 'apply', 'object'),
    Capability('image_edit.finish', 'finish'),
    Capability('manual.perform', 'learner_confirmed', parameters=(('expected', Parameter('string', True, max_length=1000)),)),
    Capability('ui.navigate', 'workspace_opened', parameters=(('panel', Parameter('string', True, ('image', 'genesis', 'results', 'scene'))),)),
    Capability('ui.observe', 'interface_observed', parameters=(('target', Parameter('string', True)),)),
    Capability('brief.review', 'brief_reviewed', parameters=(('text', _TEXT),)),
    Capability('generation.review', 'generation_capability_reviewed'),
    Capability('generation.image', 'generation_result_ready', 'image', True, (('prompt', Parameter('string', True, max_length=4000)), ('reference_id', Parameter('id'))), ('image',)),
    Capability('material.choose', 'material_chosen', 'image', parameters=(('source_course_id', Parameter('id')), ('fallback', Parameter('string', choices=('threshold', 'sword', 'potion', 'grove', 'camp', 'lantern', 'emblem', 'mascot', 'guild'))))),
    Capability('generation.model', 'model_result_ready', 'model', True, (('reference_id', Parameter('id')),), ('image',)),
    Capability('scene.import_model', 'model_imported', 'object', input_types=('model',)),
    Capability('scene.create_badge', 'badge_created', 'object', parameters=(('dimensions', Parameter('vector3', True, minimum=1, maximum=100)), ('name', Parameter('string', max_length=64)))),
    Capability('scene.check_print', 'print_checked', 'report', input_types=('object',)),
    Capability('export.stl', 'stl_saved', 'model', input_types=('object', 'report')),
    Capability('material.reference', 'reference_attached', parameters=(('material_id', Parameter('id')),), input_types=('image',)),
    Capability('scene.reference', 'object_reference_attached', parameters=(('object_id', Parameter('id')),), input_types=('object',)),
    Capability('material.inspect', 'material_inspected', parameters=(('material_id', Parameter('id')),), input_types=('image', 'object', 'scene', 'project')),
    Capability('material.compare', 'versions_compared', input_types=('image', 'object')),
    Capability('scene.sample', 'sample_placed', 'object'),
    Capability('scene.select', 'practice_selected', parameters=(('object_id', Parameter('id')),), input_types=('object',)),
    Capability('scene.focus', 'practice_focused', parameters=(('object_id', Parameter('id')),), input_types=('object',)),
    Capability('genesis.plan', 'genesis_plan_reviewed', 'plan', False, (('goal', Parameter('string', True, max_length=4000)),), ('image', 'object')),
    Capability('genesis.approve', 'genesis_plan_approved', input_types=('plan',)),
    Capability('scene.create_primitive', 'primitive_created', 'object', True, (
        ('shape', Parameter('string', True, ('cube', 'cylinder', 'sphere'))),
        ('dimensions', Parameter('vector3', True, minimum=.05, maximum=20)),
        ('location', _VECTOR), ('name', Parameter('string', max_length=64))), ('plan',)),
    Capability('scene.transform_object', 'object_transformed', 'object', True, (
        ('object_id', Parameter('id')), ('location', _VECTOR),
        ('rotation', Parameter('vector3', minimum=-math.tau, maximum=math.tau)),
        ('scale', Parameter('vector3', minimum=.1, maximum=10))), ('object', 'plan')),
    Capability('scene.practice_transform', 'practice_object_transformed', 'object', parameters=(
        ('location', _VECTOR), ('scale', Parameter('vector3', minimum=.1, maximum=10))), input_types=('object',)),
    Capability('scene.build_exhibit', 'genesis_scene_ready', 'scene', True, input_types=('plan', 'image')),
    Capability('scene.revise_sign', 'genesis_revision_ready', 'object', True, input_types=('object', 'plan')),
    Capability('export.preview', 'preview_saved', 'image', input_types=('scene', 'object')),
    Capability('export.project', 'project_saved', 'project', input_types=('scene', 'object')),
    Capability('export.verify', 'delivery_verified', input_types=('image', 'project', 'model')),
    Capability('checkpoint.save', 'checkpoint_saved', 'checkpoint'),
    Capability('checkpoint.restore', 'checkpoint_restored', input_types=('checkpoint',)),
    Capability('practice.pause', 'journey_paused'),
    Capability('practice.stop', 'practice_dispatch_stopped'),
    Capability('practice.recovery', 'recovery_error_applied'),
)


def get_capability(capability_id: str) -> Capability:
    for capability in CAPABILITY_CATALOG:
        if capability.id == capability_id:
            return capability
    raise ValueError('Unknown training capability')


def valid_id(value: JsonValue) -> bool:
    return isinstance(value, str) and bool(_ID.fullmatch(value))


def validate_parameters(capability: Capability, parameters: JsonValue) -> dict:
    if not isinstance(parameters, dict):
        raise ValueError('Training parameters must be an object')
    fields = dict(capability.parameters)
    if set(parameters) - fields.keys():
        raise ValueError('Unknown training capability parameter')
    for key, definition in fields.items():
        if key not in parameters:
            if definition.required:
                raise ValueError('Missing training capability parameter: ' + key)
            continue
        value = parameters[key]
        if definition.type in {'string', 'id'}:
            if not isinstance(value, str) or not value.strip() or len(value) > definition.max_length:
                raise ValueError('Invalid training text parameter: ' + key)
            if definition.type == 'id' and not valid_id(value):
                raise ValueError('Invalid training parameter identity: ' + key)
            if definition.choices and value not in definition.choices:
                raise ValueError('Unsupported training parameter choice: ' + key)
        elif definition.type == 'vector3':
            if not isinstance(value, (list, tuple)) or len(value) != 3:
                raise ValueError('Training vector must have three components')
            if any(type(number) not in {int, float} or not math.isfinite(number)
                   or number < definition.minimum or number > definition.maximum for number in value):
                raise ValueError('Training vector is outside the allowed bounds')
    if capability.id == 'scene.create_badge':
        x, y, thickness = parameters['dimensions']
        if not 10 <= x <= 100 or x != y or not 1 <= thickness <= 10:
            raise ValueError('Use a badge diameter of 10–100 mm and thickness of 1–10 mm')
    if capability.id in {'scene.transform_object', 'scene.practice_transform'} and not any(
            key in parameters for key in ('location', 'rotation', 'scale')):
        raise ValueError('A transform must specify a bounded change')
    return dict(parameters)


def catalog_payload() -> dict:
    return {'version': CATALOG_VERSION, 'artifact_types': sorted(ARTIFACT_TYPES), 'capabilities': [
        {**asdict(capability), 'parameters': {key: asdict(value) for key, value in capability.parameters}}
        for capability in CAPABILITY_CATALOG]}
