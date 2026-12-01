"""Strict portable course snapshots shared by built-in and generated routes.

Minimal step: {"id":"focus","title":"Inspect","instruction":"Focus the object",
"capability_id":"scene.focus","parameters":{},"depends_on":["body"],
"inputs":[{"name":"object","step_id":"body","output_id":"body","type":"object"}]}.
Model output is data. Neither Python code, tool names nor arbitrary events execute.
"""
from __future__ import annotations

from dataclasses import asdict
import json

from .capabilities import ARTIFACT_TYPES, JsonValue, catalog_payload, get_capability, valid_id, validate_parameters
from .curriculum import JourneyCourse, JourneyStep, MaterialInput

COURSE_SCHEMA_VERSION = 1
MAX_COURSE_BYTES = 64 * 1024
MAX_DYNAMIC_STEPS = 8
_GENERATED_CAPABILITIES = frozenset({
    'manual.perform',
    'ui.navigate', 'brief.review', 'generation.review', 'generation.image',
    'material.choose', 'material.reference', 'scene.reference', 'material.inspect', 'material.compare', 'scene.select',
    'scene.focus', 'genesis.plan', 'genesis.approve', 'scene.create_primitive',
    'scene.transform_object', 'export.preview', 'export.project', 'export.verify',
    'checkpoint.save', 'checkpoint.restore', 'scene.create_badge', 'scene.check_print',
    'export.stl', 'generation.model', 'scene.import_model',
})
_MODEL_GENERATION_CAPABILITIES = frozenset({'generation.model', 'scene.import_model'})
_COURSE_KEYS = frozenset({'schema_version', 'id', 'version', 'revision', 'source', 'number',
    'title', 'summary', 'duration', 'cover', 'goal', 'steps', 'live_supported'})
_STEP_KEYS = frozenset({'id', 'title', 'instruction', 'hint', 'event', 'target_id', 'action_label',
    'kind', 'live_event', 'requires_task', 'requires_artifact', 'capability_id', 'parameters',
    'depends_on', 'inputs', 'output_id', 'output_type', 'capability_version', 'source_refs'})


def _text(value: JsonValue, field: str, *, limit: int = 4000, required: bool = False) -> str:
    if not isinstance(value, str) or len(value) > limit or (required and not value.strip()):
        raise ValueError('Invalid course text: ' + field)
    return value


def _identity(value: JsonValue, field: str) -> str:
    if not valid_id(value):
        raise ValueError('Invalid course identity: ' + field)
    return value


def _version(value: JsonValue) -> int:
    if type(value) is not int or not 1 <= value <= 100000:
        raise ValueError('Invalid course version')
    return value


def course_to_payload(course: JourneyCourse) -> dict:
    payload = asdict(course)
    payload['steps'] = []
    for step in course.steps:
        row = asdict(step)
        row['parameters'] = json.loads(row.pop('parameters_json'))
        row['depends_on'] = list(step.depends_on)
        row['source_refs'] = list(step.source_refs)
        row['inputs'] = [asdict(item) for item in step.inputs]
        payload['steps'].append(row)
    return payload


def course_from_payload(payload: JsonValue, *, allow_builtin: bool = False) -> JourneyCourse:
    if not isinstance(payload, dict) or set(payload) - _COURSE_KEYS:
        raise ValueError('Unknown course field or invalid course object')
    if len(json.dumps(payload, allow_nan=False).encode()) > MAX_COURSE_BYTES:
        raise ValueError('Course snapshot is too large')
    if type(payload.get('schema_version')) is not int or payload['schema_version'] != COURSE_SCHEMA_VERSION:
        raise ValueError('Unsupported course schema')
    source = payload.get('source', 'generated')
    if source not in {'builtin', 'generated'} or (source == 'builtin' and not allow_builtin):
        raise ValueError('Generated courses cannot claim built-in privileges')
    steps_payload = payload.get('steps')
    if not isinstance(steps_payload, list) or not (1 if source == 'builtin' else 3) <= len(steps_payload) <= (16 if source == 'builtin' else MAX_DYNAMIC_STEPS):
        raise ValueError('Generated courses need three to eight steps')
    steps = []
    for row in steps_payload:
        if not isinstance(row, dict) or set(row) - _STEP_KEYS:
            raise ValueError('Unknown course step field')
        capability_id = _identity(row.get('capability_id'), 'capability_id')
        capability = get_capability(capability_id)
        if source == 'generated' and capability_id not in _GENERATED_CAPABILITIES:
            raise ValueError('This capability is only available in built-in courses')
        if type(row.get('capability_version', 1)) is not int or row.get('capability_version', 1) != capability.version:
            raise ValueError('Unsupported training capability version')
        parameters = validate_parameters(capability, row.get('parameters', {}))
        dependencies = row.get('depends_on', [])
        if not isinstance(dependencies, list) or len(dependencies) > 8 or not all(isinstance(item, str) for item in dependencies) or len(set(dependencies)) != len(dependencies):
            raise ValueError('Invalid course dependencies')
        dependencies = tuple(_identity(item, 'dependency') for item in dependencies)
        inputs = row.get('inputs', [])
        if not isinstance(inputs, list) or len(inputs) > 8:
            raise ValueError('Too many training materials')
        material_inputs = []
        for item in inputs:
            if not isinstance(item, dict) or set(item) != {'name', 'step_id', 'output_id', 'type'}:
                raise ValueError('Invalid training material input')
            if item['type'] not in capability.input_types:
                raise ValueError('Material type is incompatible with this capability')
            material_inputs.append(MaterialInput(*(_identity(item[key], key) for key in ('name', 'step_id', 'output_id', 'type'))))
        if len({item.name for item in material_inputs}) != len(material_inputs):
            raise ValueError('Duplicate material input name')
        if capability_id == 'scene.practice_transform' and len(material_inputs) != 1:
            raise ValueError('Local practice changes require one bound object input')
        output_id = _text(row.get('output_id', ''), 'output_id', limit=96)
        output_type = _text(row.get('output_type', ''), 'output_type', limit=32)
        if bool(output_id) != bool(output_type) or (output_id and (not valid_id(output_id) or output_type not in ARTIFACT_TYPES or output_type != capability.output_type)):
            raise ValueError('Invalid training output declaration')
        # A generated producer must declare an output so dependent actions can
        # bind to verified material rather than accepting a chat completion.
        if source == 'generated' and capability.output_type and not output_id:
            raise ValueError('A producing capability must declare its output')
        event = _text(row.get('event', capability.event), 'event', limit=96, required=True)
        live_event = _text(row.get('live_event', ''), 'live_event', limit=96)
        requires_task = row.get('requires_task', capability.requires_task)
        requires_artifact = row.get('requires_artifact', bool(output_type))
        if type(requires_task) is not bool or type(requires_artifact) is not bool:
            raise ValueError('Invalid course verification flags')
        if source == 'generated' and (event != capability.event or live_event or requires_task != capability.requires_task or requires_artifact != bool(output_type)):
            raise ValueError('A generated course cannot override verification requirements')
        kind = _text(row.get('kind', 'practice'), 'kind', limit=24)
        if kind not in {'practice', 'tour', 'demonstration'} or (source == 'generated' and kind != 'practice'):
            raise ValueError('Invalid generated step kind')
        refs = row.get('source_refs', [])
        if not isinstance(refs, list) or len(refs) > 12 or any(not valid_id(ref) for ref in refs) or len(set(refs)) != len(refs):
            raise ValueError('Invalid lesson source references')
        steps.append(JourneyStep(
            id=_identity(row.get('id'), 'step'), title=_text(row.get('title'), 'title', limit=160, required=True),
            instruction=_text(row.get('instruction'), 'instruction', required=True),
            hint=_text(row.get('hint', ''), 'hint'), event=event,
            target_id=_text(row.get('target_id', ''), 'target_id', limit=96),
            action_label=_text(row.get('action_label', 'Continue'), 'action_label', limit=100),
            kind=kind, live_event=live_event, requires_task=requires_task, requires_artifact=requires_artifact,
            capability_id=capability_id, parameters_json=json.dumps(parameters, allow_nan=False, sort_keys=True),
            depends_on=dependencies, inputs=tuple(material_inputs), output_id=output_id, output_type=output_type,
            source_refs=tuple(refs)))
    ids = {step.id for step in steps}
    if len(ids) != len(steps):
        raise ValueError('Duplicate course step identity')
    by_id = {step.id: step for step in steps}
    for step in steps:
        if set(step.depends_on) - ids or step.id in step.depends_on:
            raise ValueError('Unknown or self-referencing course dependency')
        for item in step.inputs:
            if item.step_id not in step.depends_on:
                raise ValueError('Material input must declare its dependency')
            producer = by_id[item.step_id]
            if item.output_id != producer.output_id or item.type != producer.output_type:
                raise ValueError('Material input does not match its producer output')
        if source == 'generated' and step.capability_id in {'scene.transform_object', 'scene.select', 'scene.focus', 'scene.reference'}:
            if not step.parameters.get('object_id') and not any(item.type == 'object' for item in step.inputs):
                raise ValueError('Object actions require an explicit object input')
    visiting, visited = set(), set()
    ordered: list[JourneyStep] = []
    def visit(step_id: str) -> None:
        if step_id in visiting:
            raise ValueError('Course dependency cycle')
        if step_id in visited:
            return
        visiting.add(step_id)
        for dependency in by_id[step_id].depends_on:
            visit(dependency)
        visiting.remove(step_id)
        visited.add(step_id)
        ordered.append(by_id[step_id])
    for step in steps:
        visit(step.id)
    if source == "generated":
        def ancestors(step_id: str) -> set[str]:
            found: set[str] = set()
            for dependency in by_id[step_id].depends_on:
                found.add(dependency)
                found.update(ancestors(dependency))
            return found
        for step in steps:
            prior_capabilities = {by_id[item].capability_id for item in ancestors(step.id)}
            if step.capability_id == "genesis.approve" and "genesis.plan" not in prior_capabilities:
                raise ValueError("Approval must depend on an explicit planning step")
            if step.capability_id in {"scene.create_primitive", "scene.transform_object"} and "genesis.approve" not in prior_capabilities:
                raise ValueError("Scene changes must depend on a plan approval step")
            if step.capability_id in {"material.reference", "material.inspect"} and not step.parameters.get("material_id") and not step.inputs:
                raise ValueError("Material actions require an explicit material input")
            required_inputs = {
                'generation.model': ('image',), 'scene.import_model': ('model',),
                'scene.check_print': ('object',), 'export.stl': ('object', 'report'),
            }.get(step.capability_id, ())
            if any(sum(item.type == kind for item in step.inputs) != 1 for kind in required_inputs):
                raise ValueError('This capability requires one explicit input of each declared type')
            if step.capability_id == "material.compare" and len(step.inputs) < 2:
                raise ValueError("Comparison requires two material inputs")
    if type(payload.get("live_supported", True)) is not bool:
        raise ValueError("Invalid live capability flag")
    return JourneyCourse(
        id=_identity(payload.get('id'), 'course'), number=_text(payload.get('number', 'AI'), 'number', limit=8),
        title=_text(payload.get('title'), 'title', limit=160, required=True),
        summary=_text(payload.get('summary', ''), 'summary'), duration=_text(payload.get('duration', ''), 'duration', limit=100),
        cover=_text(payload.get('cover', 'blockout'), 'cover', limit=100), steps=tuple(ordered),
        live_supported=bool(payload.get('live_supported', True)), version=_version(payload.get('version', 1)),
        schema_version=COURSE_SCHEMA_VERSION, goal=_text(payload.get('goal', ''), 'goal'), source=source,
        revision=_version(payload.get('revision', 1)))


def validate_course(course: JourneyCourse) -> JourneyCourse:
    return course_from_payload(course_to_payload(course), allow_builtin=course.source == 'builtin')


def generated_catalog_payload(*, include_model_generation: bool = False) -> dict:
    payload = catalog_payload()
    allowed = _GENERATED_CAPABILITIES if include_model_generation else _GENERATED_CAPABILITIES - _MODEL_GENERATION_CAPABILITIES
    payload["capabilities"] = [item for item in payload["capabilities"] if item["id"] in allowed]
    return payload
