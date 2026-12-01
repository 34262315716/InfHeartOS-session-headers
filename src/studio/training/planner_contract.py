"""Compact model-facing course contract and deterministic, data-only defaults.

This layer fills redundant serialization fields. It never invents an operation,
an approval, a material input, a source citation, or a successful observation.
The resulting payload still requires the ordinary strict course validation.
"""
from __future__ import annotations

from copy import deepcopy

from .capabilities import JsonValue, get_capability, valid_id
from .course_schema import COURSE_SCHEMA_VERSION


_RULES = {
    'manual.perform': ['Completion is the learner\'s confirmation, never automatic verification. No output.'],
    'material.reference': ['Provide material_id or an explicit image input.'],
    'material.inspect': ['Provide material_id or an explicit compatible material input.'],
    'material.compare': ['Provide at least two explicit material inputs.'],
    'scene.reference': ['Provide object_id or an explicit object input.'],
    'scene.select': ['Provide object_id or an explicit object input.'],
    'scene.focus': ['Provide object_id or an explicit object input.'],
    'genesis.approve': ['An ancestor dependency must be genesis.plan. Approval remains a learner action.'],
    'scene.create_primitive': ['An ancestor dependency must be genesis.approve.'],
    'scene.transform_object': [
        'An ancestor dependency must be genesis.approve.',
        'Provide object_id or an explicit object input, and at least one of location, rotation, scale.',
    ],
    'scene.create_badge': ['dimensions are millimetres: [diameter, diameter, thickness]; diameter 10–100, thickness 1–10.'],
    'export.stl': ['Use the object and its scene.check_print report. Physical printing is a separate task.'],
}
_REQUIRED_INPUTS = {
    'generation.model': {'image': 1},
    'scene.import_model': {'model': 1},
    'scene.check_print': {'object': 1},
    'export.stl': {'object': 1, 'report': 1},
}


def compact_capability_catalog(catalog: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Keep every offered capability and every applicable parameter constraint."""
    rows = []
    for item in catalog['capabilities']:
        parameters = {}
        for name, definition in item['parameters'].items():
            compact = {'type': definition['type']}
            if definition['required']:
                compact['required'] = True
            if definition['choices']:
                compact['choices'] = list(definition['choices'])
            if definition['type'] in {'string', 'id'}:
                compact['max_length'] = definition['max_length']
            else:
                for bound in ('minimum', 'maximum'):
                    if definition[bound] is not None:
                        compact[bound] = definition[bound]
            parameters[name] = compact
        row = {'id': item['id']}
        if parameters:
            row['parameters'] = parameters
        if item['input_types']:
            row['input_types'] = list(item['input_types'])
        if item['output_type']:
            row['output_type'] = item['output_type']
        if item['id'] in _REQUIRED_INPUTS:
            row['required_inputs'] = dict(_REQUIRED_INPUTS[item['id']])
        if item['id'] in _RULES:
            row['rules'] = list(_RULES[item['id']])
        rows.append(row)
    return {'version': catalog['version'], 'capabilities': rows}


def _step(identifier: str, title: str, instruction: str, capability_id: str,
          parameters: dict[str, JsonValue], *, depends_on: list[str] | None = None,
          inputs: list[dict[str, JsonValue]] | None = None) -> dict[str, JsonValue]:
    result = {'id': identifier, 'title': title, 'instruction': instruction,
              'capability_id': capability_id, 'parameters': parameters}
    if depends_on:
        result['depends_on'] = depends_on
    if inputs:
        result['inputs'] = inputs
    return result


def _example(goal_kind: str) -> dict[str, JsonValue]:
    if goal_kind == 'image':
        title, steps = 'Create a product image', [
            _step('open', 'Open image creation', 'Open image creation.', 'ui.navigate', {'panel': 'image'}),
            _step('brief', 'Review the brief', 'Review the intended subject and background.', 'brief.review', {'text': 'A ceramic cup on a plain background.'}),
            _step('image', 'Create one image', 'Review the prompt and submit when ready.', 'generation.image', {'prompt': 'A ceramic cup on a plain background.'}),
        ]
    elif goal_kind == 'print':
        title, steps = 'Prepare a simple badge', [
            _step('badge', 'Create the badge', 'Create a 30 mm badge, 3 mm thick.', 'scene.create_badge', {'dimensions': [30, 30, 3]}),
            _step('check', 'Check the badge', 'Check the controlled badge geometry.', 'scene.check_print', {}, inputs=[{'name': 'object', 'step_id': 'badge'}]),
            _step('export', 'Export the badge', 'Export the checked badge. Slicing and a physical test remain separate.', 'export.stl', {}, inputs=[{'name': 'object', 'step_id': 'badge'}, {'name': 'report', 'step_id': 'check'}]),
        ]
    elif goal_kind in {'scene', 'model'}:
        title, steps = 'Build a small blockout', [
            _step('plan', 'Review a plan', 'Ask Agent Mode for a small cube blockout plan.', 'genesis.plan', {'goal': 'Create one small cube blockout.'}),
            _step('approve', 'Approve the plan', 'Review the proposed work before approving it.', 'genesis.approve', {}, inputs=[{'name': 'plan', 'step_id': 'plan'}]),
            _step('cube', 'Create the blockout', 'Create the approved cube.', 'scene.create_primitive', {'shape': 'cube', 'dimensions': [1, 1, 1]}, depends_on=['approve'], inputs=[{'name': 'plan', 'step_id': 'plan'}]),
        ]
    else:
        title, steps = 'Practise Blender navigation', [
            _step('orbit', 'Orbit the view', 'Orbit the viewport and confirm after trying it.', 'manual.perform', {'expected': 'You have viewed the scene from another angle.'}),
            _step('pan', 'Pan the view', 'Pan the viewport and confirm after trying it.', 'manual.perform', {'expected': 'You have moved the view sideways.'}),
            _step('zoom', 'Zoom the view', 'Zoom in and out, then confirm.', 'manual.perform', {'expected': 'You can adjust the view distance.'}),
        ]
    return {'title': title, 'summary': 'A short practice using explicit learner actions.', 'steps': steps}


def planner_output_contract(goal_kind: str, kind: str = 'route') -> dict[str, JsonValue]:
    """Give a small valid example without asking the model to copy host metadata."""
    if kind in {'explain', 'stuck'}:
        return {'return': {'explanation': 'string', 'suggestion': 'string'},
                'rules': ['Return one JSON object. Explain the current step; do not claim completion.']}
    return {
        'return': {'title': 'string', 'summary': 'one sentence', 'steps': '3–8 step objects'},
        'step': {'id': 'unique ASCII identifier', 'title': 'short string',
                 'instruction': 'one concise learner action', 'capability_id': 'an offered ID',
                 'parameters': 'only the capability parameters', 'depends_on': 'optional prior step IDs',
                 'inputs': 'optional [{name,step_id}]; referenced step must produce the accepted type',
                 'source_refs': 'required supplied cue/frame IDs only when a source was provided'},
        'rules': [
            'Return one JSON object. No code, execution tools, Markdown, or unlisted fields.',
            'The host fills schema_version, source, course identity, producer outputs and input metadata. Omit them.',
            'List dependencies before dependants. Explicit inputs create dependencies; never invent an input or approval.',
            'Use only each capability\'s parameter names and declared types/bounds. vector3 means three JSON numbers.',
            'Do not emit event, live_event, requires_task, requires_artifact, target_id, or verification overrides.',
            'Without a tutorial source, manual.perform may teach a Blender action with learner confirmation.',
            'With a source, every step must cite supplied evidence; the example contains no source evidence.',
            'For replan preserve locked_steps exactly, including their outputs and verification fields.',
            'Unsupported goals return only {"unsupported":"reason","suggestion":"supported alternative"}.',
        ],
        'example': _example(goal_kind),
    }


def normalize_generated_course(payload: JsonValue,
                               course_identity: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Fill only mechanically derivable metadata, then leave semantic checks strict."""
    if not isinstance(payload, dict):
        raise ValueError('The training response must be a JSON object')
    normalized = deepcopy(payload)
    identity = {'schema_version': COURSE_SCHEMA_VERSION, 'source': 'generated', **course_identity}
    for key, expected in identity.items():
        if key in normalized and (type(normalized[key]) is not type(expected) or normalized[key] != expected):
            raise ValueError('The model returned conflicting course metadata: ' + key)
        normalized[key] = expected
    steps = normalized.get('steps')
    if not isinstance(steps, list):
        raise ValueError('The training course needs a steps array')
    by_id = {}
    for step in steps:
        if not isinstance(step, dict) or not valid_id(step.get('id')):
            raise ValueError('Invalid course step identity')
        if step['id'] in by_id:
            raise ValueError('Duplicate course step identity')
        by_id[step['id']] = step
        capability = get_capability(step.get('capability_id'))
        if capability.output_type:
            if 'output_type' in step and step['output_type'] != capability.output_type:
                raise ValueError('The model returned a conflicting output type')
            if 'output_id' in step and not valid_id(step['output_id']):
                raise ValueError('The model returned an invalid output identity')
            step.setdefault('output_id', step['id'][:89] + '_result')
            step['output_type'] = capability.output_type
    for step in steps:
        inputs = step.get('inputs', [])
        dependencies = step.get('depends_on', [])
        if not isinstance(inputs, list) or not isinstance(dependencies, list):
            raise ValueError('Invalid course inputs or dependencies')
        for item in inputs:
            if not isinstance(item, dict) or not valid_id(item.get('step_id')):
                raise ValueError('Invalid training material input')
            producer = by_id.get(item['step_id'])
            if producer is None or not producer.get('output_id'):
                raise ValueError('A training input must reference a declared producer')
            for input_key, output_key in (('output_id', 'output_id'), ('type', 'output_type')):
                expected = producer[output_key]
                if input_key in item and item[input_key] != expected:
                    raise ValueError('The model returned a conflicting material input')
                item[input_key] = expected
            if item['step_id'] not in dependencies:
                dependencies.append(item['step_id'])
        if inputs or 'depends_on' in step:
            step['depends_on'] = dependencies
    return normalized
