"""The prologue and guild chapters are executable, material-bound courses.

Cover art is illustrative. A course only advances on host evidence; service
results, imported alternatives and skipped practice retain different provenance.
"""
from __future__ import annotations

import json

from .course_types import JourneyCourse, JourneyStep, MaterialInput

_EVENTS = {
    'ui.navigate': 'workspace_opened', 'ui.observe': 'interface_observed',
    'brief.review': 'brief_reviewed', 'generation.review': 'generation_capability_reviewed',
    'generation.image': 'generation_result_ready', 'material.choose': 'material_chosen',
    'material.inspect': 'material_inspected', 'material.compare': 'versions_compared',
    'scene.sample': 'sample_placed', 'genesis.plan': 'genesis_plan_reviewed',
    'genesis.approve': 'genesis_plan_approved', 'scene.create_primitive': 'primitive_created',
    'scene.create_badge': 'badge_created', 'scene.check_print': 'print_checked',
    'export.stl': 'stl_saved', 'export.preview': 'preview_saved',
    'export.project': 'project_saved', 'export.verify': 'delivery_verified',
    'practice.pause': 'journey_paused', 'generation.model': 'model_result_ready',
    'scene.import_model': 'model_imported',
}
_OUTPUTS = {
    'generation.image': 'image', 'material.choose': 'image', 'scene.sample': 'object',
    'genesis.plan': 'plan', 'scene.create_primitive': 'object', 'scene.create_badge': 'object',
    'scene.check_print': 'report', 'export.stl': 'model', 'export.preview': 'image', 'export.project': 'project',
    'generation.model': 'model', 'scene.import_model': 'object',
}
_TASKS = frozenset({'generation.image', 'generation.model', 'scene.create_primitive'})
_TARGETS = {
    'brief.review': 'generation.prompt', 'generation.review': 'generation.model',
    'generation.image': 'generation.prompt', 'material.choose': 'generation.references',
    'material.inspect': 'generation.results', 'material.compare': 'training.comparison',
    'scene.sample': 'scene.selection', 'genesis.plan': 'genesis.plan',
    'genesis.approve': 'genesis.approve', 'scene.create_primitive': 'genesis.results',
    'scene.create_badge': 'studio.scene', 'scene.check_print': 'scene.selection',
    'export.stl': 'training.export.project', 'export.preview': 'training.export.preview',
    'export.project': 'training.export.project',
    'export.verify': 'training.export.location', 'practice.pause': 'training.pause',
    'generation.model': 'generation.model', 'scene.import_model': 'studio.scene',
}


def _input(step: JourneyStep, name: str = '') -> MaterialInput:
    return MaterialInput(name or step.output_id, step.id, step.output_id, step.output_type)


def _step(step_id: str, title: str, instruction: str, capability: str, *,
          parameters: dict | None = None, inputs: tuple[MaterialInput, ...] = (),
          after: tuple[str, ...] = (), hint: str = '', event: str = '', target: str = '',
          action: str = 'Continue practice') -> JourneyStep:
    output_type = _OUTPUTS.get(capability, '')
    return JourneyStep(step_id, title, instruction, hint, event or _EVENTS[capability],
        target or _TARGETS.get(capability, ''), action,
        requires_task=capability in _TASKS, requires_artifact=bool(output_type),
        capability_id=capability, parameters_json=json.dumps(parameters or {}, sort_keys=True),
        depends_on=tuple(dict.fromkeys((*after, *(item.step_id for item in inputs)))),
        inputs=inputs, output_id=step_id if output_type else '', output_type=output_type)


def _choose(source: str, fallback: str, *, instruction: str = 'Choose a previous result, your own image, or the course sample.') -> JourneyStep:
    return _step('reference', 'Choose the starting image', instruction, 'material.choose',
        parameters={**({'source_course_id': source} if source else {}), 'fallback': fallback}, action='Choose an image',
        hint='Course art is a supplied example. Its use does not count as AI generation.')


def _image(step_id: str, title: str, prompt: str, *, references: tuple[JourneyStep, ...] = ()) -> JourneyStep:
    return _step(step_id, title, 'Review the image request and submit when ready.', 'generation.image',
        parameters={'prompt': prompt}, inputs=tuple(_input(step) for step in references),
        action='Review the request', hint='The selected service may charge for a request. You may skip and choose an existing image.')


def _inspect(step: JourneyStep, instruction: str = 'Inspect the actual result before accepting it.') -> JourneyStep:
    return _step('inspect', 'Check the result', instruction, 'material.inspect',
                 inputs=(_input(step),), action='Inspect the result')


def _compare(first: JourneyStep, second: JourneyStep) -> JourneyStep:
    return _step('compare', 'Keep some, change some', 'Compare the real images; check the intended change and what should stay.',
        'material.compare', inputs=(_input(first), _input(second)), action='Compare both versions')


def _project(objects: tuple[JourneyStep, ...]) -> JourneyStep:
    return _step('project', 'Keep the editable work', 'Save a separate practice project.', 'export.project',
        inputs=tuple(_input(step) for step in objects), action='Save practice project',
        hint='The original project and its drafts stay separate from the practice copy.')


def _verify(steps: tuple[JourneyStep, ...]) -> JourneyStep:
    return _step('delivery', 'Find your saved work', 'Open and check the files from this practice.',
                 'export.verify', inputs=tuple(_input(step) for step in steps), action='Verify saved files')


def _plan(goal: str, references: tuple[JourneyStep, ...] = ()) -> tuple[JourneyStep, JourneyStep]:
    plan = _step('plan', 'Read the plan first', 'Send the bounded task in Agent Mode and inspect its actual plan.',
        'genesis.plan', parameters={'goal': goal}, inputs=tuple(_input(step) for step in references),
        action='Prepare the Agent Mode task')
    approval = _step('approve', 'Approve the intended scope', 'Approve only the plan for this separate practice scene.',
        'genesis.approve', inputs=(_input(plan),), action='Review the plan card')
    return plan, approval


def _primitive(step_id: str, title: str, shape: str, dimensions: list[float], location: list[float],
               plan: JourneyStep, approval: JourneyStep) -> JourneyStep:
    return _step(step_id, title, 'Use the approved Agent Mode plan, then check the created object.',
        'scene.create_primitive', parameters={'shape': shape, 'dimensions': dimensions, 'location': location, 'name': title},
        inputs=(_input(plan),), after=(approval.id,), action='Inspect the Agent Mode result')


def _course(course_id: str, number: str, title: str, summary: str, cover: str,
            steps: tuple[JourneyStep, ...], duration: str = 'About 5–10 minutes') -> JourneyCourse:
    return JourneyCourse(course_id, number, title, summary, duration, cover, steps,
                         live_supported=True, goal=summary)


PROLOGUE_WORKBENCH = _course('prologue_workbench', '00.1', 'Find your station',
    'Find navigation, input, scene and results.', 'threshold', (
    _step('map', 'Four places, one workflow', 'Visit all four highlighted regions.', 'ui.observe',
          parameters={'target': 'studio.regions'}, target='studio.regions', action='Explore the workbench'),
    _step('image', 'Find image generation', 'Open image generation from the navigation.', 'ui.navigate',
          parameters={'panel': 'image'}, target='studio.mode.image', action='Show image generation'),
    _step('genesis', 'Find Agent Mode', 'Open Agent Mode and locate its conversation input.', 'ui.navigate',
          parameters={'panel': 'genesis'}, target='studio.mode.genesis', action='Show Agent Mode'),
    _step('return', 'Find your way back', 'Return to image generation with the arrow hidden.', 'ui.navigate',
          parameters={'panel': 'image'}, action='Find image generation'),
), 'About 2–3 minutes')

_sign = _image('sign', 'Give the guild a first sign',
    'A simple temporary guild sign for a small group of travelers, one readable original emblem, dark metal and warm wood, front view, no lettering or logos, clear silhouette.')
PROLOGUE_GENERATION = _course('prologue_generation', '00.2', 'Give the idea a shape',
    'Create a first image for the temporary guild sign.', 'emblem', (
    _step('brief', 'One small, clear request', 'Name the subject and one thing the image must preserve.',
          'brief.review', parameters={'text': _sign.parameters['prompt']}, action='Review the brief'),
    _step('service', 'Know what you are submitting', 'Check the image service, request and estimated cost.',
          'generation.review', action='Review the selected service'),
    _sign, _inspect(_sign, 'Check that the emblem is readable at a small size.'),
))

_sign_ref = _choose('prologue_generation', 'emblem')
_sign_revision = _image('revision', 'Change only the light',
    'Keep the reference sign, emblem, material, shape and camera unchanged; change only the lighting to warm evening light. No new objects or lettering.', references=(_sign_ref,))
PROLOGUE_ITERATION = _course('prologue_iteration', '00.3', 'Change just this part',
    'Keep the emblem; change one detail and compare.', 'emblem', (
    _sign_ref,
    _step('constraint', 'Say what stays', 'Keep the sign and camera; change only the lighting.', 'brief.review',
          parameters={'text': _sign_revision.parameters['prompt']}, action='Review keep and change'),
    _sign_revision, _compare(_sign_ref, _sign_revision),
))

_genesis_ref = _choose('prologue_iteration', 'emblem')
_genesis_plan, _genesis_approval = _plan('Create one editable rectangular sign base, 1.2 × 0.1 × 0.8 Blender units, at (0,0,0.4). Use the image as visual context only; do not claim the image is engraved or textured.', (_genesis_ref,))
_sign_object = _primitive('sign_base', 'Guild sign base', 'cube', [1.2, .1, .8], [0, 0, .4], _genesis_plan, _genesis_approval)
PROLOGUE_GENESIS = _course('prologue_genesis', '00.4', 'Give Agent Mode a bounded task',
    'Read, approve and verify a real scene change.', 'emblem', (
    _genesis_ref, _genesis_plan, _genesis_approval, _sign_object,
    _inspect(_sign_object, 'Check the sign base dimensions and that only practice objects changed.'),
))

_resume_sample = _step('sample', 'Place a practice result', 'Place the course image in this separate practice scene.',
    'scene.sample', action='Place training sample')
_resume_preview = _step('preview', 'Keep a preview image', 'Save a PNG of this practice scene.',
    'export.preview', inputs=(_input(_resume_sample),), action='Save preview PNG',
    hint='The preview shows the result but does not contain editable geometry.')
_resume_project = _project((_resume_sample,))
PROLOGUE_RESUME = _course('prologue_resume', '00.5', 'Continue here next time',
    'Save, pause, reopen and recover the same practice.', 'threshold', (
    _resume_sample, _resume_preview, _resume_project,
    _step('pause', 'Leave a trail back', 'Pause this practice before closing Studio.', 'practice.pause', action='Pause lesson'),
    _step('reopen', 'Return to the same practice', 'Close and reopen Studio, then resume this practice.', 'ui.observe',
          parameters={'target': 'studio.entry'}, event='studio_reopened', target='studio.entry', action='Continue after reopening'),
    _verify((_resume_preview, _resume_project)),
), 'About 3 minutes')

_sword_ref = _choose('prologue_generation', 'emblem')
_sword = _image('concept', 'Design the nameless sword',
    'Original game prop concept: a practical slender steel sword for an old guild gatekeeper, incorporate the reference emblem in the hilt design, clear full silhouette, worn steel and dark leather, neutral background. No text.', references=(_sword_ref,))
_sword_detail = _image('detail', 'Make the hilt readable',
    'Preserve the reference sword design, materials and proportions. Produce a close-up presentation of its hilt, guard and original emblem, no extra blades or new ornament.', references=(_sword,))
CHAPTER_SWORD = _course('chapter_sword', '01', 'The sword without a name',
    'The gatekeeper needs a blade worth remembering.', 'sword', (
    _sword_ref, _sword, _sword_detail, _compare(_sword, _sword_detail), _verify((_sword, _sword_detail)),
))

_potion_ref = _choose('', 'potion', instruction='Choose your product photo, or use the supplied potion bottle for practice.')
_potion = _image('hero', 'Let the product lead',
    'E-commerce hero image of the exact reference product, preserve bottle geometry, label design and proportions, clean warm workshop setting, product dominates, natural soft shadow, no invented claims or unreadable text.', references=(_potion_ref,))
_potion_detail = _image('detail', 'Show a useful detail',
    'Product detail image of the exact reference bottle, focus on closure and glass surface. Preserve its real shape, color and label. Do not invent new parts or alter the product.', references=(_potion_ref,))
CHAPTER_POTION = _course('chapter_potion', '02', 'A promise in a bottle',
    'The supply shop is preparing its first delivery.', 'potion', (
    _potion_ref, _potion, _compare(_potion_ref, _potion), _potion_detail,
    _inspect(_potion_detail, 'Check product fidelity against the original photo; generated details require human review.'),
    _verify((_potion, _potion_detail)),
))

_grove_ref = _choose('chapter_potion', 'grove')
_grove = _image('proposal', 'Find the road through the trees',
    'Original environment proposal for an abandoned forest waystation leading to an old guild, clear foreground path, middle-ground stone arch and distant destination. Carry the reference color language into subtle props. Strong depth, believable scale, no franchise elements.', references=(_grove_ref,))
_grove_revision = _image('route', 'Make the entrance clear',
    'Preserve the reference forest waystation and camera. Change only the path lighting and low foliage so the entrance is easy to find. Retain the original architecture.', references=(_grove,))
CHAPTER_GROVE = _course('chapter_grove', '03', 'The forest turns visitors away',
    'A clear path could bring travelers back.', 'grove', (
    _grove_ref, _grove, _grove_revision, _compare(_grove, _grove_revision), _verify((_grove, _grove_revision)),
))

_camp_plan, _camp_approval = _plan('Create a simple editable spatial blockout: a 4×3×2 shelter block at (1,0,1), and a 1×5×0.05 walkway at (-2,0,0.025). Keep them separate with clear access. Dimensions are Blender units; verify scene unit settings before interpreting them as meters.')
_camp_shelter = _primitive('shelter', 'Shelter volume', 'cube', [4, 3, 2], [1, 0, 1], _camp_plan, _camp_approval)
_camp_path = _primitive('walkway', 'Clear walkway', 'cube', [1, 5, .05], [-2, 0, .025], _camp_plan, _camp_approval)
_camp_project = _project((_camp_shelter, _camp_path))
CHAPTER_CAMP = _course('chapter_camp', '04', 'Stay until morning',
    'Give arriving travelers room to rest and move.', 'camp', (
    _camp_plan, _camp_approval, _camp_shelter, _camp_path,
    _inspect(_camp_path, 'Check the walkway width, shelter clearance and scene units in the real scene.'),
    _camp_project, _verify((_camp_project,)),
))

_lantern_ref = _choose('chapter_grove', 'lantern')
_lantern_image = _image('concept', 'Design a light for the camp',
    'Original portable camp lantern product concept, sturdy cylindrical housing and simple carrying handle, dark metal with warm light, suitable for the reference environment, front three-quarter view, believable assembly, no logos.', references=(_lantern_ref,))
_lantern_plan, _lantern_approval = _plan('Create a controllable lantern blockout: a cylindrical housing dimensions (0.3,0.3,0.5) at (0,0,0.25), and a cube handle placeholder (0.25,0.06,0.12) at (0,0,0.56). This is blockout geometry, not a rendered or production-ready lamp.', (_lantern_image,))
_lantern_body = _primitive('housing', 'Lantern housing', 'cylinder', [.3, .3, .5], [0, 0, .25], _lantern_plan, _lantern_approval)
_lantern_handle = _primitive('handle', 'Handle placeholder', 'cube', [.25, .06, .12], [0, 0, .56], _lantern_plan, _lantern_approval)
_lantern_project = _project((_lantern_body, _lantern_handle))
CHAPTER_LANTERN = _course('chapter_lantern', '05', 'Before the lights come on',
    'Turn the camp’s need into a controllable product concept.', 'lantern', (
    _lantern_ref, _lantern_image, _lantern_plan, _lantern_approval, _lantern_body, _lantern_handle,
    _inspect(_lantern_body, 'Compare the housing proportions with the concept. The handle is a layout placeholder.'),
    _lantern_project, _verify((_lantern_image, _lantern_project)),
))

_emblem_ref = _choose('prologue_generation', 'emblem')
_emblem = _step('badge', 'Give the emblem a solid base', 'Create a 36 mm badge base with 3 mm thickness.',
    'scene.create_badge', parameters={'dimensions': [36, 36, 3], 'name': 'Guild badge base'}, after=(_emblem_ref.id,),
    action='Create the badge base', hint='The image is a visual reference. This step does not engrave or texture it.')
_print_check = _step('check', 'Check before slicing', 'Check dimensions, closed mesh, normals and the known base thickness.',
    'scene.check_print', inputs=(_input(_emblem),), action='Check the badge',
    hint='This checks the controlled badge base. It does not certify arbitrary models or a physical print.')
_stl = _step('stl', 'Keep the checked geometry', 'Export the checked badge base as STL for further slicer checks.',
    'export.stl', inputs=(_input(_emblem), _input(_print_check)), action='Export checked STL')
CHAPTER_EMBLEM = _course('chapter_emblem', '06', 'Let the badge remember you',
    'Prepare a member badge base for the next printing check.', 'emblem', (
    _emblem_ref, _emblem, _print_check, _stl, _verify((_stl,)),
))

_mascot_ref = _choose('chapter_lantern', 'mascot')
_mascot = _image('design', 'Meet the one who stayed',
    'Original guild companion merchandise design: a small mechanical raven with a practical warm lantern accessory inspired by the reference, readable silhouette, dark metal and warm brass, full body static character presentation, no franchise characters.', references=(_mascot_ref,))
_mascot_second = _image('display', 'Keep the same companion',
    'Preserve the exact reference mechanical raven character, accessories, color scheme and proportions. Make a static three-quarter merchandise display with a simple base. No animation, no new character parts.', references=(_mascot,))
CHAPTER_MASCOT = _course('chapter_mascot', '07', 'It decided to stay',
    'Give the new companion a consistent identity.', 'mascot', (
    _mascot_ref, _mascot, _mascot_second, _compare(_mascot, _mascot_second), _verify((_mascot, _mascot_second)),
))

_guild_ref = _choose('chapter_mascot', 'guild')
_guild = _image('hero', 'Announce tomorrow’s opening',
    'Original static advertising key visual for a restored travelers guild opening, reuse the reference companion and color palette, inviting warm doorway, clear focal subject and generous empty area for later typography, landscape composition, no generated lettering.', references=(_guild_ref,))
_guild_poster = _image('poster', 'Adapt the composition',
    'Keep the reference guild opening visual, subject identity and colors. Recompose for a vertical poster with clear visual hierarchy and empty typography area; do not stretch the subject. Static image, no video.', references=(_guild,))
CHAPTER_GUILD = _course('chapter_guild', '08', 'The guild opens tomorrow',
    'Bring the earlier work into a finished static announcement.', 'guild', (
    _guild_ref, _guild, _guild_poster, _compare(_guild, _guild_poster),
    _inspect(_guild_poster, 'Check the actual aspect ratio, subject consistency and space for text. Adjust the service format before resubmitting if needed.'),
    _verify((_guild, _guild_poster)),
))


def _advanced(course_id: str, number: str, title: str, summary: str, parent: str, cover: str) -> JourneyCourse:
    reference = _choose(parent, cover)
    references = (reference,)
    model_reference = reference
    if course_id == 'advanced_grove':
        model_reference = _image('marker', 'Isolate the waystation marker',
            'A single original weathered stone waystation marker inspired by the reference environment, complete freestanding object, three-quarter view, neutral plain background, no trees, architecture, ground plane or text.', references=(reference,))
        references = (reference, model_reference)
    model = _step('model', 'Bring the image into three dimensions',
        'Choose Tripo, review its quote and submit the image-to-model request.', 'generation.model',
        inputs=(_input(model_reference),), action='Review the model request',
        hint='This optional service may charge. A generated model still needs inspection.')
    imported = _step('import', 'Import your actual model', 'Import the successful task into this practice scene.',
        'scene.import_model', inputs=(_input(model),), action='Import the model')
    return _course(course_id, number, title, summary, cover, (
        *references, model, imported,
        _inspect(imported, 'Orbit the imported model. Check the back, silhouette, scale and small details before using it.'),
    ), 'Optional advanced practice')


ADVANCED_SWORD = _advanced('advanced_sword', '01+', 'Bring the sword into three dimensions',
    'Try image-to-model generation after the sword design.', 'chapter_sword', 'sword')
ADVANCED_GROVE = _advanced('advanced_grove', '03+', 'The waystation needs a stone marker',
    'Create one independent environment asset and check its scale.', 'chapter_grove', 'grove')
ADVANCED_MASCOT = _advanced('advanced_mascot', '07+', 'Let the companion take the stage',
    'Inspect a static figurine model from every side.', 'chapter_mascot', 'mascot')

PROLOGUE_COURSES = (PROLOGUE_WORKBENCH, PROLOGUE_GENERATION, PROLOGUE_ITERATION, PROLOGUE_GENESIS, PROLOGUE_RESUME)
CHAPTER_COURSES = (CHAPTER_SWORD, CHAPTER_POTION, CHAPTER_GROVE, CHAPTER_CAMP, CHAPTER_LANTERN, CHAPTER_EMBLEM, CHAPTER_MASCOT, CHAPTER_GUILD)
ADVANCED_COURSES = (ADVANCED_SWORD, ADVANCED_GROVE, ADVANCED_MASCOT)
V5_COURSES = (*PROLOGUE_COURSES, *CHAPTER_COURSES, *ADVANCED_COURSES)
