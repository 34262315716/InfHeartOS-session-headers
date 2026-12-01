"""Eight offline Blender lessons with separate, initially unprompted challenges."""
from __future__ import annotations

from dataclasses import dataclass
import json

from .capabilities import JsonValue
from .course_types import JourneyCourse, JourneyStep, MaterialInput
from .native_learning import NATIVE_SKILLS


@dataclass(frozen=True)
class NativeLesson:
    skill: str
    title: str
    summary: str
    concept: str
    prerequisite: str
    instruction: str
    challenge_instruction: str
    hints: tuple[str, str, str]
    challenge_hints: tuple[str, str, str]


NATIVE_LESSONS = (
    NativeLesson('select', 'Select and frame an object',
        'Find the intended object and bring it into a usable 3D View.',
        'Selection chooses what an operation affects. Framing changes your view, not the object.',
        'Use the practice 3D View in Object Mode. Mouse navigation and customized keymaps are supported.',
        'Select only Practice target, then frame it near the center of the 3D View with the entire object visible.',
        'Find the new Practice target among the rearranged objects. Make it the only selected object and show it fully near the center of the 3D View.',
        ('Selection chooses what an operation affects. Framing changes your view, not the object.',
         'Check the target name in the Outliner and use the View menu in the practice 3D View.',
         'Select Practice target in the Outliner or viewport. Choose View > Frame Selected, then adjust the view if needed. A number pad is not required.'),
        ('The active object and the visible view are checked separately.',
         'Use the Outliner to identify Practice target without relying on its screen position.',
         'Select only Practice target, then use View > Frame Selected in the 3D View.')),
    NativeLesson('move', 'Move precisely along a world axis',
        'Move an object a measured distance while preserving its shape and other transforms.',
        'World axes describe scene directions. Object Mode moves the object without editing its mesh.',
        'Select the practice target in Object Mode. Its starting transform is saved for comparison.',
        'Move Practice target exactly 1 m along world Z. Keep world X and Y, rotation and size unchanged.',
        'Move the new Practice target exactly 1.5 m along world X. Preserve its other world coordinates, rotation and size.',
        ('World axes describe scene directions. Object Mode moves the object without editing its mesh.',
         'Check Object Mode, the Global transform orientation and the Location fields in the Item sidebar.',
         'Use Move constrained to world Z and enter 1 m, or add 1 to the starting Z Location. Keep the other Location fields, Rotation and Scale unchanged.'),
        ('A relative distance is added to the original world position.',
         'Compare the target\'s current and starting world X coordinates; do not change its mesh.',
         'Use Move along global X by 1.5 m, or add 1.5 to the starting X Location.')),
    NativeLesson('extrude', 'Extrude the top face',
        'Create new mesh geometry by extruding one face of a known cube.',
        'Extrusion adds connecting faces. Moving or scaling the existing top face does not create that structure.',
        'This checker supports the prepared cube and its original top face. Keep the object transform unchanged.',
        'In Edit Mode and Face Select, select only the original top face. Extrude it 0.5 m upward along Z and leave the new top face selected.',
        'On the new cube, extrude only its original top face 0.8 m upward along Z. Leave the new cap selected in Edit Mode and Face Select.',
        ('Extrusion adds connecting faces. Moving or scaling the existing top face does not create that structure.',
         'Use Edit Mode and Face Select. The intended face is the horizontal face at the top of the original cube.',
         'Select only the top face, choose Extrude Region, constrain upward to Z and enter 0.5 m. Confirm once and leave the new top face selected.'),
        ('The challenge checks new side faces as well as the final height.',
         'Inspect the original top face and confirm Face Select is active before extruding.',
         'Extrude the original top face upward by 0.8 m, confirm, and keep the new cap selected. Undo accidental extra extrusions before checking.')),
    NativeLesson('bevel', 'Keep an editable bevel',
        'Round edges with a live modifier while keeping the source mesh editable.',
        'A modifier changes evaluated geometry while preserving the original mesh until it is applied.',
        'The prepared object already has applied scale. This exercise uses one Bevel modifier and no additional modifiers.',
        'Add one Bevel modifier to Practice target. Set Width to 0.1 m and Segments to 3, keep it enabled for viewport and render, and leave it unapplied.',
        'Give the new Practice target an editable bevel with Width 0.2 m and 4 Segments. Preserve its original mesh and keep the modifier enabled.',
        ('A modifier changes evaluated geometry while preserving the original mesh until it is applied.',
         'Open the target\'s Modifiers properties and inspect the Bevel settings and visibility toggles.',
         'Add Modifier > Bevel, use the Offset width type, set Width to 0.1 m and Segments to 3. Keep viewport and render visibility on; do not apply it.'),
        ('The modifier must remain available for later editing.',
         'Check the Bevel modifier\'s width, segments and visibility rather than editing vertices.',
         'Add one Bevel modifier with Offset Width 0.2 m and 4 Segments, keep it enabled and do not apply it.')),
    NativeLesson('material', 'Assign a Principled material',
        'Connect and assign a simple surface material with explicit color and roughness.',
        'A shader affects the object only when its material is assigned and connected to the active Material Output.',
        'This exercise checks one direct Principled BSDF connection with unlinked color and roughness inputs.',
        'Assign a Principled material to every face of Practice target. Connect it to Material Output Surface. Set Base Color to sRGB (0.8, 0.2, 0.1), approximately #CC331A, and Roughness to 0.35.',
        'Give every face of the new target a directly connected Principled material with sRGB Base Color (0.12, 0.45, 0.8), approximately #1F73CC, and Roughness 0.70.',
        ('A shader affects the object only when its material is assigned and connected to the active Material Output.',
         'Check the target\'s material slot and the Shader Editor. Follow the Surface link to the Principled BSDF.',
         'Create a material for the target. Connect Principled BSDF to Output Surface, set the Base Color hex value to CC331A and Roughness to 0.35. Keep both parameter inputs unlinked.'),
        ('An unused material or disconnected shader cannot change the target surface.',
         'Check that all faces use the intended slot and that the correct output is active.',
         'Assign the material to the whole target, connect Principled directly to Output Surface, set Base Color to 1F73CC and Roughness to 0.70.')),
    NativeLesson('camera', 'Frame a scene with a camera',
        'Set an active camera and place the target fully inside its composition.',
        'The active camera determines the rendered view. A free viewport view does not change that camera automatically.',
        'Use the practice scene\'s camera. The check measures framing and margins, not artistic quality.',
        'Set the practice camera as active. Center the entire target in its frame, keep at least 10 percent margin on every edge, and make its largest projected side at least 30 percent of the frame.',
        'Reframe the differently placed target with the active practice camera. Keep it centered with at least 15 percent margin and a largest projected side of at least 30 percent.',
        ('The active camera determines the rendered view. A free viewport view does not change that camera automatically.',
         'Enter the active camera view and inspect the frame edges, not the surrounding free viewport.',
         'Arrange a useful 3D View, then use View > Align View > Align Active Camera to View. Adjust the camera until the whole target is centered inside the required margins.'),
        ('A camera can point correctly while still clipping part of the target.',
         'Check all target corners against the camera frame and leave the larger challenge margin.',
         'Align the active camera to a useful view, then move it back or adjust its framing until the target fits with 15 percent edge margins.')),
    NativeLesson('light', 'Place and aim an Area Light',
        'Control the placement, power and size of one real scene light.',
        'An Area Light emits along its local negative Z direction. Power and size are separate controls.',
        'Work inside the practice scene. Only the requested position, direction, power and size are checked; lighting aesthetics are not scored.',
        'Add or select an Area Light in the practice scene. Set world Location to (-3, -4, 5) m, Power to 500 W and Size to 3 m. Aim its emitting side at Practice target.',
        'Place an Area Light at world Location (3, -4, 4) m, set Power to 750 W and Size to 2 m, and aim its emitting side at the new target.',
        ('An Area Light emits along its local negative Z direction. Power and size are separate controls.',
         'Check the light\'s Item transforms and Light Data properties, including the direction of its emitting side.',
         'Add > Light > Area. Set Location (-3, -4, 5), Power 500 W and Size 3 m. Rotate its local negative Z direction toward the target, then check the result.'),
        ('Matching power alone does not place or aim the light.',
         'Check world Location and Light Data separately; use the target center as your aiming point.',
         'Use an Area Light at (3, -4, 4), Power 750 W and Size 2 m, then rotate its emitting side toward the target center.')),
    NativeLesson('render', 'Render and keep editable work',
        'Produce a real PNG at the requested size and retain an editable practice project.',
        'Rendering produces pixels; saving an image and saving an editable Blender project preserve different results.',
        'The practice scene includes a camera and lighting. Render locally; no account or AI request is needed.',
        'Set output resolution to 640 by 480 at 100 percent. Render this practice scene, then use Save rendered PNG. Check the result and save the separate editable practice project.',
        'Independently deliver an 800 by 600 PNG rendered at 100 percent from this practice scene, plus its separate editable Blender project.',
        ('Rendering produces pixels; saving an image and saving an editable Blender project preserve different results.',
         'Check Output Properties for resolution and percentage. Wait for this scene\'s render to finish before saving its image.',
         'Set 640 by 480 at 100 percent, choose Render > Render Image, wait for completion, then choose Save rendered PNG in the coach. Check the result and save the practice project.'),
        ('An earlier render or a different scene\'s image does not prove this delivery.',
         'Compare Output Properties and the saved PNG dimensions with the challenge requirements.',
         'Set 800 by 600 at 100 percent, render the practice scene, save its PNG through the coach, then save its editable project.')),
)


def get_native_lesson(skill: str) -> NativeLesson:
    for lesson in NATIVE_LESSONS:
        if lesson.skill == skill:
            return lesson
    raise ValueError('Unknown Blender learning skill')


def course_identity(course_id: str) -> tuple[str, bool] | None:
    if not course_id.startswith('blender_'):
        return None
    remainder = course_id[len('blender_'):]
    challenge = remainder.endswith('_challenge')
    skill = remainder[:-len('_challenge')] if challenge else remainder
    return (skill, challenge) if skill in NATIVE_SKILLS else None


def hint_for(skill: str, challenge: bool, level: int) -> str:
    """Return only the requested tier; requesting help never advances a lesson."""
    lesson = get_native_lesson(skill)
    return (lesson.challenge_hints if challenge else lesson.hints)[level - 1] if 1 <= level <= 3 else ''


def persisted_hint_level(checkpoint: dict[str, JsonValue]) -> int:
    """Keep malformed help history usable without claiming independent work."""
    value = checkpoint.get('native_hint_level', 0)
    return value if type(value) is int and 0 <= value <= 3 else 3


def _course(lesson: NativeLesson, number: int, challenge: bool) -> JourneyCourse:
    mode = 'challenge' if challenge else 'guided'
    parameters = json.dumps(dict(skill=lesson.skill, mode=mode), sort_keys=True)
    instruction = lesson.challenge_instruction if challenge else lesson.instruction
    prepare = JourneyStep('prepare', 'Prepare native Blender practice',
        'Open a separate practice scene with a saved starting checkpoint. Your original scene is restored when you exit.',
        '', 'native_prepared', 'training.native.prepare', 'Prepare practice',
        capability_id='native.prepare', parameters_json=parameters)
    observe = JourneyStep('observe', 'Check the independent challenge' if challenge else 'Practice the Blender skill',
        instruction, '' if challenge else lesson.concept, 'native_observed',
        'scene.selection', 'Check result', capability_id='native.observe', parameters_json=parameters,
        depends_on=('prepare',))
    save = JourneyStep('save', 'Keep the editable practice project',
        'Save this verified practice as a separate editable Blender project. The original project is not overwritten.',
        '', 'native_project_saved', 'training.export.project', 'Save practice project',
        requires_artifact=True, capability_id='native.save', parameters_json=parameters,
        depends_on=('observe',), output_id='project', output_type='project')
    finish = JourneyStep('finish', 'Review the practice result',
        'Review the verified goal, the help you used and the saved work. One practice result does not claim permanent mastery.',
        '', 'native_finished', 'training.results', 'Finish practice', capability_id='native.finish',
        parameters_json=parameters, depends_on=('save',),
        inputs=(MaterialInput('project', 'save', 'project', 'project'),))
    return JourneyCourse('blender_' + lesson.skill + ('_challenge' if challenge else ''),
        f'B{number:02d}' + ('C' if challenge else ''),
        lesson.title + (' — independent challenge' if challenge else ''),
        lesson.challenge_instruction if challenge else lesson.summary,
        'About 5–10 minutes', 'threshold', (prepare, observe, save, finish),
        live_supported=True, goal=instruction)


NATIVE_MAIN_COURSES = tuple(_course(lesson, index, False) for index, lesson in enumerate(NATIVE_LESSONS, 1))
NATIVE_CHALLENGE_COURSES = tuple(_course(lesson, index, True) for index, lesson in enumerate(NATIVE_LESSONS, 1))
NATIVE_COURSES = NATIVE_MAIN_COURSES + NATIVE_CHALLENGE_COURSES
