"""Presentation and continuity for chapter routes, without changing saved courses."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from .native_curriculum import NATIVE_MAIN_COURSES

if TYPE_CHECKING:
    from .course_types import JourneyCourse


@dataclass(frozen=True)
class CoursePresentation:
    section: str = 'legacy'
    industry: str = ''
    story: str = ''
    next_course_id: str = ''
    optional_parent: str = ''
    material_sources: tuple[str, ...] = ()
    outcome: str = ''


_LEGACY_PRESENTATION = CoursePresentation()
_PRESENTATIONS = {
    'prologue_workbench': CoursePresentation('basics', 'Interface', 'An old guild is waiting for its first sign.', 'prologue_generation'),
    'prologue_generation': CoursePresentation('basics', 'Image generation', 'A readable emblem will give the group a starting point.', 'prologue_iteration'),
    'prologue_iteration': CoursePresentation('basics', 'Reference iteration', 'Keep the identity while finding the right atmosphere.', 'prologue_genesis', material_sources=('prologue_generation',)),
    'prologue_genesis': CoursePresentation('basics', 'Agent Mode', 'Make a small, real change with a plan you can inspect.', 'prologue_resume', material_sources=('prologue_iteration', 'prologue_generation')),
    'prologue_resume': CoursePresentation('basics', 'Save and resume', 'Leave the work ready for your next visit.', 'chapter_sword', material_sources=('prologue_genesis',)),
    'chapter_sword': CoursePresentation('cases', 'Game props', 'The gatekeeper has kept the entrance safe. Now the guild can give the blade its own identity.', 'chapter_potion', material_sources=('prologue_generation',), outcome='Sword concept and hilt detail'),
    'chapter_potion': CoursePresentation('cases', 'E-commerce', 'A supply shop offers its first shipment. Clear product images will help travelers choose.', 'chapter_grove', material_sources=('chapter_sword', 'prologue_generation'), outcome='Product hero image and detail view'),
    'chapter_grove': CoursePresentation('cases', 'Environment design', 'The supplies are ready, but the forest path has disappeared. Give visitors a landmark.', 'chapter_camp', material_sources=('chapter_potion', 'chapter_sword'), outcome='Environment proposal and entrance revision'),
    'chapter_camp': CoursePresentation('cases', 'Spatial layout', 'The first travelers arrive after sunset. Find room for shelter and a clear route through camp.', 'chapter_lantern', material_sources=('chapter_grove',), outcome='Editable shelter and walkway blockout'),
    'chapter_lantern': CoursePresentation('cases', 'Product concepts', 'The camp needs a light that can travel. Start with a concept and check controllable proportions.', 'chapter_emblem', material_sources=('chapter_camp', 'chapter_grove'), outcome='Lantern concept and editable blockout'),
    'chapter_emblem': CoursePresentation('cases', '3D print preparation', 'The temporary emblem can become a member badge. Prepare its base before the slicer stage.', 'chapter_mascot', material_sources=('prologue_generation',), outcome='Checked badge base and STL file'),
    'chapter_mascot': CoursePresentation('cases', 'Character merchandise', 'One small visitor has chosen to stay. Give the new companion a recognizable design.', 'chapter_guild', material_sources=('chapter_lantern', 'chapter_emblem', 'chapter_potion'), outcome='Companion design and merchandise view'),
    'chapter_guild': CoursePresentation('cases', 'Advertising', 'Tomorrow the doors open again. Gather the group’s work into one clear invitation.', material_sources=('chapter_mascot', 'chapter_lantern', 'chapter_emblem', 'chapter_potion', 'chapter_sword'), outcome='Landscape key visual and vertical poster'),
    'advanced_sword': CoursePresentation('advanced', 'Optional · Tripo', 'Try a model after choosing a full sword view.', optional_parent='chapter_sword', material_sources=('chapter_sword',), outcome='Imported static sword model'),
    'advanced_grove': CoursePresentation('advanced', 'Optional · Tripo', 'Make one independent stone marker for the waystation.', optional_parent='chapter_grove', material_sources=('chapter_grove',), outcome='Imported waystation marker model'),
    'advanced_mascot': CoursePresentation('advanced', 'Optional · Tripo', 'Check a static figurine from every side.', optional_parent='chapter_mascot', material_sources=('chapter_mascot',), outcome='Imported static figurine model'),
    'skill_image_editing': CoursePresentation('skills', 'Local image editing', 'Edit, undo, save and apply an image using local tools.', outcome='PNG, editable image project and scene result'),
    'skill_local_revision': CoursePresentation('skills', 'Object revision', 'Practice changing one selected object and checking the parts that should stay.', outcome='Corrected sign and editable practice project'),
    'skill_recovery': CoursePresentation('skills', 'Local recovery', 'Practice a recoverable mistake, then return to a known good state.', outcome='Restored scene and editable practice project'),
}

for _index, _course in enumerate(NATIVE_MAIN_COURSES):
    _challenge_id = _course.id + '_challenge'
    _next_id = NATIVE_MAIN_COURSES[_index + 1].id if _index + 1 < len(NATIVE_MAIN_COURSES) else ''
    _PRESENTATIONS[_course.id] = CoursePresentation('blender', 'Blender native skill',
        _course.summary, _challenge_id, outcome='Verified practice and editable Blender project')
    _PRESENTATIONS[_challenge_id] = CoursePresentation('blender_challenge', 'Independent challenge',
        'Try a different target. Ask for help whenever you need it.', _next_id,
        optional_parent=_course.id, outcome='A separate record of your independent practice')

_DISPLAY_NUMBERS = {
    course_id: f'{number:02}'
    for number, course_id in enumerate(
        (key for key, item in _PRESENTATIONS.items() if item.section in {'basics', 'cases'}), 1)
}
_DISPLAY_NUMBERS.update({
    course_id: f'{number:02}'
    for number, course_id in enumerate(
        (key for key, item in _PRESENTATIONS.items() if item.section == 'advanced'), 1)
})
_DISPLAY_NUMBERS.update({'skill_image_editing': '01', 'skill_local_revision': '02', 'skill_recovery': '03'})
_DISPLAY_NUMBERS.update({course.id + suffix: f'{index:02}' for index, course in
                         enumerate(NATIVE_MAIN_COURSES, 1) for suffix in ('', '_challenge')})
_LEGACY_TITLES = {
    'workbench': 'Learn the interface and basic operations',
    'first_generation': 'Generate your first image',
    'reference_iteration': 'Edit an image with a reference',
    'genesis': 'Build a pavilion with Agent Mode',
    'revision': 'Select and modify scene objects',
    'delivery': 'Export a preview and save the project',
    'recovery': 'Stop a task and restore a checkpoint',
}


def course_display_title(course: JourneyCourse) -> str:
    """Name retained built-in lessons without rewriting their saved snapshots."""
    return _LEGACY_TITLES.get(course.id, course.title) if course.source == 'builtin' else course.title


def course_display_number(course_id: str, fallback: str) -> str:
    """Keep persisted numbers available for legacy data and media selection."""
    return _DISPLAY_NUMBERS.get(course_id, fallback)


def course_presentation(course_id: str) -> CoursePresentation:
    return _PRESENTATIONS.get(course_id, _LEGACY_PRESENTATION)


def visible_course_ids(section: str) -> tuple[str, ...]:
    return tuple(course_id for course_id, item in _PRESENTATIONS.items() if item.section == section)


def optional_course_ids(parent_id: str) -> tuple[str, ...]:
    return tuple(course_id for course_id, item in _PRESENTATIONS.items() if item.optional_parent == parent_id)


def recommended_course_id(completed_ids: tuple[str, ...], *, section: str = 'basics') -> str:
    """Recommend without locking access or awarding skipped practice."""
    route = visible_course_ids(section)
    return next((course_id for course_id in route if course_id not in completed_ids), route[0] if route else '')
