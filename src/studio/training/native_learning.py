"""Pure, bounded checks of host-observed Blender learning snapshots.

Snapshots are JSON values produced by ``native_observation`` on Blender's main
thread. They are observations, never model-authored evidence. Common fields are
``owner_valid``, ``target_id``, ``active_id``, ``selected_ids``, and ``mode``.
``target`` carries row-major world/baseline matrices and dimensions. Skill data
lives in viewport, mesh, modifiers, evaluated_mesh, material, camera, light or
render. Missing, nonfinite and malformed measurements fail closed. No check
reads files, mutates Blender, executes operators or claims general mastery.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
import math
from typing import TypeAlias

from .capabilities import JsonValue


Snapshot: TypeAlias = dict[str, JsonValue]
Point: TypeAlias = tuple[float, float, float]
Mesh: TypeAlias = tuple[tuple[Point, ...], tuple[tuple[int, ...], ...]]
NATIVE_SKILLS = ('select', 'move', 'extrude', 'bevel', 'material', 'camera', 'light', 'render')
TOLERANCE = 0.001


@dataclass(frozen=True)
class Evaluation:
    matched: bool
    reason: str = ''
    evidence: Snapshot = field(default_factory=dict)


def srgb_to_linear(value: float) -> float:
    return value / 12.92 if value <= .04045 else ((value + .055) / 1.055) ** 2.4


def goal_for(skill: str, challenge: bool = False) -> Snapshot:
    """Return fresh JSON parameters shared by setup, observation and teaching."""
    if skill == 'select':
        return dict(margin=.05, center_tolerance=.2, min_extent=.1)
    if skill == 'move':
        return dict(delta=[1.5, 0, 0] if challenge else [0, 0, 1])
    if skill == 'extrude':
        return dict(axis=2, distance=.8 if challenge else .5)
    if skill == 'bevel':
        return dict(width=.2 if challenge else .1, segments=4 if challenge else 3)
    if skill == 'material':
        color = [.12, .45, .8] if challenge else [.8, .2, .1]
        return dict(color_srgb=color, color=[*(srgb_to_linear(v) for v in color), 1.0],
                    roughness=.7 if challenge else .35)
    if skill == 'camera':
        return dict(margin=.15 if challenge else .1, center_tolerance=.15, min_extent=.3)
    if skill == 'light':
        return dict(location=[3, -4, 4] if challenge else [-3, -4, 5],
                    energy=750 if challenge else 500, size=2 if challenge else 3,
                    direction_tolerance=.08)
    if skill == 'render':
        return dict(width=800 if challenge else 640, height=600 if challenge else 480)
    raise ValueError('Unknown Blender learning skill')


def _row(value: JsonValue) -> Snapshot:
    return value if isinstance(value, dict) else {}


def _number(value: JsonValue) -> float | None:
    if type(value) not in {int, float}:
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _vector(value: JsonValue, length: int) -> tuple[float, ...] | None:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        return None
    numbers = tuple(_number(item) for item in value)
    if any(item is None for item in numbers):
        return None
    return tuple(float(item) for item in numbers)


def _near(actual: JsonValue, expected: JsonValue, tolerance: float = TOLERANCE) -> bool:
    left, right = _number(actual), _number(expected)
    return left is not None and right is not None and abs(left - right) <= tolerance


def _vector_near(actual: JsonValue, expected: JsonValue, length: int) -> bool:
    left, right = _vector(actual, length), _vector(expected, length)
    return left is not None and right is not None and all(abs(a - b) <= TOLERANCE for a, b in zip(left, right))


def _failure(reason: str) -> Evaluation:
    return Evaluation(False, reason)


def _success(skill: str, challenge: bool, snapshot: Snapshot, measured: Snapshot) -> Evaluation:
    return Evaluation(True, 'The current practice goal is verified.',
                      dict(skill=skill, challenge=challenge, target_id=snapshot['target_id'],
                           verification='native_observation', measured=deepcopy(measured)))


def _projection(row: Snapshot, goal: Snapshot) -> bool:
    values = row.get('projection')
    if row.get('available') is not True or not isinstance(values, list) or len(values) != 8:
        return False
    points = tuple(_vector(value, 3) for value in values)
    if any(point is None or point[2] <= 0 for point in points):
        return False
    xs, ys = [point[0] for point in points], [point[1] for point in points]
    margin, tolerance, extent = float(goal['margin']), float(goal['center_tolerance']), float(goal['min_extent'])
    return (min(xs) >= margin and max(xs) <= 1 - margin and
            min(ys) >= margin and max(ys) <= 1 - margin and
            abs((min(xs) + max(xs)) / 2 - .5) <= tolerance and
            abs((min(ys) + max(ys)) / 2 - .5) <= tolerance and
            max(max(xs) - min(xs), max(ys) - min(ys)) >= extent)


def _read_mesh(row: Snapshot, prefix: str = '') -> Mesh | None:
    raw_vertices, raw_faces = row.get(prefix + 'vertices'), row.get(prefix + 'faces')
    if not isinstance(raw_vertices, list) or not isinstance(raw_faces, list):
        return None
    # These lessons deliberately observe tiny, known fixtures only.
    if not 4 <= len(raw_vertices) <= 256 or not 4 <= len(raw_faces) <= 256:
        return None
    vertices = tuple(_vector(vertex, 3) for vertex in raw_vertices)
    if any(vertex is None for vertex in vertices):
        return None
    faces: list[tuple[int, ...]] = []
    for raw in raw_faces:
        if (not isinstance(raw, list) or not 3 <= len(raw) <= 32 or
                any(type(index) is not int or not 0 <= index < len(vertices) for index in raw) or
                len(set(raw)) != len(raw)):
            return None
        faces.append(tuple(raw))
    return vertices, tuple(faces)


def _points_close(left: Point, right: Point) -> bool:
    return all(abs(a - b) <= TOLERANCE for a, b in zip(left, right))


def _cycle(face: tuple[int, ...]) -> tuple[int, ...]:
    # Start index is irrelevant; winding still matters for the outward surface.
    return min(face[index:] + face[:index] for index in range(len(face)))


def _same_mesh(left: Mesh, right: Mesh) -> bool:
    if len(left[0]) != len(right[0]) or len(left[1]) != len(right[1]):
        return False
    mapping: list[int] = []
    for point in left[0]:
        matches = [index for index, candidate in enumerate(right[0]) if _points_close(point, candidate)]
        if len(matches) != 1 or matches[0] in mapping:
            return False
        mapping.append(matches[0])
    return (Counter(_cycle(tuple(mapping[index] for index in face)) for face in left[1]) ==
            Counter(_cycle(face) for face in right[1]))


def _same_face(left: Mesh, left_face: tuple[int, ...], right: Mesh, right_face: tuple[int, ...]) -> bool:
    if len(left_face) != len(right_face):
        return False
    return any(all(_points_close(left[0][left_face[index]], right[0][right_face[(index + start) % len(right_face)]])
                   for index in range(len(left_face))) for start in range(len(right_face)))


def _extrusion_matches(row: Snapshot, distance: float) -> bool:
    before, after = _read_mesh(row, 'baseline_'), _read_mesh(row)
    if before is None or after is None or len(before[0]) != 8 or len(before[1]) != 6:
        return False
    vertices, faces = before
    if any(len(face) != 4 for face in faces):
        return False
    highest = max(point[2] for point in vertices)
    top = tuple(face for face in faces if all(abs(vertices[index][2] - highest) <= TOLERANCE for index in face))
    if len(top) != 1:
        return False
    face = top[0]
    lifted = tuple((vertices[index][0], vertices[index][1], vertices[index][2] + distance) for index in face)
    cap = tuple(range(len(vertices), len(vertices) + 4))
    sides = tuple((face[index], face[(index + 1) % 4], cap[(index + 1) % 4], cap[index]) for index in range(4))
    expected = (vertices + lifted, tuple(item for item in faces if item is not face) + (cap,) + sides)
    selected = row.get('selected_faces')
    if not isinstance(selected, list) or len(selected) != 1 or type(selected[0]) is not int:
        return False
    if not 0 <= selected[0] < len(after[1]):
        return False
    if not _same_face(after, after[1][selected[0]], expected, cap):
        return False
    return _same_mesh(after, expected)


def evaluate(skill: str, challenge: bool, snapshot: Snapshot) -> Evaluation:
    """Check only the declared lesson contract; caller owns attempt freshness."""
    if skill not in NATIVE_SKILLS:
        return _failure('This Blender skill is not supported by the local checker.')
    if (snapshot.get('owner_valid') is not True or not isinstance(snapshot.get('target_id'), str) or
            not snapshot['target_id']):
        return _failure('The practice target is missing or belongs to another attempt. Restore this step.')
    goal = goal_for(skill, challenge)
    target = _row(snapshot.get('target'))
    if skill in {'select', 'move', 'extrude', 'bevel', 'material'}:
        if (snapshot.get('active_id') != snapshot['target_id'] or
                snapshot.get('selected_ids') != [snapshot['target_id']]):
            return _failure('Select only the target object for this practice.')
        expected_mode = 'EDIT_MESH' if skill == 'extrude' else 'OBJECT'
        if snapshot.get('mode') != expected_mode:
            return _failure('Switch to Edit Mode for this face extrusion.' if skill == 'extrude' else
                            'Switch to Object Mode before checking this practice.')
    if skill == 'select':
        viewport = _row(snapshot.get('viewport'))
        if not _projection(viewport, goal):
            return _failure('Bring the entire target into the center of the practice 3D View.')
        return _success(skill, challenge, snapshot, dict(projection=viewport['projection']))
    if skill == 'move':
        current = _vector(target.get('world_matrix'), 16)
        baseline = _vector(target.get('baseline_world_matrix'), 16)
        if current is None or baseline is None:
            return _failure('The original object transform is unavailable. Restore this step.')
        expected = list(baseline)
        for axis, value in enumerate(goal['delta']):
            expected[axis * 4 + 3] += value
        if (not _vector_near(list(current), expected, 16) or
                not _vector_near(target.get('dimensions'), target.get('baseline_dimensions'), 3)):
            return _failure('Match the requested world-axis movement; keep the other axes, rotation and size unchanged.')
        return _success(skill, challenge, snapshot, dict(world_matrix=list(current), delta=goal['delta']))
    if skill == 'extrude':
        mesh = _row(snapshot.get('mesh'))
        if mesh.get('select_mode') != [False, False, True]:
            return _failure('Use Face Select and leave the new top face selected.')
        if not _vector_near(target.get('world_matrix'), target.get('baseline_world_matrix'), 16):
            return _failure('Keep the object transform unchanged; extrude the top face in Edit Mode.')
        if not _extrusion_matches(mesh, float(goal['distance'])):
            return _failure('Extrude only the original top face to the requested height and leave its new face selected.')
        return _success(skill, challenge, snapshot, dict(distance=goal['distance'], vertices=12, faces=10))
    if skill == 'bevel':
        modifiers = snapshot.get('modifiers')
        if not isinstance(modifiers, list) or len(modifiers) != 1:
            return _failure('Keep one editable Bevel modifier on the target object.')
        modifier = _row(modifiers[0])
        if (modifier.get('type') != 'BEVEL' or modifier.get('offset_type') != 'OFFSET' or
                modifier.get('show_viewport') is not True or
                modifier.get('show_render') is not True or not _near(modifier.get('width'), goal['width']) or
                type(modifier.get('segments')) is not int or modifier['segments'] != goal['segments']):
            return _failure('Set the requested bevel width and segments, with viewport and render visibility enabled.')
        mesh = _row(snapshot.get('mesh'))
        before, after = _read_mesh(mesh, 'baseline_'), _read_mesh(mesh)
        if before is None or after is None or not _same_mesh(before, after):
            return _failure('Keep the original mesh intact and leave the Bevel modifier unapplied.')
        evaluated = _row(snapshot.get('evaluated_mesh'))
        counts = _number(evaluated.get('vertices')), _number(evaluated.get('faces'))
        if counts[0] is None or counts[1] is None or counts[0] <= len(before[0]) or counts[1] <= len(before[1]):
            return _failure('The modifier is not producing beveled geometry. Check its edge limits and visibility.')
        return _success(skill, challenge, snapshot, dict(width=goal['width'], segments=goal['segments']))
    if skill == 'material':
        material = _row(snapshot.get('material'))
        if material.get('assigned') is not True:
            return _failure('Assign the practice material to every face of the target object.')
        if material.get('surface_connected') is not True:
            return _failure('Connect the Principled BSDF directly to the active Material Output Surface.')
        if material.get('inputs_unlinked') is not True:
            return _failure('Use direct Base Color and Roughness values for this introductory material.')
        if (not _vector_near(material.get('base_color'), goal['color'], 4) or
                not _near(material.get('roughness'), goal['roughness'])):
            return _failure('Match the requested color and roughness on the connected Principled BSDF.')
        return _success(skill, challenge, snapshot, dict(base_color=material['base_color'], roughness=material['roughness']))
    if skill == 'camera':
        camera = _row(snapshot.get('camera'))
        if camera.get('active') is not True:
            return _failure('Set the practice camera as this scene\'s active camera.')
        if not _projection(camera, goal):
            return _failure('Keep the target in front of the camera, centered, large enough and inside the required margin.')
        return _success(skill, challenge, snapshot, dict(projection=camera['projection']))
    if skill == 'light':
        light = _row(snapshot.get('light'))
        if light.get('owned') is not True or light.get('type') != 'AREA':
            return _failure('Add or select an Area Light inside this practice scene.')
        if (not _vector_near(light.get('location'), goal['location'], 3) or
                not _near(light.get('energy'), goal['energy'], .1) or
                not _near(light.get('size'), goal['size'])):
            return _failure('Match the required Area Light position, power and size.')
        position, aim = _vector(light.get('location'), 3), _vector(light.get('target_location'), 3)
        direction = _vector(light.get('direction'), 3)
        if position is None or aim is None or direction is None:
            return _failure('Aim the emitting side of the Area Light toward the practice target.')
        wanted = tuple(b - a for a, b in zip(position, aim))
        lengths = math.sqrt(sum(v * v for v in wanted)), math.sqrt(sum(v * v for v in direction))
        if min(lengths) <= TOLERANCE:
            return _failure('Aim the emitting side of the Area Light toward the practice target.')
        cosine = sum(a * b for a, b in zip(wanted, direction)) / (lengths[0] * lengths[1])
        if cosine < math.cos(float(goal['direction_tolerance'])):
            return _failure('Aim the emitting side of the Area Light toward the practice target.')
        return _success(skill, challenge, snapshot, dict(location=light['location'], energy=light['energy'], size=light['size']))
    render = _row(snapshot.get('render'))
    if render.get('owner_valid') is not True or render.get('completed') is not True:
        return _failure('Complete a render of this practice scene before saving its result.')
    if render.get('provenance_valid') is not True:
        return _failure('This image does not match the recorded practice render. Save the current render result again.')
    if render.get('image_decodable') is not True or not isinstance(render.get('image_path'), str) or not render['image_path']:
        return _failure('Save the completed render as a readable PNG in this practice\'s output folder.')
    dimensions = ('configured_width', 'configured_height', 'image_width', 'image_height')
    expected = (goal['width'], goal['height'], goal['width'], goal['height'])
    if (type(render.get('configured_percentage')) is not int or render['configured_percentage'] != 100 or
            any(type(render.get(key)) is not int or render[key] != value for key, value in zip(dimensions, expected))):
        return _failure('Match the requested output dimensions at 100 percent, then render and save again.')
    return _success(skill, challenge, snapshot, dict(width=goal['width'], height=goal['height'], image_path=render['image_path']))
