"""Finite, small primitive geometry for owned training meshes only."""
from __future__ import annotations

import math

Vector3 = tuple[float, float, float]
SHAPES = frozenset({"cube", "cylinder", "sphere"})


def vector3(value: list[float] | tuple[float, ...], lower: float, upper: float) -> Vector3:
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or any(type(item) not in (int, float) or not math.isfinite(item)
                   or not lower <= item <= upper for item in value)):
        raise ValueError("Expected three finite coordinates within the training limits")
    return float(value[0]), float(value[1]), float(value[2])


def primitive_geometry(shape: str, dimensions: Vector3) -> tuple[list[Vector3], list[tuple[int, ...]]]:
    """Create at most 266 vertices; no operators, scripts or user topology."""
    x, y, z = (item / 2 for item in vector3(dimensions, .05, 20.0))
    if shape == "cube":
        return ([(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),
                 (-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)],
                [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
    if shape not in SHAPES:
        raise ValueError("Only cube, cylinder and sphere are supported")
    segments = 24
    if shape == "cylinder":
        vertices = [(x * math.cos(i * math.tau / segments), y * math.sin(i * math.tau / segments), height)
                    for height in (-z, z) for i in range(segments)]
        faces = [(i, (i + 1) % segments, (i + 1) % segments + segments, i + segments) for i in range(segments)]
        faces.extend((tuple(reversed(range(segments))), tuple(range(segments, segments * 2))))
        return vertices, faces
    rings = 12
    vertices = [(0., 0., z)]
    vertices.extend((x * math.sin(j * math.pi / rings) * math.cos(i * math.tau / segments),
                     y * math.sin(j * math.pi / rings) * math.sin(i * math.tau / segments),
                     z * math.cos(j * math.pi / rings))
                    for j in range(1, rings) for i in range(segments))
    bottom = len(vertices)
    vertices.append((0., 0., -z))
    faces = [(0, 1 + i, 1 + (i + 1) % segments) for i in range(segments)]
    for ring in range(rings - 2):
        a, b = 1 + ring * segments, 1 + (ring + 1) * segments
        faces.extend((a + i, b + i, b + (i + 1) % segments, a + (i + 1) % segments) for i in range(segments))
    last = 1 + (rings - 2) * segments
    faces.extend((last + i, bottom, last + (i + 1) % segments) for i in range(segments))
    return vertices, faces
