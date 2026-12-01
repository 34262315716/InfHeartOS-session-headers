"""Small deterministic extrusion, mesh inspection and millimetre STL encoding."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import struct

Vector3 = tuple[float, float, float]
Face = tuple[int, ...]


def badge_geometry(dimensions: list[float] | tuple[float, ...]) -> tuple[list[Vector3], list[Face]]:
    if (len(dimensions) != 3 or any(type(v) not in {int, float} or not math.isfinite(v) for v in dimensions)
            or not 10 <= dimensions[0] <= 100 or dimensions[0] != dimensions[1]
            or not 1 <= dimensions[2] <= 10):
        raise ValueError("Use a badge diameter of 10–100 mm and thickness of 1–10 mm")
    radius, thickness = dimensions[0] * .5, dimensions[2]
    segments = 32
    vertices = [(radius * math.cos(i * math.tau / segments), radius * math.sin(i * math.tau / segments), z)
                for z in (0., thickness) for i in range(segments)]
    faces = [(i, (i + 1) % segments, (i + 1) % segments + segments, i + segments) for i in range(segments)]
    faces.extend((tuple(reversed(range(segments))), tuple(range(segments, segments * 2))))
    return vertices, faces


def _subtract(a: Vector3, b: Vector3) -> Vector3:
    return tuple(x - y for x, y in zip(a, b))


def _cross(a: Vector3, b: Vector3) -> Vector3:
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def _dot(a: Vector3, b: Vector3) -> float:
    return sum(x * y for x, y in zip(a, b))


def triangulate(faces: list[Face] | tuple[Face, ...]) -> tuple[tuple[int, int, int], ...]:
    """Fan triangulation is used only for the known convex badge faces."""
    return tuple((face[0], face[i], face[i + 1]) for face in faces for i in range(1, len(face) - 1))


def mesh_fingerprint(vertices: list[Vector3], faces: list[Face]) -> str:
    encoded = json.dumps([vertices, faces], separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def inspect_print_mesh(vertices: list[Vector3], faces: list[Face], *, known_thickness_mm: float | None = None) -> dict:
    if (not vertices or len(vertices) > 200000 or not faces or len(faces) > 400000
            or any(len(v) != 3 or any(not math.isfinite(n) or abs(n) > 100000 for n in v) for v in vertices)
            or any(len(f) < 3 or len(set(f)) != len(f) or any(type(i) is not int or not 0 <= i < len(vertices) for i in f) for f in faces)):
        raise ValueError("The printable mesh contains invalid or excessive geometry")
    edges = defaultdict(list)
    for face in faces:
        for a, b in zip(face, (*face[1:], face[0])):
            edges[tuple(sorted((a, b)))].append((a, b))
    nonmanifold = sum(len(uses) != 2 for uses in edges.values())
    inconsistent = sum(len(uses) == 2 and uses[0] != uses[1][::-1] for uses in edges.values())
    triangles = triangulate(faces)
    degenerate = sum(_dot(n, n) < 1e-16 for a, b, c in triangles
                     for n in (_cross(_subtract(vertices[b], vertices[a]), _subtract(vertices[c], vertices[a])),))
    volume = sum(_dot(vertices[a], _cross(vertices[b], vertices[c])) for a, b, c in triangles) / 6
    dimensions = [max(v[i] for v in vertices) - min(v[i] for v in vertices) for i in range(3)]
    thickness_ok = known_thickness_mm is not None and math.isfinite(known_thickness_mm) and known_thickness_mm >= 1
    issues = []
    if nonmanifold:
        issues.append("Open or non-manifold edges")
    if inconsistent or volume <= 1e-6:
        issues.append("Inconsistent or inward face orientation")
    if degenerate:
        issues.append("Degenerate faces")
    if not thickness_ok:
        issues.append("Wall thickness needs manual checking")
    return {"version": 1, "fingerprint": mesh_fingerprint(vertices, faces), "dimensions_mm": dimensions,
            "triangles": len(triangles), "nonmanifold_edges": nonmanifold, "inconsistent_edges": inconsistent,
            "degenerate_triangles": degenerate, "volume_mm3": volume, "thickness_mm": known_thickness_mm,
            "issues": issues, "ready_for_slicer": not issues,
            "scope": "Known extruded badge only. Check supports, tolerances and slicer preview before printing."}


def binary_stl(vertices: list[Vector3], faces: list[Face]) -> bytes:
    triangles = triangulate(faces)
    result = bytearray(b"InfHeartOS training badge; coordinates in millimetres".ljust(80, b"\0"))
    result.extend(struct.pack("<I", len(triangles)))
    for a, b, c in triangles:
        normal = _cross(_subtract(vertices[b], vertices[a]), _subtract(vertices[c], vertices[a]))
        length = math.sqrt(_dot(normal, normal))
        normal = tuple(n / length for n in normal) if length else (0., 0., 0.)
        result.extend(struct.pack("<12fH", *normal, *vertices[a], *vertices[b], *vertices[c], 0))
    return bytes(result)
