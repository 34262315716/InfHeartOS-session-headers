"""Compare texture coordinates on triangle corners, independently of GLB vertex splits."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import bpy
from mathutils import Matrix
import numpy as np

MAX_TRANSFER_TRIANGLES = 200_000
POSITION_EPSILON = 1e-6
UV_EPSILON = 1e-5
# The original may have this share of its faces (at least ``_MIN_DROPPED_COPIES``) more than the candidate, when each
# surplus face is a further copy of a face over the same three points: texturing services keep one copy (Tripo
# dropped one of a back-to-back pair). The applied material shows on the dropped copies through their own UVs.
_DROPPED_COPY_SHARE = .001
_MIN_DROPPED_COPIES = 8
# Grid cells for point matching: at least ``POSITION_EPSILON`` wide, so every original point that close to a candidate
# point lies in the 27 cells around it. Normalized coordinates span [-.5, .5], well inside the 20 bits per axis.
_CELL = 2 * POSITION_EPSILON
_CELL_BITS = 20


def _array(items: bpy.types.bpy_prop_collection, name: str, width: int, dtype: type) -> np.ndarray:
    data = np.empty((len(items), width), dtype=dtype)
    items.foreach_get(name, data.ravel())
    return data


@dataclass
class MaterialSurface:
    positions: np.ndarray
    triangles: np.ndarray
    slots: np.ndarray
    uv: np.ndarray | None

    @classmethod
    def read(cls, mesh: bpy.types.Mesh, matrix: Matrix | None = None) -> MaterialSurface:
        mesh.calc_loop_triangles()
        if not mesh.loop_triangles or len(mesh.loop_triangles) > MAX_TRANSFER_TRIANGLES:
            raise ValueError("Direct texturing supports up to 200,000 triangles on one mesh")
        positions = _array(mesh.vertices, "co", 3, np.float32).astype(np.float64)
        if matrix is not None:
            transform = np.asarray(matrix)
            positions = positions @ transform[:3, :3].T + transform[:3, 3]
        triangles = _array(mesh.loop_triangles, "vertices", 3, np.int32)
        faces = _array(mesh.loop_triangles, "polygon_index", 1, np.int32).ravel()
        slots = _array(mesh.polygons, "material_index", 1, np.int32).ravel()[faces]
        uv = None
        if len(mesh.uv_layers) == 1:
            loops = _array(mesh.loop_triangles, "loops", 3, np.int32)
            uv = _array(mesh.uv_layers[0].uv, "vector", 2, np.float32)[loops]
        return cls(positions, triangles, slots, uv)

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for values in (self.positions, self.triangles, self.slots, self.uv):
            if values is not None:
                digest.update(values.tobytes())
        return digest.hexdigest()

    def normalized(self) -> np.ndarray:
        low, high = self.positions.min(axis=0), self.positions.max(axis=0)
        span = float((high - low).max())
        if not np.all(np.isfinite((low, high))) or span <= 1e-12:
            raise ValueError("The model has invalid surface coordinates")
        return (self.positions - (high + low) * .5) / span


def _cell_codes(cells: np.ndarray) -> np.ndarray:
    shifted = cells + (1 << (_CELL_BITS - 1))
    return (shifted[:, 0] << (2 * _CELL_BITS)) | (shifted[:, 1] << _CELL_BITS) | shifted[:, 2]


def _match_points(points: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """The index in ``points`` of the one point within ``POSITION_EPSILON`` of each candidate point."""
    codes = _cell_codes(np.floor(points / _CELL).astype(np.int64))
    order = np.argsort(codes, kind="stable")
    cells, starts, sizes = np.unique(codes[order], return_index=True, return_counts=True)
    home = np.floor(candidates / _CELL).astype(np.int64)
    found = np.zeros(len(candidates), dtype=np.int64)
    matched = np.full(len(candidates), -1, dtype=np.int64)
    for offset in np.stack(np.meshgrid(*([np.arange(-1, 2)] * 3), indexing="ij"), axis=-1).reshape(-1, 3):
        neighbour = _cell_codes(home + offset)
        at = np.minimum(np.searchsorted(cells, neighbour), len(cells) - 1)
        present = cells[at] == neighbour
        low, count = starts[at], np.where(present, sizes[at], 0)
        for step in range(int(count.max(initial=0))):
            rows = np.nonzero(step < count)[0]
            index = order[low[rows] + step]
            close = np.linalg.norm(points[index] - candidates[rows], axis=1) <= POSITION_EPSILON
            found[rows[close]] += 1
            matched[rows[close]] = index[close]
    if np.any(found != 1):
        raise ValueError("The candidate surface does not uniquely match the original")
    return matched


def _rotated(corners: np.ndarray) -> np.ndarray:
    """A face's corners from its lowest point on, keeping the winding."""
    return np.roll(corners, -int(np.argmin(corners)))


def _copy_distance(source: np.ndarray, source_uv: np.ndarray | None, row: int,
                   candidate: np.ndarray, candidate_uv: np.ndarray | None, other: int) -> tuple[bool, float]:
    """How far source face ``row`` is from candidate face ``other`` over the same points: a different winding first,
    then the texture coordinates at each point."""
    winding = not np.array_equal(_rotated(source[row]), _rotated(candidate[other]))
    if source_uv is None or candidate_uv is None:
        return winding, 0.
    at = {int(point): candidate_uv[other][index] for index, point in enumerate(candidate[other])}
    return winding, float(sum(np.abs(source_uv[row][index] - at[int(point)]).sum()
                              for index, point in enumerate(source[row])))


def _copies_kept(source: np.ndarray, source_uv: np.ndarray | None,
                 candidate: np.ndarray, candidate_uv: np.ndarray | None) -> np.ndarray:
    """Rows of the source faces to compare (corners as shared point indices): all of them, less the copies of a face
    over the same three points that the candidate has fewer of. The copies nearest the candidate's are kept."""
    width = int(max(source.max(), candidate.max())) + 1

    def encode(corners: np.ndarray) -> np.ndarray:
        ordered = np.sort(corners, axis=1).astype(np.int64)
        return (ordered[:, 0] * width + ordered[:, 1]) * width + ordered[:, 2]

    source_code, candidate_code = encode(source), encode(candidate)
    codes, counts = np.unique(source_code, return_counts=True)
    repeated = codes[counts > 1]
    keep = np.ones(len(source), dtype=bool)
    source_order, candidate_order = np.argsort(source_code, kind="stable"), np.argsort(candidate_code, kind="stable")
    source_sorted, candidate_sorted = source_code[source_order], candidate_code[candidate_order]
    bounds = zip(np.searchsorted(source_sorted, repeated, "left"), np.searchsorted(source_sorted, repeated, "right"),
                 np.searchsorted(candidate_sorted, repeated, "left"),
                 np.searchsorted(candidate_sorted, repeated, "right"))
    for source_low, source_high, candidate_low, candidate_high in bounds:
        rows = [int(row) for row in source_order[source_low:source_high]]
        others = [int(row) for row in candidate_order[candidate_low:candidate_high]]
        if not others or len(others) >= len(rows):
            continue  # None kept is a different surface, which the face comparison reports.
        chosen: list[int] = []
        for other in others:
            chosen.append(min((row for row in rows if row not in chosen), key=lambda row: _copy_distance(
                source, source_uv, row, candidate, candidate_uv, other)))
        keep[[row for row in rows if row not in chosen]] = False
    return np.nonzero(keep)[0]


def _sorted_faces(triangles: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Rotate each face to its lowest vertex, preserving winding and the correspondence of the UV corners.
    faces = positions[triangles]
    order = (np.argmin(faces, axis=1)[:, None] + np.arange(3)) % 3
    rotated = np.take_along_axis(faces, order, axis=1)
    rows = np.lexsort(rotated.T[::-1])
    return rotated[rows], rows, order[rows]


def compare_surfaces(source: MaterialSurface, candidate: MaterialSurface, *, require_uv: bool = True) -> None:
    if require_uv and (source.uv is None or candidate.uv is None):
        raise ValueError("Direct application requires one UV map on each mesh")
    surplus = len(source.triangles) - len(candidate.triangles)
    if surplus < 0 or surplus > max(_MIN_DROPPED_COPIES, int(len(source.triangles) * _DROPPED_COPY_SHARE)):
        raise ValueError("The candidate has different faces; keep it as a model asset")
    coordinates, inverse = np.unique(source.normalized(), axis=0, return_inverse=True)
    new_points, new_inverse = np.unique(candidate.normalized(), axis=0, return_inverse=True)
    matched = _match_points(coordinates, new_points)
    if surplus:
        keep = _copies_kept(inverse.reshape(-1)[source.triangles], source.uv,
                            matched[new_inverse.reshape(-1)][candidate.triangles], candidate.uv)
        if len(keep) != len(candidate.triangles):
            raise ValueError("The candidate has different faces; keep it as a model asset")
        source = MaterialSurface(source.positions, source.triangles[keep], source.slots[keep],
                                 None if source.uv is None else source.uv[keep])
    a, ar, ac = _sorted_faces(source.triangles, inverse.reshape(-1))
    b, br, bc = _sorted_faces(candidate.triangles, matched[new_inverse.reshape(-1)])
    if (not np.array_equal(a, b) or np.any(np.all(a[1:] == a[:-1], axis=1)) or np.any(a[:, 0] == a[:, 1])
            or np.any(a[:, 0] == a[:, 2]) or np.any(a[:, 1] == a[:, 2])
            or not np.array_equal(source.slots[ar], candidate.slots[br])):
        raise ValueError("The candidate faces or material assignments do not match")
    if not require_uv:
        return
    old_uv = np.take_along_axis(source.uv[ar], ac[:, :, None], axis=1)
    new_uv = np.take_along_axis(candidate.uv[br], bc[:, :, None], axis=1)
    if not np.all(np.abs(old_uv - new_uv) <= UV_EPSILON):
        raise ValueError("The candidate uses different UV coordinates; keep it as a model asset")
