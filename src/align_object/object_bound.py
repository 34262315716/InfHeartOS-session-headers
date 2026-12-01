import bpy
import numpy as np
from mathutils import Matrix, Vector

from .align_props_constants import VALID_OBJ_TYPE
from .math_matrix import np_matrix_dot


def bound_to_tuple(obj: bpy.types.Object, matrix: Matrix | None = None) -> tuple:
    if matrix:
        return tuple(matrix @ Vector(i[:]) for i in obj.bound_box)
    return tuple(i[:] for i in obj.bound_box)


def from_vector_get_bound_box(cbb: list[Vector]) -> list[Vector]:
    xl = [c[0] for c in cbb]
    yl = [c[1] for c in cbb]
    zl = [c[2] for c in cbb]
    max_x, min_x = max(xl), min(xl)
    max_y, min_y = max(yl), min(yl)
    max_z, min_z = max(zl), min(zl)
    return [
        Vector((max_x, min_y, min_z)),
        Vector((max_x, min_y, max_z)),
        Vector((max_x, max_y, max_z)),
        Vector((max_x, max_y, min_z)),
        Vector((min_x, min_y, min_z)),
        Vector((min_x, min_y, max_z)),
        Vector((min_x, max_y, max_z)),
        Vector((min_x, max_y, min_z)),
    ]


def _get_mesh(data: object):
    if isinstance(data, bpy.types.Mesh):
        data.update()
        return data
    if isinstance(data, bpy.types.Object) and data.type == "MESH":
        data.update_from_editmode()
        return data.data
    raise TypeError(f"not a mesh object: {data!r}")


def vertices_co(data, *, matrix=None, debug=False):
    del debug  # 与 MP7 接口一致，保留参数
    try:
        mesh_data = _get_mesh(data)
    except TypeError:
        return None
    vertices = mesh_data.vertices
    v_l = len(vertices)
    np_co = np.zeros(v_l * 3, dtype=np.float32)
    vertices.foreach_get("co", np_co)
    np_co = np_co.reshape((v_l, 3))
    if matrix is not None:
        np_co = np_matrix_dot(np_co, matrix)
    return np_co


def get_count_bound_box(obj: bpy.types.Object) -> list[Vector]:
    mat = obj.matrix_world
    if obj.type in VALID_OBJ_TYPE:
        if obj.type == "MESH":
            data = vertices_co(obj, matrix=mat)
            if data is None or len(data) == 0:
                bound_box = [mat @ Vector(b) for b in obj.bound_box]
                return bound_box
            min_c = np.min(data, axis=0)
            max_c = np.max(data, axis=0)
            return from_vector_get_bound_box([Vector(min_c), Vector(max_c)])
        data = np.array(bound_to_tuple(obj, matrix=mat))
        min_c = np.min(data, axis=0)
        max_c = np.max(data, axis=0)
        return from_vector_get_bound_box([Vector(min_c), Vector(max_c)])
    return [mat @ Vector(b) for b in obj.bound_box]
