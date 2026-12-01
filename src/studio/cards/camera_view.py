"""Serializable camera framing captured from the exact initiating 3D region.

No live viewport or camera reference survives capture. Execution may therefore
run from another area without changing the submitted view.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import bpy


VIEW_REQUIRED = "Activate a 3D viewport before adding a camera from its view"
LEGACY_VIEW_REQUIRED = "This old camera request has no saved view; use the camera card again"
_DOF_FIELDS = ("use_dof", "focus_distance", "aperture_fstop", "aperture_blades", "aperture_rotation", "aperture_ratio")


class CameraViewError(ValueError):
    pass


@dataclass(frozen=True)
class CameraViewSnapshot:
    schema: int
    source: str
    matrix_world: tuple[tuple[float, ...], ...]
    camera_type: str
    lens: float
    ortho_scale: float
    sensor_width: float
    sensor_height: float
    sensor_fit: str
    shift_x: float
    shift_y: float
    clip_start: float
    clip_end: float
    viewport_size: tuple[int, int]
    render_aspect: float
    dof: tuple[tuple[str, float | int | bool], ...] = ()

    def __post_init__(self) -> None:
        if self.schema != 1 or self.source not in {"PERSP", "ORTHO", "CAMERA"}:
            raise CameraViewError("The captured camera view format is invalid")
        if self.camera_type not in {"PERSP", "ORTHO"} or self.sensor_fit not in {"AUTO", "HORIZONTAL", "VERTICAL"}:
            raise CameraViewError("This camera projection is not supported by the view card")
        if (len(self.matrix_world) != 4 or any(len(row) != 4 for row in self.matrix_world)
                or any(not math.isfinite(value) for row in self.matrix_world for value in row)
                or any(abs(a-b) > 1e-6 for a, b in zip(self.matrix_world[3], (0., 0., 0., 1.)))):
            raise CameraViewError("The captured camera transform is invalid")
        rotation = self.matrix_world
        determinant = sum(rotation[0][i] * (rotation[1][(i+1)%3] * rotation[2][(i+2)%3]
                          - rotation[1][(i+2)%3] * rotation[2][(i+1)%3]) for i in range(3))
        if abs(determinant) < 1e-8:
            raise CameraViewError("The captured camera transform is invalid")
        positive = (self.lens, self.ortho_scale, self.sensor_width, self.sensor_height,
                    self.clip_start, self.clip_end, self.render_aspect)
        if (any(not math.isfinite(value) or value <= 0 for value in positive)
                or not all(math.isfinite(value) for value in (self.shift_x, self.shift_y))
                or self.clip_end <= self.clip_start or len(self.viewport_size) != 2
                or any(type(value) is not int or value <= 0 for value in self.viewport_size)):
            raise CameraViewError("The captured camera projection is invalid")
        if len({key for key, _value in self.dof}) != len(self.dof):
            raise CameraViewError("The captured camera depth of field is invalid")
        for key, value in self.dof:
            if key not in _DOF_FIELDS or not math.isfinite(value):
                raise CameraViewError("The captured camera depth of field is invalid")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> CameraViewSnapshot:
        if not isinstance(values, dict):
            raise CameraViewError("The captured camera view format is invalid")
        try:
            fields = dict(values)
            fields["matrix_world"] = tuple(tuple(float(value) for value in row) for row in fields["matrix_world"])
            fields["viewport_size"] = tuple(fields["viewport_size"])
            fields["dof"] = tuple(tuple(value) for value in fields.get("dof", ()))
            return cls(**fields)
        except (TypeError, KeyError, OverflowError) as error:
            raise CameraViewError("The captured camera view format is invalid") from error


def viewport_reason(context: bpy.types.Context) -> str:
    """Cheap source availability check; no fallback to another region or cursor."""
    try:
        if (context.area is None or context.area.type != "VIEW_3D"
                or context.region is None or context.region.type != "WINDOW"
                or context.region_data is None or context.space_data.type != "VIEW_3D"
                or context.region.width <= 0 or context.region.height <= 0):
            return VIEW_REQUIRED
        return ""
    except (AttributeError, ReferenceError, RuntimeError):
        return VIEW_REQUIRED


def capture_camera_view(context: bpy.types.Context) -> CameraViewSnapshot:
    reason = viewport_reason(context)
    if reason:
        raise CameraViewError(reason)
    region, view, space = context.region, context.region_data, context.space_data
    render = context.scene.render
    aspect = (render.resolution_x * render.pixel_aspect_x) / (render.resolution_y * render.pixel_aspect_y)
    common = {"schema": 1, "source": view.view_perspective,
              "viewport_size": (int(region.width), int(region.height)), "render_aspect": float(aspect)}
    if view.view_perspective == "CAMERA":
        camera = space.camera if space.use_local_camera else context.scene.camera
        if camera is None or camera.type != "CAMERA":
            raise CameraViewError("The current camera view has no valid camera")
        evaluated = camera.evaluated_get(context.evaluated_depsgraph_get())
        data = evaluated.data
        common.update(matrix_world=tuple(tuple(float(value) for value in row) for row in evaluated.matrix_world.normalized()),
                      camera_type=data.type, lens=float(data.lens), ortho_scale=float(data.ortho_scale),
                      sensor_width=float(data.sensor_width), sensor_height=float(data.sensor_height), sensor_fit=data.sensor_fit,
                      shift_x=float(data.shift_x), shift_y=float(data.shift_y),
                      clip_start=float(data.clip_start), clip_end=float(data.clip_end))
        focus_distance = float(data.dof.focus_distance)
        if data.dof.focus_object is not None:
            focus = data.dof.focus_object.evaluated_get(context.evaluated_depsgraph_get()).matrix_world.translation
            direction = -evaluated.matrix_world.col[2].xyz.normalized()
            focus_distance = abs((focus-evaluated.matrix_world.translation).dot(direction))
        common["dof"] = (("use_dof", data.dof.use_dof), ("focus_distance", focus_distance),
                         ("aperture_fstop", data.dof.aperture_fstop), ("aperture_blades", data.dof.aperture_blades),
                         ("aperture_rotation", data.dof.aperture_rotation), ("aperture_ratio", data.dof.aperture_ratio))
    else:
        horizontal = region.width >= region.height
        axis, sensor = (0, 36.) if horizontal else (1, 24.)
        coefficient = float(view.window_matrix[axis][axis])
        if not math.isfinite(coefficient) or coefficient <= 0:
            raise CameraViewError("The captured camera projection is invalid")
        perspective = view.view_perspective == "PERSP"
        common.update(matrix_world=tuple(tuple(float(value) for value in row) for row in view.view_matrix.inverted()),
                      camera_type="PERSP" if perspective else "ORTHO", lens=coefficient*sensor*.5 if perspective else 50.,
                      ortho_scale=2./coefficient if not perspective else 6., sensor_width=36., sensor_height=24.,
                      sensor_fit="HORIZONTAL" if horizontal else "VERTICAL", shift_x=0., shift_y=0.,
                      clip_start=float(space.clip_start), clip_end=float(space.clip_end))
    return CameraViewSnapshot(**common)


def apply_camera_view(camera: bpy.types.Object, snapshot: CameraViewSnapshot) -> None:
    data = camera.data
    # RNA treats nested sequence assignment as columns, unlike Matrix rows.
    # Use the native matrix value so serialized row-major transforms survive.
    matrix = camera.matrix_world.copy()
    for index, row in enumerate(snapshot.matrix_world):
        matrix[index] = row
    camera.matrix_world = matrix
    data.type = snapshot.camera_type
    values = snapshot.to_dict()
    for name in ("lens", "ortho_scale", "sensor_width", "sensor_height", "sensor_fit", "shift_x", "shift_y", "clip_start", "clip_end"):
        setattr(data, name, values[name])
    for name, value in snapshot.dof:
        setattr(data.dof, name, value)


def camera_matches_view(camera: bpy.types.Object, snapshot: CameraViewSnapshot, tolerance: float = 1e-4) -> bool:
    if camera.type != "CAMERA" or camera.data.type != snapshot.camera_type:
        return False
    if any(abs(a-b) > tolerance * max(1., abs(b)) for row, expected in zip(camera.matrix_world.normalized(), snapshot.matrix_world)
           for a, b in zip(row, expected)):
        return False
    data = camera.data
    actual = (data.lens, data.ortho_scale, data.sensor_width, data.sensor_height, data.shift_x, data.shift_y)
    expected = (snapshot.lens, snapshot.ortho_scale, snapshot.sensor_width, snapshot.sensor_height, snapshot.shift_x, snapshot.shift_y)
    return data.sensor_fit == snapshot.sensor_fit and all(abs(a-b) <= tolerance*max(1., abs(b)) for a, b in zip(actual, expected))
