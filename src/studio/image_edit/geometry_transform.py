"""Transform editable AI mask geometry with the local image pixel orientation.

The result is a detached session checkpoint. Its runtime undo stack starts
empty; a document-level history can retain the input session for rollback.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np

from ...utils.image_transforms import scaled_size, transform_rgba_array
from .layers import EditSession, MaskLayer, Stroke
from .vector_path import BezierAnchor, BezierPath, BezierSubpath


def transform_edit_session(
    session: EditSession,
    output_image_path: str,
    *,
    rotation: int = 0,
    scale: float = 1.0,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
    output_size: tuple[int, int] | None = None,
    output_revision: str = "",
) -> EditSession:
    """Return geometry aligned to ``ImageProcessor.transform_image``.

    Positive rotation is clockwise in top-down image space; the mirrors are
    applied after rotation. ``output_size`` can verify the actual pixel result.
    The caller supplies the transformed file path and its new source revision.
    """
    if type(rotation) is not int or rotation % 90 != 0:
        raise ValueError("Image rotation must be an integer multiple of 90 degrees")
    if type(flip_horizontal) is not bool or type(flip_vertical) is not bool:
        raise TypeError("Image mirror flags must be boolean")
    if not output_image_path or not isinstance(output_image_path, str):
        raise ValueError("A transformed image path is required")
    if not isinstance(output_revision, str):
        raise TypeError("Output image revision must be text")
    width, height = session.image_width, session.image_height
    if width <= 0 or height <= 0:
        raise ValueError("Source image dimensions must be positive")
    turns = (rotation // 90) % 4
    oriented_size = (height, width) if turns % 2 else (width, height)
    target_size = scaled_size(*oriented_size, scale)
    if any(not 0.0 <= layer.path_feather_pixels * scale <= 128.0 for layer in session.layers):
        raise ValueError("Scaled path feather must be between 0 and 128 pixels")
    if output_size is not None:
        if (type(output_size) is not tuple or len(output_size) != 2
                or any(type(value) is not int for value in output_size)
                or output_size != target_size):
            raise ValueError("Transformed image size does not match mask geometry")

    result = EditSession(output_image_path, *target_size, session.model_name)
    result.global_prompt = session.global_prompt
    result.local_reference = deepcopy(session.local_reference)
    result.source_locations = deepcopy(session.source_locations)
    result.source_image_revision = output_revision
    result.completed = session.completed
    result.reference_paths = list(session.reference_paths)

    for layer in session.layers:
        transformed_layer = MaskLayer(
            description=layer.description,
            visible=layer.visible,
            enabled=layer.enabled,
            vector_path=layer.vector_path.transformed(
                rotation=rotation,
                flip_horizontal=flip_horizontal,
                flip_vertical=flip_vertical,
            ),
            path_feather_pixels=layer.path_feather_pixels * scale,
            color=layer.color,
            id=layer.id,
        )
        for stroke in layer.strokes:
            selection = None
            if stroke.selection is not None:
                if (stroke.selection.dtype != np.uint8 or stroke.selection.ndim != 2
                        or not all(stroke.selection.shape)):
                    raise ValueError("A selection must be a non-empty grayscale array")
                oriented = transform_rgba_array(
                    stroke.selection[:, :, np.newaxis],
                    rotation=rotation,
                    flip_horizontal=flip_horizontal,
                    flip_vertical=flip_vertical,
                )
                selection = oriented[:, :, 0].copy()
                selection.setflags(write=False)
            transformed_stroke = Stroke(
                points=[_transform_point(point, turns, flip_horizontal, flip_vertical)
                        for point in stroke.points],
                radius=stroke.radius,
                erase=stroke.erase,
                strength=stroke.strength,
                hardness=stroke.hardness,
                selection=selection,
                undo_group=stroke.undo_group,
            )
            transformed_stroke.cache_id = stroke.cache_id
            transformed_layer.strokes.append(transformed_stroke)
        transformed_layer._bind_stroke_recorder(
            result._record_stroke_added,
            result._selection_group_is_live_for_layer,
        )
        result.layers.append(transformed_layer)
    result.select_layer(session._active_id)
    return result


def _transform_point(
    point: tuple[float, float],
    turns: int,
    flip_horizontal: bool,
    flip_vertical: bool,
) -> tuple[float, float]:
    x, y = point
    if turns == 1:
        x, y = 1.0 - y, x
    elif turns == 2:
        x, y = 1.0 - x, 1.0 - y
    elif turns == 3:
        x, y = y, 1.0 - x
    if flip_horizontal:
        x = 1.0 - x
    if flip_vertical:
        y = 1.0 - y
    return x, y


def resize_canvas_edit_session(
    session: EditSession,
    output_image_path: str,
    *,
    offset_x: int,
    offset_y: int,
    new_width: int,
    new_height: int,
    output_revision: str = "",
) -> EditSession:
    """Offset and rescale editable AI mask geometry for a canvas resize (crop or expand)."""
    if not output_image_path or not isinstance(output_image_path, str):
        raise ValueError("A transformed image path is required")
    if not isinstance(output_revision, str):
        raise TypeError("Output image revision must be text")
    width, height = session.image_width, session.image_height
    if width <= 0 or height <= 0:
        raise ValueError("Source image dimensions must be positive")
    if new_width <= 0 or new_height <= 0:
        raise ValueError("New canvas dimensions must be positive")

    result = EditSession(output_image_path, new_width, new_height, session.model_name)
    result.global_prompt = session.global_prompt
    result.local_reference = deepcopy(session.local_reference)
    result.source_locations = deepcopy(session.source_locations)
    result.source_image_revision = output_revision
    result.completed = session.completed
    result.reference_paths = list(session.reference_paths)

    def _transform_pt(pt: tuple[float, float]) -> tuple[float, float]:
        px = pt[0] * width + offset_x
        py = pt[1] * height + offset_y
        return (px / new_width, py / new_height)

    def _transform_anchor_pt(pt: tuple[float, float]) -> tuple[float, float]:
        cx, cy = _transform_pt(pt)
        return (max(0.0, min(1.0, cx)), max(0.0, min(1.0, cy)))

    for layer in session.layers:
        transformed_subpaths = []
        for subpath in layer.vector_path.subpaths:
            transformed_anchors = []
            for anchor in subpath.anchors:
                pos = _transform_anchor_pt(anchor.position)
                hin = _transform_pt(anchor.handle_in) if anchor.handle_in is not None else None
                hout = _transform_pt(anchor.handle_out) if anchor.handle_out is not None else None
                transformed_anchors.append(BezierAnchor(pos, hin, hout))
            transformed_subpaths.append(BezierSubpath(transformed_anchors, closed=subpath.closed, operation=subpath.operation))
        transformed_path = BezierPath(transformed_subpaths)

        transformed_layer = MaskLayer(
            description=layer.description,
            visible=layer.visible,
            enabled=layer.enabled,
            vector_path=transformed_path,
            path_feather_pixels=layer.path_feather_pixels,
            color=layer.color,
            id=layer.id,
        )
        for stroke in layer.strokes:
            selection = None
            if stroke.selection is not None:
                if (stroke.selection.dtype != np.uint8 or stroke.selection.ndim != 2
                        or not all(stroke.selection.shape)):
                    raise ValueError("A selection must be a non-empty grayscale array")
                sel_h, sel_w = stroke.selection.shape
                scale_w = sel_w / width
                scale_h = sel_h / height
                new_sel_w = max(1, int(round(new_width * scale_w)))
                new_sel_h = max(1, int(round(new_height * scale_h)))

                padded_sel = np.zeros((new_sel_h, new_sel_w), dtype=np.uint8)
                sel_ox = int(round(offset_x * scale_w))
                sel_oy = int(round(offset_y * scale_h))

                dst_x0 = max(0, sel_ox)
                dst_y0 = max(0, sel_oy)
                dst_x1 = min(new_sel_w, sel_ox + sel_w)
                dst_y1 = min(new_sel_h, sel_oy + sel_h)

                if dst_x1 > dst_x0 and dst_y1 > dst_y0:
                    src_x0 = dst_x0 - sel_ox
                    src_y0 = dst_y0 - sel_oy
                    src_x1 = src_x0 + (dst_x1 - dst_x0)
                    src_y1 = src_y0 + (dst_y1 - dst_y0)
                    padded_sel[dst_y0:dst_y1, dst_x0:dst_x1] = stroke.selection[src_y0:src_y1, src_x0:src_x1]

                padded_sel.setflags(write=False)
                selection = padded_sel

            transformed_stroke = Stroke(
                points=[_transform_pt(pt) for pt in stroke.points],
                radius=stroke.radius * min(width, height) / min(new_width, new_height),
                erase=stroke.erase,
                strength=stroke.strength,
                hardness=stroke.hardness,
                selection=selection,
                undo_group=stroke.undo_group,
            )
            transformed_stroke.cache_id = stroke.cache_id
            transformed_layer.strokes.append(transformed_stroke)
        transformed_layer._bind_stroke_recorder(
            result._record_stroke_added,
            result._selection_group_is_live_for_layer,
        )
        result.layers.append(transformed_layer)
    result.select_layer(session._active_id)
    return result


def crop_edit_session(
    session: EditSession,
    output_image_path: str,
    *,
    left: int,
    top: int,
    right: int,
    bottom: int,
    output_revision: str = "",
) -> EditSession:
    """Crop editable AI mask geometry to ``[left, right) x [top, bottom)``."""
    width, height = session.image_width, session.image_height
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Crop rectangle must lie within the image bounds")
    return resize_canvas_edit_session(
        session,
        output_image_path,
        offset_x=-left,
        offset_y=-top,
        new_width=right - left,
        new_height=bottom - top,
        output_revision=output_revision,
    )

