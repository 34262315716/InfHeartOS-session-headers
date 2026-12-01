"""Bridge between layered image-document state and Photoshop PSD documents.

Pure numpy and worker-safe. Converts _State into PsdDocument and reconstructs
document layers from a decoded PsdDocument.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .document_elements import DocumentElements, _MAX_ELEMENTS, _State
from .pixel_layers import BLEND_MODE_FROM_PSD, PSD_BLEND_KEYS, PixelElement, composite_layers, render_element
from .psd import MAX_PSD_EDGE, PsdDocument, PsdLayer


def state_to_psd(state: _State, width: int, height: int) -> PsdDocument:
    """Convert layered image state to a PsdDocument."""
    if not (1 <= width <= MAX_PSD_EDGE and 1 <= height <= MAX_PSD_EDGE):
        raise ValueError("PSD canvas dimensions must be between 1 and 30000 pixels")

    base = DocumentElements.state_base(state)
    if base.shape[:2] != (height, width):
        raise ValueError("State base does not match requested canvas dimensions")

    psd_layers: list[PsdLayer] = []
    if DocumentElements.state_has_background(state):
        psd_layers.append(PsdLayer(
            name="Background",
            rgba=np.ascontiguousarray(base),
            left=0,
            top=0,
            opacity=1.0,
            visible=state.background_visible,
            blend_mode="norm",
        ))

    for name, pixel in DocumentElements.state_layers(state):
        is_native = (
            pixel.scale == 1.0
            and pixel.vertical_scale == 1.0
            and float(pixel.x).is_integer()
            and float(pixel.y).is_integer()
            and (pixel.rotation_degrees % 360 == 0.0)
            and not pixel.flip_x
            and not pixel.flip_y
        )

        if is_native:
            rgba = np.ascontiguousarray(pixel.pixels)
            left = int(round(pixel.x))
            top = int(round(pixel.y))
            h, w = rgba.shape[:2]
            mask = np.ascontiguousarray(pixel.visibility_mask) if pixel.visibility_mask is not None else None
            mask_rect = (left, top, left + w, top + h) if mask is not None else (0, 0, 0, 0)
            psd_layers.append(PsdLayer(
                name=name,
                rgba=rgba,
                left=left,
                top=top,
                opacity=float(pixel.opacity),
                visible=bool(pixel.visible),
                blend_mode=PSD_BLEND_KEYS[pixel.blend_mode],
                mask=mask,
                mask_rect=mask_rect,
                mask_default=255,
                mask_enabled=bool(pixel.mask_enabled),
            ))
        else:
            rendered = render_element(replace(pixel, visible=True, opacity=1.0), width, height)
            alpha = rendered[..., 3]
            nonzero = np.argwhere(alpha > 0)
            if nonzero.size == 0:
                continue
            (y_min, x_min), (y_max, x_max) = nonzero.min(axis=0), nonzero.max(axis=0) + 1
            cropped_rgba = np.ascontiguousarray(rendered[y_min:y_max, x_min:x_max])
            psd_layers.append(PsdLayer(
                name=name,
                rgba=cropped_rgba,
                left=int(x_min),
                top=int(y_min),
                opacity=float(pixel.opacity),
                visible=bool(pixel.visible),
                blend_mode=PSD_BLEND_KEYS[pixel.blend_mode],
                mask=None,
                mask_rect=(0, 0, 0, 0),
                mask_default=255,
                mask_enabled=True,
            ))

    elements = tuple(pixel for _name, pixel in DocumentElements.state_layers(state))
    composite = composite_layers(base if state.background_visible else np.zeros_like(base), elements)
    warnings = ("groups",) if DocumentElements.state_has_groups(state) else ()

    return PsdDocument(
        width=width,
        height=height,
        layers=tuple(psd_layers),
        composite=composite,
        warnings=warnings,
    )


def _is_opaque_ish(layer: PsdLayer) -> bool:
    if not layer.visible or layer.opacity < 0.99:
        return False
    if layer.mask is not None and layer.mask_enabled:
        if layer.mask.size == 0 or np.mean(layer.mask >= 250) < 0.99:
            return False
    if layer.rgba.size == 0 or np.mean(layer.rgba[..., 3] >= 250) < 0.99:
        return False
    return True


def psd_to_layers(doc: PsdDocument) -> tuple[np.ndarray, list[tuple[str, PixelElement]], tuple[str, ...]]:
    """Convert decoded PsdDocument into base RGBA, PixelElements and warnings."""
    width, height = doc.width, doc.height
    warnings: list[str] = list(doc.warnings)

    if not doc.layers:
        if doc.composite is not None and doc.composite.shape[:2] == (height, width):
            base = np.ascontiguousarray(doc.composite)
        else:
            base = np.zeros((height, width, 4), dtype=np.uint8)
        return base, [], tuple(warnings)

    first = doc.layers[0]
    covers = (
        first.left == 0
        and first.top == 0
        and first.rgba.shape[1] == width
        and first.rgba.shape[0] == height
    )

    if covers and _is_opaque_ish(first):
        base = np.ascontiguousarray(first.rgba)
        layer_candidates = doc.layers[1:]
    else:
        base = np.zeros((height, width, 4), dtype=np.uint8)
        layer_candidates = doc.layers

    elements: list[tuple[str, PixelElement]] = []

    for layer in layer_candidates:
        if layer.blend_mode not in BLEND_MODE_FROM_PSD and "blend" not in warnings:
            warnings.append("blend")

        left, top = layer.left, layer.top
        h, w = layer.rgba.shape[:2]

        x0 = max(0, left)
        y0 = max(0, top)
        x1 = min(width, left + w)
        y1 = min(height, top + h)
        x1 = min(x1, x0 + 8192)
        y1 = min(y1, y0 + 8192)

        if x1 <= x0 or y1 <= y0:
            continue

        src_x0 = x0 - left
        src_y0 = y0 - top
        src_x1 = src_x0 + (x1 - x0)
        src_y1 = src_y0 + (y1 - y0)
        cropped_rgba = np.ascontiguousarray(layer.rgba[src_y0:src_y1, src_x0:src_x1])

        visibility_mask: np.ndarray | None = None
        if layer.mask is not None:
            full_mask = np.full((h, w), layer.mask_default, dtype=np.uint8)
            ml, mt, mr, mb = layer.mask_rect
            inter_left = max(left, ml)
            inter_top = max(top, mt)
            inter_right = min(left + w, mr)
            inter_bottom = min(top + h, mb)
            if inter_right > inter_left and inter_bottom > inter_top:
                dst_y0 = inter_top - top
                dst_y1 = inter_bottom - top
                dst_x0 = inter_left - left
                dst_x1 = inter_right - left
                src_m_y0 = inter_top - mt
                src_m_y1 = inter_bottom - mt
                src_m_x0 = inter_left - ml
                src_m_x1 = inter_right - ml
                full_mask[dst_y0:dst_y1, dst_x0:dst_x1] = layer.mask[src_m_y0:src_m_y1, src_m_x0:src_m_x1]
            visibility_mask = np.ascontiguousarray(full_mask[src_y0:src_y1, src_x0:src_x1])

        element = PixelElement(
            pixels=cropped_rgba,
            x=float(x0),
            y=float(y0),
            visible=bool(layer.visible),
            opacity=float(max(0.0, min(1.0, layer.opacity))),
            visibility_mask=visibility_mask,
            mask_enabled=bool(layer.mask_enabled),
            blend_mode=BLEND_MODE_FROM_PSD.get(layer.blend_mode, "normal"),
        )
        name = layer.name.strip() or f"Layer {len(elements) + 1}"
        elements.append((name, element))

    if len(elements) > _MAX_ELEMENTS:
        elements = elements[:_MAX_ELEMENTS]
        if "too_many_layers" not in warnings:
            warnings.append("too_many_layers")

    return base, elements, tuple(warnings)
