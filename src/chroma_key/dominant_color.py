from __future__ import annotations

import colorsys
from array import array

import bpy


def estimate_dominant_key_color_rgb(
        image: bpy.types.Image,
        *,
        max_side: int = 256,
        hue_bins: int = 48,
) -> tuple[float, float, float]:
    """Pick a key color from the image by weighted hue-bin voting (saturated areas count more)."""
    if image is None:
        return (0.0, 1.0, 0.0)
    try:
        w, h = int(image.size[0]), int(image.size[1])
    except Exception:
        return (0.0, 1.0, 0.0)
    if w < 1 or h < 1:
        return (0.0, 1.0, 0.0)

    work = image
    remove_work = False
    try:
        if max(w, h) > max_side:
            work = image.copy()
            remove_work = True
            if w >= h:
                nw, nh = max_side, max(1, int(round(h * max_side / w)))
            else:
                nh, nw = max_side, max(1, int(round(w * max_side / h)))
            work.scale(nw, nh)
        if not getattr(work, "has_data", True):
            try:
                work.reload()
            except Exception:
                pass
        w2, h2 = int(work.size[0]), int(work.size[1])
        nfloat = w2 * h2 * 4
        buf = array("f", [0.0]) * nfloat
        work.pixels.foreach_get(buf)
    except Exception:
        if remove_work:
            try:
                bpy.data.images.remove(work)
            except Exception:
                pass
        return (0.0, 1.0, 0.0)

    sums = [(0.0, 0.0, 0.0, 0.0) for _ in range(hue_bins)]
    step = max(1, int((w2 * h2 / 12000) ** 0.5))
    for y in range(0, h2, step):
        row = y * w2 * 4
        for x in range(0, w2, step):
            i = row + x * 4
            r, g, b, a = buf[i], buf[i + 1], buf[i + 2], buf[i + 3]
            if a < 0.08:
                continue
            hsv = colorsys.rgb_to_hsv(max(0.0, min(1.0, r)), max(0.0, min(1.0, g)), max(0.0, min(1.0, b)))
            hue, sat, val = hsv
            if sat < 0.06 and val < 0.12:
                continue
            wgt = (sat * sat) * (val + 0.08) * a
            if wgt <= 0.0:
                continue
            ib = int(hue * hue_bins) % hue_bins
            sr, sg, sb, sw = sums[ib]
            sums[ib] = (sr + r * wgt, sg + g * wgt, sb + b * wgt, sw + wgt)

    best = max(sums, key=lambda t: t[3])
    if best[3] < 1e-8:
        out = (0.5, 0.5, 0.5)
    else:
        out = (best[0] / best[3], best[1] / best[3], best[2] / best[3])
    if remove_work:
        try:
            bpy.data.images.remove(work)
        except Exception:
            pass
    return (max(0.0, min(1.0, out[0])), max(0.0, min(1.0, out[1])), max(0.0, min(1.0, out[2])))


def apply_dominant_key_color_from_image(scene: bpy.types.Scene, image: bpy.types.Image) -> None:
    try:
        props = scene.bas_chroma_key_props
    except Exception:
        return
    try:
        props.key_color = estimate_dominant_key_color_rgb(image)
    except Exception:
        pass
