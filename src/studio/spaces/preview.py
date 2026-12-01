"""Explicit, bounded viewport covers; no UI overlays or scene render changes."""
from __future__ import annotations

from threading import current_thread, main_thread

import bpy
import gpu


def capture_space_cover(context):
    """Return a packed image owned by the caller, from a live View3D host."""
    if current_thread() is not main_thread():
        raise RuntimeError("Space covers must be captured on Blender's main thread")
    region = getattr(context, "region", None)
    space = getattr(context, "space_data", None)
    view = getattr(context, "region_data", None) or getattr(space, "region_3d", None)
    if (bpy.app.background or region is None or space is None or view is None
            or getattr(space, "type", "") != "VIEW_3D"):
        raise RuntimeError("A visible 3D viewport is required for a space cover")
    scale = 512.0 / max(1, region.width, region.height)
    width, height = max(1, round(region.width * scale)), max(1, round(region.height * scale))
    offscreen = gpu.types.GPUOffScreen(width, height)
    image = None
    overlays = space.overlay.show_overlays
    try:
        space.overlay.show_overlays = False
        with offscreen.bind():
            offscreen.draw_view3d(
                context.scene, context.view_layer, space, region,
                view.view_matrix, view.window_matrix,
                do_color_management=True,
            )
            pixels = gpu.state.active_framebuffer_get().read_color(0, 0, width, height, 4, 0, 'FLOAT')
            pixels.dimensions = width * height * 4
        image = bpy.data.images.new("InfHeartOS - " + context.scene.name, width, height, alpha=True)
        # The viewport has already applied its display transform. Preserve those
        # values when Blender exposes the image as a UI GPU texture.
        image.colorspace_settings.name = "Non-Color"
        image.pixels.foreach_set(pixels)
        image.update()
        image.pack()
        image["bas_space_generated_cover"] = True
        return image
    except Exception:
        if image is not None and image.users == 0:
            bpy.data.images.remove(image)
        raise
    finally:
        space.overlay.show_overlays = overlays
        offscreen.free()
