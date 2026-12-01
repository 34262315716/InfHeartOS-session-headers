"""从剪切板获取图片"""
import os
import platform

import bpy

from ..logger import logger
from .clipboard import read_clipboard, save_clipboard_image


def _clipboard_image_via_native(save_dir: str) -> bpy.types.Image | None:
    """Read the clipboard with the add-on's own platform reader, no Image Editor needed."""
    try:
        path = save_clipboard_image(read_clipboard(), save_dir)
    except OSError:
        logger.exception("Cannot save the clipboard image")
        return None
    if path is None:
        return None
    try:
        return bpy.data.images.load(path, check_existing=False)
    except RuntimeError:
        logger.exception("Cannot load the clipboard image %s", path)
        return None


def _clipboard_image_via_builtin():
    """
    Try to use Blender's built-in bpy.ops.image.clipboard_paste().
    Returns the newly created bpy.types.Image or None.
    """
    before = set(bpy.data.images.keys())
    try:
        result = bpy.ops.image.clipboard_paste()
        if 'FINISHED' in result:
            after = set(bpy.data.images.keys())
            new_keys = after - before
            if new_keys:
                return bpy.data.images[next(iter(new_keys))]
    except Exception:
        pass
    return None


def _clipboard_image_via_pil(save_dir):
    """
    Fallback: use PIL/Pillow ImageGrab to read the clipboard image,
    save it to disk, then load it into Blender.
    Returns the newly created bpy.types.Image or None.
    """
    try:
        from PIL import ImageGrab, Image
    except ImportError:
        return None

    try:
        img_pil = ImageGrab.grabclipboard()
    except Exception:
        img_pil = None

    if img_pil is None:
        return None

    # On Linux, ImageGrab.grabclipboard() may return a list of file paths
    if isinstance(img_pil, list):
        for path in img_pil:
            if os.path.isfile(path):
                try:
                    img_pil = Image.open(path)
                    break
                except Exception:
                    continue
        if isinstance(img_pil, list):
            return None

    if not hasattr(img_pil, 'save'):
        return None

    # Generate a unique filename
    import time
    ts = time.strftime("%Y%m%d_%H%M%S")
    filename = f"clipboard_{ts}.png"
    filepath = os.path.join(save_dir, filename)

    # Ensure RGBA for proper alpha support
    if img_pil.mode != 'RGBA':
        img_pil = img_pil.convert('RGBA')

    img_pil.save(filepath, 'PNG')

    # Load into Blender
    blender_img = bpy.data.images.load(filepath)
    blender_img.name = f"Clipboard_{ts}"
    return blender_img


def _clipboard_image_via_xclip(save_dir):
    """
    Linux-specific fallback using xclip or xsel command line tools.
    Returns the newly created bpy.types.Image or None.
    """
    if platform.system() != 'Linux':
        return None

    import subprocess
    import time

    ts = time.strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(save_dir, f"clipboard_{ts}.png")

    # Try xclip
    for cmd in [
        ['xclip', '-selection', 'clipboard', '-t', 'image/png', '-o'],
        ['xsel', '--clipboard', '--output'],
    ]:
        try:
            result = subprocess.run(cmd, capture_output=True, timeout=5)
            if result.returncode == 0 and result.stdout:
                with open(filepath, 'wb') as f:
                    f.write(result.stdout)
                blender_img = bpy.data.images.load(filepath)
                blender_img.name = f"Clipboard_{ts}"
                return blender_img
        except (subprocess.TimeoutExpired, FileNotFoundError, Exception):
            continue

    return None


def new_window_pastd_image():
    """
    直接新建窗口并设为 Image Editor
    TODO 弹出窗口会闪一下,有点影响体验
    """
    context = bpy.context.copy()

    bpy.ops.wm.window_new()
    ctx = bpy.context
    wm = ctx.window_manager
    win = wm.windows[-1]
    screen = win.screen
    area = screen.areas[0]
    area.type = "IMAGE_EDITOR"
    space = area.spaces.active
    region = next(
        (r for r in area.regions if r.type == "WINDOW"),
        area.regions[0] if area.regions else None,
    )

    if not region:
        logger.warning("Paste image: no valid Image Editor region")
        return None
    old_images = set(bpy.data.images.keys())
    try:
        context["window"] = win
        context["screen"] = screen
        context["area"] = area
        context["region"] = region
        context["space"] = space
        with bpy.context.temp_override(**context):
            result = bpy.ops.image.clipboard_paste()
        if result != {"FINISHED"}:
            logger.warning("Paste image failed: %s", result)
        elif 'FINISHED' in result:
            after = set(bpy.data.images.keys())
            new_keys = after - old_images
            if new_keys:
                return bpy.data.images[next(iter(new_keys))]
    except Exception as e:
        logger.error(e)
    finally:
        # 关闭新建的 Image Editor 窗口
        with bpy.context.temp_override(window=win):
            bpy.ops.wm.window_close()
    return None


def get_clipboard_image(save_dir: str) -> bpy.types.Image | None:
    """
    Attempt to retrieve a clipboard image using multiple strategies.
    Returns a bpy.types.Image or None.
    """
    # Strategy 1: native platform reader (no editor window, so nothing flashes)
    img = _clipboard_image_via_native(save_dir)
    if img is not None:
        return img

    # Strategy 2: Blender built-in (only succeeds when the context is an Image Editor)
    img = _clipboard_image_via_builtin()
    if img is not None:
        return img

    # Strategy 3: PIL/Pillow (cross-platform, requires Pillow)
    img = _clipboard_image_via_pil(save_dir)
    if img is not None:
        return img

    # Strategy 4: Linux xclip/xsel
    img = _clipboard_image_via_xclip(save_dir)
    if img is not None:
        return img

    return new_window_pastd_image()  # 保底用弹出窗口来粘贴
