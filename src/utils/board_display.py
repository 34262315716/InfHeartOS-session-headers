"""Board display setup for main-thread actions, never for ImGui draw callbacks."""
from .color_calibration import color_calibration


BOARD_DISPLAY_VERSION = 1
BOARD_DISPLAY_MARKER = "_infheartos_board_display_calibration"


def board_display_matches(scene) -> bool:
    view = scene.view_settings
    return (scene.display_settings.display_device == "sRGB"
            and view.view_transform == "Standard" and view.look == "None"
            and abs(view.exposure) < 1e-6 and abs(view.gamma - 1.0) < 1e-6)


def ensure_board_display(scene) -> bool:
    """Calibrate each scene once; later manual display changes remain untouched.

    Only Scene display/view settings are changed. Materials, image color spaces
    and source files are never rewritten by display calibration.
    """
    if scene is None or int(scene.get(BOARD_DISPLAY_MARKER, 0) or 0) >= BOARD_DISPLAY_VERSION:
        return False
    color_calibration(scene)
    if not board_display_matches(scene):
        raise RuntimeError("Board display calibration did not apply")
    scene[BOARD_DISPLAY_MARKER] = BOARD_DISPLAY_VERSION
    return True


def ensure_board_preview(context, *, preserve_shading_type: bool = False) -> bool:
    """Prepare a board preview without unexpectedly changing the viewport mode.

    Canvas selection keeps the historical material-preview behavior by using
    the default. Board-mode entry passes ``preserve_shading_type=True`` so the
    mode button can calibrate the board without taking over the user's
    Solid/Wireframe/Material/Rendered choice.
    """
    shading = getattr(getattr(context, "space_data", None), "shading", None)
    changed = False
    if shading is not None:
        if not preserve_shading_type and shading.type not in {"MATERIAL", "RENDERED"}:
            shading.type = "MATERIAL"
            changed = True
        if shading.color_type != "TEXTURE":
            shading.color_type = "TEXTURE"
            changed = True
    return ensure_board_display(getattr(context, "scene", None)) or changed
