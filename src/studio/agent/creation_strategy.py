"""How the Agent makes objects: generated 3D assets, or built by hand.

The Agent settings choose the creation method. The system message tells the
Agent when to create a whole asset with ``create_3d_assets`` (a generated
reference image turned into a 3D model and placed in the scene) and when to
build with scene tools. This module does not import bpy.
"""

from __future__ import annotations

CREATION_MODES = ("auto", "generate", "manual")
DEFAULT_CREATION_MODE = "auto"
_DIRECT_TEXT_PROMPT = (
    " When the user requests direct text-to-3D, use generate_model in Text mode with the description."
)

_PROMPTS = {
    "auto": (
        "Creation method: when the task needs an object with a specific, recognizable shape (furniture, "
        "characters, creatures, props, plants, vehicles, decorations), create it with create_3d_assets: it "
        "generates a clean reference image, turns it into a 3D model, imports it and places it at the size "
        "you give, several objects per call. Build walls, floors, terrain, simple geometric shapes, layout "
        "and placeholders directly with scene tools. Model by hand instead when the user asks for procedural "
        "or editable modeling, when generation is unavailable, or when its cost would exceed what the user "
        "allowed."
    ),
    "generate": (
        "Creation method: prefer AI generation. Create every object that generation can make with "
        "create_3d_assets, simple ones included; build only layout, floors, walls and terrain directly. "
        "Model by hand when the user asks for it or generation is unavailable."
    ),
    "manual": (
        "Creation method: prefer manual modeling. Build objects with scene tools and Python; use image, "
        "video and 3D generation only when the user explicitly asks for them."
    ),
}


def normalize_creation_mode(value: object) -> str:
    """A known creation method; anything else is the default."""
    return value if isinstance(value, str) and value in CREATION_MODES else DEFAULT_CREATION_MODE


def creation_prompt(mode: str) -> str:
    """The system message for a creation method; "" for an unknown one."""
    prompt = _PROMPTS.get(mode, "")
    return prompt + _DIRECT_TEXT_PROMPT if prompt else ""


__all__ = ["CREATION_MODES", "DEFAULT_CREATION_MODE", "creation_prompt", "normalize_creation_mode"]
