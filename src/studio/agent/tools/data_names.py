"""Standard names for new data while the Agent's own edits run.

With interface translation on, Blender also translates the names of new data
(Preferences > Interface > Translation > New Data, on by default): in Chinese a
new material's nodes are named "原理化 BSDF" and "材质输出", so code that looks
them up as "Principled BSDF" or "Material Output" fails. The Agent's Python and
structured scene changes run with that option off and restore it afterwards,
together with the preferences' unsaved flag. Main thread only; this module does
not import bpy.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bpy.types import Preferences


@contextmanager
def standard_data_names(preferences: Preferences) -> Iterator[None]:
    """New data created inside the block gets Blender's standard English names."""
    view = preferences.view
    translated = bool(view.use_translate_new_dataname)
    dirty = bool(preferences.is_dirty)
    if translated:
        view.use_translate_new_dataname = False
    try:
        yield
    finally:
        if translated:
            view.use_translate_new_dataname = True
            preferences.is_dirty = dirty


__all__ = ["standard_data_names"]
