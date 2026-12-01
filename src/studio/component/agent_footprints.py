"""What a footprint says: the island's "Recent footprints" rows and the chip of a replayed one.

A footprint is a finished look, read, edit or view move on the presence bus
(``agent/visibility/presence.py``). The activity island lists the newest and
offers "See again" (the viewport frames it once more, see
``agent_presence.AgentPresence``) or "Restore view" for a view move.
"""
from __future__ import annotations

from ..agent.visibility.actions import editor_label
from ..agent.visibility.presence import Footprint
from ...i18n import _T
from ...i18n.translations.agent_guide import CONTEXT as GUIDE_TCTX


# Icons and action-color tokens (gui/agent_marks.ACTION_COLORS) of what a footprint or activity frame did.
ACTION_ICONS = {"observe": "material_symbols/visibility", "screen": "material_symbols/visibility",
                "inspect": "material_symbols/view_in_ar", "edit": "material_symbols/edit",
                "organize": "material_symbols/my_location"}
ACTION_TOKENS = {"observe": "see", "screen": "see", "inspect": "read", "edit": "edit", "organize": "see"}


def footprint_text(footprint: Footprint) -> str:
    """What a footprint did, as its island row and its replayed chip say it."""
    names = footprint.objects
    if footprint.kind == "observe":
        where = _T(editor_label(footprint.area_type)) if footprint.area_type else _T("the whole window")
        return _T("Looked at {area}", GUIDE_TCTX).format(area=where)
    if footprint.kind == "organize":
        return (_T("Moved the view to “{name}”", GUIDE_TCTX).format(name=names[0]) if names
                else _T("Changed the view", GUIDE_TCTX))
    if footprint.kind == "inspect":
        return (_T("Read “{name}”", GUIDE_TCTX).format(name=names[0]) if len(names) == 1
                else _T("Read {count} objects", GUIDE_TCTX).format(count=len(names)))
    return (_T("Edited “{name}”", GUIDE_TCTX).format(name=names[0]) if len(names) == 1
            else _T("Edited {count} objects", GUIDE_TCTX).format(count=len(names)))


def footprint_age(seconds: float) -> str:
    """How long ago, in the island's few words."""
    if seconds < 5.:
        return _T("Just now", GUIDE_TCTX)
    if seconds < 60.:
        return _T("{seconds} s ago", GUIDE_TCTX).format(seconds=int(seconds))
    return _T("{minutes} min ago", GUIDE_TCTX).format(minutes=int(seconds // 60))


__all__ = ["ACTION_ICONS", "ACTION_TOKENS", "footprint_age", "footprint_text"]
