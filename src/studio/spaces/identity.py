"""Persistent IDs with live ownership, including Blender's copy-on-duplicate IDs."""
from __future__ import annotations

from uuid import UUID, uuid4


SCENE_ID_PROP = "bas_space_uuid"
OBJECT_ID_PROP = "bas_space_object_uuid"
MATERIAL_ID_PROP = "bas_local_reference_material_uuid"
PORTAL_PROP = "bas_space_portal_target"
COVER_PROP = "bas_space_cover_image"
VIEW_PROP = "bas_space_view"


def editable(item):
    return getattr(item, "library", None) is None or bool(getattr(item, "override_library", None))


def identity(item, prop):
    try:
        value = item.get(prop, "")
        return str(UUID(value)) if isinstance(value, str) and value else ""
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        return ""


def _owner(item):
    # session_uid survives undo when supported, unlike an RNA proxy address.
    uid = getattr(item, "session_uid", 0)
    return ("session", int(uid)) if uid else ("pointer", int(item.as_pointer()))


class IdentityIndex:
    """One index shared by hosts, never retain RNA objects across undo/load.

    An observed owner's UUID is reserved even after deletion. A duplicate
    retaining that property cannot impersonate the deleted portal target.
    File load resets ownership. Undo preserves session owners because it can
    restore a duplicate's copied UUID before the timer repaired that copy.
    """

    def __init__(self):
        self._owners = {}

    def clear(self):
        self._owners.clear()

    def reset_for_undo(self):
        """Keep stable session ownership, never carry RNA addresses over undo."""
        self._owners = {key: owner for key, owner in self._owners.items()
                        if owner[0] == "session"}

    def ensure(self, items, prop):
        values = tuple(items)
        result = {}
        for item in values:
            value = identity(item, prop)
            owner = _owner(item)
            key = (prop, value)
            claimant = self._owners.get(key)
            if not value or (claimant is not None and claimant != owner) or value in result:
                if not editable(item):
                    continue
                value = str(uuid4())
                item[prop] = value
                key = (prop, value)
            elif item.get(prop) != value and editable(item):
                item[prop] = value
            self._owners[key] = owner
            result[value] = item
        return result


IDENTITIES = IdentityIndex()
