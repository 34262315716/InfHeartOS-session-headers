"""User-facing terminology for the role-centered Agent surfaces."""

from __future__ import annotations

import re

import bpy
from bpy.app.translations import pgettext_iface as iface

from ...i18n import STUDIO_TCTX

# Follow the installed package name, including an extension repository prefix.
_ADDON_ID = __package__.rsplit(".src.", 1)[0]


def _translate(message: str) -> str:
    translated = iface(message, STUDIO_TCTX)
    return iface(message) if translated == message else translated


def configured_role_alias() -> str:
    """Return the optional display alias from Blender Add-on Preferences."""
    try:
        preferences = getattr(bpy.context, "preferences", None)
        addons = getattr(preferences, "addons", None)
        addon = addons.get(_ADDON_ID) if addons is not None else None
        value = getattr(getattr(addon, "preferences", None), "role_alias", "")
    except Exception:
        return ""
    return str(value or "").strip()


def role_term() -> str:
    """Return the localized singular term or the configured alias."""
    return configured_role_alias() or _translate("Role")


def roles_term() -> str:
    """Return the localized collection term or the configured alias."""
    return configured_role_alias() or _translate("Heroes")


def role_display(text: str) -> str:
    """Replace role vocabulary in an already translated UI string.

    The replacement is intentionally limited to display text and never changes
    role IDs or prompt content.
    """
    alias = configured_role_alias()
    if not alias:
        return text
    localized = {
        _translate("Role"),
        _translate("Heroes"),
        _translate("role"),
        _translate("roles"),
    }
    tokens = localized | {
        "Heroes",
        "Hero",
        "heroes",
        "hero",
        "Role",
        "Roles",
        "role",
        "roles",
        "ROLE",
        "ROLES",
        "角色",
    }
    pattern = re.compile(
        "|".join(re.escape(token) for token in sorted(tokens, key=len, reverse=True))
    )
    return pattern.sub(lambda _match: alias, str(text))


__all__ = [
    "configured_role_alias",
    "role_display",
    "role_term",
    "roles_term",
]
