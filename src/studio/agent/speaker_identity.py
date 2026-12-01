"""Local speaker snapshots; never included in provider conversation messages."""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from uuid import uuid4


DEFAULT_AVATAR = "illustrations/agent/avatar"
DEFAULT_USER_AVATAR = "user_status/avatar"
GUEST_AVATAR = "user_status/guest"
_TEXT_FIELDS = ("name", "avatar", "role_id", "role_state_id", "agent_name", "description",
                "kind", "profile_key", "avatar_fallback", "recipient_name", "recipient_state_id",
                "collaboration_phase", "speech_kind", "speech_origin", "speech_purpose")
_TRANSLATION_FIELDS = ("name_translations", "description_translations")
_ICON_KEY = re.compile(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)+\Z")
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
_MAX_AVATAR_BYTES = 16 * 1024 * 1024


def normalize_speaker(value: object) -> dict:
    """Copy the supported local fields, tolerating older or malformed records."""
    if not isinstance(value, dict) or not value:
        return {}
    result = {key: value[key] for key in _TEXT_FIELDS if isinstance(value.get(key), str)}
    revision = value.get("revision")
    if isinstance(revision, int) and not isinstance(revision, bool) and revision >= 0:
        result["revision"] = revision
    for key in _TRANSLATION_FIELDS:
        translations = value.get(key)
        if isinstance(translations, dict):
            result[key] = {locale: text for locale, text in translations.items()
                           if isinstance(locale, str) and isinstance(text, str)}
    return result


def _locale(value: str) -> str:
    lowered = str(value or "").lower().replace("-", "_")
    return "zh_HANS" if lowered.startswith("zh") else "en_US" if lowered.startswith("en") else str(value or "en_US")


def _display(snapshot: dict, field: str, locale: str, default: str) -> str:
    value = normalize_speaker(snapshot)
    translations = value.get(field + "_translations", {})
    return (translations.get(_locale(locale)) or translations.get("en_US")
            or value.get(field) or default)


def display_speaker_name(snapshot: dict, locale: str = "en_US") -> str:
    default = "You" if isinstance(snapshot, dict) and snapshot.get("kind") == "user" else "Assistant"
    return _display(snapshot, "name", locale, default)


def default_speaker_avatar(snapshot: dict, *, user: bool = False) -> str:
    """User portraits must never fall back to the assistant's identity."""
    if user or snapshot.get("kind") == "user":
        if snapshot.get("avatar_fallback") == GUEST_AVATAR or snapshot.get("avatar") == GUEST_AVATAR:
            return GUEST_AVATAR
        return DEFAULT_USER_AVATAR
    return DEFAULT_AVATAR


def display_speaker_description(snapshot: dict, locale: str = "en_US") -> str:
    return _display(snapshot, "description", locale, "")


def _translations(role: object, field: str) -> dict[str, str]:
    values = getattr(role, "translations", {})
    if not isinstance(values, dict):
        return {}
    return {_locale(locale): fields[field] for locale, fields in values.items()
            if isinstance(fields, dict) and isinstance(fields.get(field), str) and fields[field]}


def _avatar_candidate(config: object, value: str) -> str:
    if not value:
        return ""
    try:
        resolved = config.resolve_agent_thumbnail(value)
        if isinstance(resolved, str) and resolved:
            return resolved
    except (AttributeError, OSError, ValueError):
        pass
    return value if _ICON_KEY.fullmatch(value) else ""


def resolve_current_speaker(session: object, config: object, role_system: object | None = None) -> dict:
    """Read current local definitions outside drawing; children use their own agent."""
    agent_name = str(getattr(session, "agent_name", "") or "default")
    definition = None
    try:
        definition = config.resolve_agent_definition(agent_name, require_enabled=False)
    except (AttributeError, ValueError):
        pass
    role_id = str(getattr(session, "role_id", "") or "")
    state_id = str(getattr(session, "role_state_id", "") or "")
    role = state = None
    if role_system is not None and role_id:
        role = role_system.registry.find_role(role_id)
        if role is not None and state_id:
            try:
                state = role_system.store.load_role_state(state_id)
            except (OSError, ValueError):
                state = None
            if state is not None and state.role_id != role.id:
                state = None
    nickname = str(getattr(state, "display_name", "") or "")
    fallback_name = agent_name if agent_name != "default" else "Assistant"
    name = nickname or str(getattr(role, "name", "") or getattr(definition, "name", "") or fallback_name)
    avatar = ""
    for candidate in (getattr(role, "icon", ""), getattr(definition, "thumbnail", ""), getattr(definition, "icon", "")):
        avatar = _avatar_candidate(config, str(candidate or ""))
        if avatar:
            break
    return {
        "name": name, "avatar": avatar or DEFAULT_AVATAR,
        "role_id": role.id if role is not None else "",
        "role_state_id": state.id if state is not None else "",
        "agent_name": agent_name,
        "name_translations": _translations(role, "name") if role is not None and not nickname else {},
        "description": str(getattr(role, "description", "") or getattr(definition, "description", "") or ""),
        "description_translations": _translations(role, "description") if role is not None else {},
    }


def freeze_speaker_identity(snapshot: dict, directory: Path) -> dict:
    """Freeze file avatars inside the existing session asset lifetime."""
    frozen = normalize_speaker(snapshot)
    avatar = frozen.get("avatar", "")
    if _ICON_KEY.fullmatch(avatar):
        return frozen
    frozen["avatar"] = default_speaker_avatar(frozen)
    temporary = None
    try:
        source = Path(avatar)
        if source.suffix.lower() not in _IMAGE_SUFFIXES or not source.is_file():
            return frozen
        with source.open("rb") as reader:
            content = reader.read(_MAX_AVATAR_BYTES + 1)
        if not content or len(content) > _MAX_AVATAR_BYTES:
            return frozen
        digest = hashlib.sha256(content).hexdigest()
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / (digest + source.suffix.lower())
        if target.is_file():
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                return frozen
        else:
            temporary = directory / ("." + uuid4().hex + ".partial")
            with temporary.open("xb") as writer:
                writer.write(content)
                writer.flush()
                os.fsync(writer.fileno())
            temporary.replace(target)
        frozen["avatar"] = str(target)
    except (OSError, ValueError):
        pass  # An unavailable custom portrait must never stop a conversation.
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
    return frozen
