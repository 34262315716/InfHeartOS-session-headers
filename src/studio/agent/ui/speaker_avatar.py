"""A broken custom portrait must not interrupt the conversation draw callback."""
from __future__ import annotations

from ..speaker_identity import DEFAULT_AVATAR
from ...gui.avatar_texture import avatar_texture


def speaker_texture(avatar: str, *, fallback: str = DEFAULT_AVATAR) -> int:
    """Keep the existing conversation API over the shared portrait renderer."""
    return avatar_texture(avatar, fallback=fallback)
