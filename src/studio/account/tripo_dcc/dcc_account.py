"""Durable Tripo account state of this installation: the user's key and its wallet identity.

The API key (``tsk_``) is a long-lived spending credential and the only
identity the adapter recognizes (doc §4.0); the ``client_id`` / ``user_id``
beside it are what ``/balance`` reported when the key was accepted. Everything
lives in one owner-only JSON file under the add-on's user data directory,
written atomically; signing out clears the whole record. Nothing here imports
``bpy``; the account layer supplies the path.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from ....logger import logger

FILE_NAME = "account.json"
# 2: no locally minted account id, no bind timestamp; a record is the key plus its wallet identity.
SCHEMA_VERSION = 2


@dataclass(frozen=True)
class TripoAccountRecord:
    api_key: str = ""
    key_name: str = ""
    region: str = ""
    env: str = ""
    client_id: str = ""
    user_id: int = 0

    @property
    def signed_in(self) -> bool:
        return bool(self.api_key)


def _coerce(data: dict) -> TripoAccountRecord | None:
    """A record for any file that carries a key; schema-1 files still load, their extra fields are ignored."""
    api_key = str(data.get("api_key") or "")
    if not api_key:
        return None
    user = data.get("user_id")
    return TripoAccountRecord(
        api_key=api_key,
        key_name=str(data.get("key_name") or ""),
        region=str(data.get("region") or ""),
        env=str(data.get("env") or ""),
        client_id=str(data.get("client_id") or ""),
        user_id=int(user) if isinstance(user, int) and not isinstance(user, bool) else 0,
    )


class TripoAccountStore:
    """Owner-only JSON file holding one :class:`TripoAccountRecord`."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> TripoAccountRecord | None:
        """The stored record, or ``None`` when absent, keyless or unreadable (logged, not raised)."""
        try:
            raw = self._path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as exc:
            logger.warning("[TripoDCC] cannot read %s: %s", self._path, exc)
            return None
        try:
            data = json.loads(raw)
        except ValueError as exc:
            logger.warning("[TripoDCC] ignoring corrupt %s: %s", self._path, exc)
            return None
        return _coerce(data) if isinstance(data, dict) else None

    def save(self, record: TripoAccountRecord) -> None:
        """Write atomically with owner-only permissions."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema": SCHEMA_VERSION, **asdict(record)}
        temporary = self._path.with_name(f".{self._path.name}.{os.getpid()}.tmp")
        with open(temporary, "w", encoding="utf-8", opener=_owner_only_opener) as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(temporary, self._path)
        try:
            os.chmod(self._path, 0o600)
        except OSError:  # e.g. FAT volumes; the opener already restricted the temp file where possible
            pass

    def sign_out(self) -> None:
        """Overwrite the file with an empty record so no key remains on disk."""
        self.save(TripoAccountRecord())


def _owner_only_opener(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


__all__ = ["FILE_NAME", "SCHEMA_VERSION", "TripoAccountRecord", "TripoAccountStore"]
