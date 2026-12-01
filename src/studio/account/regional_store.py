"""Atomic region/deployment session storage with conservative legacy migration."""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
from threading import RLock
from uuid import uuid4

from .session_scope import SessionScope
from .tripo_dcc.dcc_account import TripoAccountRecord, _coerce
from ..config.service_profiles import service_profile
from ...logger import logger


class RegionalAccountStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = RLock()

    def _read(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return {}
            sessions = data.get("sessions", {})
            data["sessions"] = {key: value for key, value in sessions.items() if isinstance(value, dict)} if isinstance(sessions, dict) else {}
            return data
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            logger.warning("[Account] cannot read regional session store")
            return {}

    def is_legacy_installation(self, existing_hint: bool) -> bool:
        data = self._read()
        if data.get("schema") == 3:
            return False
        return existing_hint or self.path.exists()

    def migrate(self, backend_origin: str) -> None:
        """Replace an old single record atomically; it always belongs to CN."""
        with self._lock:
            data = self._read()
            if data.get("schema") == 3:
                return
            record = _coerce(data)
            sessions = {}
            if record is not None:
                profile = service_profile("cn", record.env if record.env in ("production", "staging") else "production")
                scope = SessionScope("cn", profile.deployment, profile.environment, backend_origin,
                                     f"tripo:{record.user_id}" if record.user_id else "")
                sessions[scope.service_key] = {"scope": scope.to_dict(), "record": asdict(record)}
                if record.user_id:
                    legacy_exchange = self.path.with_name("pending_exchange.json")
                    owned_exchange = self.path.with_name(f"pending_exchange_{scope.cache_key}.json")
                    if legacy_exchange.exists() and not owned_exchange.exists():
                        legacy_exchange.replace(owned_exchange)
            self._write({"schema": 3, "sessions": sessions})

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{uuid4().hex}.tmp")
        try:
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def load(self, key: str) -> TripoAccountRecord | None:
        with self._lock:
            entry = self._read().get("sessions", {}).get(key, {})
            record = entry.get("record", {})
            return _coerce(record) if isinstance(record, dict) else None

    def scope(self, key: str) -> SessionScope | None:
        with self._lock:
            entry = self._read().get("sessions", {}).get(key, {})
            scope = entry.get("scope", {})
            return SessionScope.from_dict(scope) if isinstance(scope, dict) else None

    def save(self, scope: SessionScope, record: TripoAccountRecord) -> None:
        with self._lock:
            data = self._read()
            data["schema"] = 3
            data.setdefault("sessions", {})[scope.service_key] = {"scope": scope.to_dict(), "record": asdict(record)}
            self._write(data)

    def remove(self, key: str) -> None:
        with self._lock:
            data = self._read()
            data.setdefault("sessions", {}).pop(key, None)
            self._write(data)


class ScopedAccountStore:
    """The legacy load/save facade bound permanently to one service deployment."""
    def __init__(self, store: RegionalAccountStore, scope: SessionScope) -> None:
        self.store = store
        self.owner = scope

    def load(self) -> TripoAccountRecord | None:
        return self.store.load(self.owner.service_key)

    def save(self, record: TripoAccountRecord) -> None:
        owner = SessionScope(self.owner.region, self.owner.deployment, self.owner.environment,
                             self.owner.backend_origin, f"tripo:{record.user_id}" if record.user_id else self.owner.account_id)
        self.store.save(owner, record)

    def sign_out(self) -> None:
        self.store.remove(self.owner.service_key)
