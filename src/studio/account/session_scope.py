"""Non-secret, immutable identity of accepted remote work and cached sessions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from functools import cached_property
import json


@dataclass(frozen=True)
class SessionScope:
    region: str
    deployment: str
    environment: str
    backend_origin: str
    account_id: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> SessionScope | None:
        fields = ("region", "deployment", "environment", "backend_origin", "account_id")
        if not all(isinstance(data.get(key), str) and data[key].strip() for key in fields):
            return None
        if data["region"] not in ("cn", "ov"):
            return None
        return cls(**{key: data[key] for key in fields})

    @cached_property
    def cache_key(self) -> str:
        return sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    @cached_property
    def service_key(self) -> str:
        return service_key(self.region, self.deployment, self.environment, self.backend_origin)


def service_key(region: str, deployment: str, environment: str, backend_origin: str) -> str:
    return sha256(json.dumps([region, deployment, environment, backend_origin.rstrip("/")]).encode()).hexdigest()
