"""Immutable composer send intent, separate from the user's next editable draft."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from uuid import uuid4

from .attachment_inputs import CapturePlaceholder, PendingAttachment


_EVIDENCE_FIELDS = frozenset({"context_path", "preview_path", "evidence_path", "source_snapshot_path"})


@dataclass
class FrozenSend:
    session_id: str
    text: str
    items: tuple[PendingAttachment | CapturePlaceholder, ...]
    labels: dict[str, str]
    id: str = field(default_factory=lambda: uuid4().hex)
    state: str = "waiting"
    reason: str = ""
    resolved: dict[str, PendingAttachment] = field(default_factory=dict)
    queue_mode: str = ""

    @classmethod
    def freeze(cls, session_id: str, text: str,
               items: tuple[PendingAttachment | CapturePlaceholder, ...], labels: dict[str, str],
               *, queue_mode: str = "") -> FrozenSend:
        return cls(session_id, text, deepcopy(items), dict(labels), queue_mode=queue_mode)

    def complete(self, value: PendingAttachment) -> bool:
        frozen = next((item for item in self.items if item.id == value.id), None)
        if not isinstance(frozen, CapturePlaceholder) or self.state not in {"waiting", "cancelled", "failed"}:
            return False
        # Selection/label semantics are captured at Send. Preparation can fill
        # missing source facts and evidence, never import a later interpretation.
        metadata = deepcopy(value.local_reference)
        metadata.pop("semantic", None)
        metadata.pop("target_candidate", None)
        metadata.pop("selected_candidate_id", None)
        frozen_metadata = deepcopy(frozen.local_reference)
        if frozen_metadata.pop("capture_pending_source", False):
            frozen_metadata = {key: field for key, field in frozen_metadata.items()
                               if key in {"id", "label", "label_origin", "label_base", "label_index"}}
        metadata.update(frozen_metadata)
        metadata.update({key: value.local_reference[key] for key in _EVIDENCE_FIELDS if key in value.local_reference})
        self.resolved[value.id] = replace(value, local_reference=metadata)
        return True

    @property
    def ready(self) -> bool:
        return all(isinstance(item, PendingAttachment) or item.id in self.resolved for item in self.items)

    def attachments(self) -> tuple[PendingAttachment, ...]:
        if not self.ready:
            raise ValueError("Local reference evidence is still being prepared")
        return tuple(item if isinstance(item, PendingAttachment) else self.resolved[item.id] for item in self.items)

    def cancel(self, reason: str = "") -> None:
        if self.state != "sent":
            self.state, self.reason = "cancelled", reason

    def to_dict(self) -> dict:
        return {"id": self.id, "session_id": self.session_id, "text": self.text,
                "labels": dict(self.labels), "state": self.state, "reason": self.reason, "queue_mode": self.queue_mode,
                "items": [dict(asdict(self.resolved.get(item.id, item)),
                               capture=isinstance(self.resolved.get(item.id, item), CapturePlaceholder)) for item in self.items]}

    @classmethod
    def from_dict(cls, value: dict, session_id: str) -> FrozenSend | None:
        if not isinstance(value, dict) or value.get("session_id") != session_id or not isinstance(value.get("items"), list):
            return None
        items = []
        try:
            for entry in value["items"]:
                data = dict(entry)
                capture = data.pop("capture", False)
                data["reference_aliases"] = tuple(data.get("reference_aliases", ()))
                if capture:
                    data.update(state="failed", reason="Preparation was interrupted. Sample this location again.")
                    items.append(CapturePlaceholder(**data))
                else:
                    data["group_members"] = tuple(PendingAttachment(**member) for member in data.get("group_members", ()))
                    items.append(PendingAttachment(**data))
            queue_mode = value.get("queue_mode", "")
            result = cls.freeze(session_id, str(value.get("text", "")), tuple(items), dict(value.get("labels", {})),
                                queue_mode=queue_mode if queue_mode in {"steer", "followup"} else "")
            result.id = str(value.get("id") or result.id)
            result.cancel("Recovered draft: review before sending")
            return result
        except (TypeError, ValueError, KeyError):
            return None
