"""Card-owned Agent consent. Metered runs never pretend to have a fixed quote."""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import json
from typing import Callable

from .spending import SpendingPolicy, ACCOUNT_CHANGED


def _attachment_key(item):
    if isinstance(item, (str, bytes, Path)):
        return (str(item), "", "", -1, -1.0, "", "", (), ())
    get = item.get if isinstance(item, dict) else lambda key, default="": getattr(item, key, default)
    return (str(get("path", "")), str(get("name", "")), str(get("preview_path", "")),
            get("video_frame", -1), get("video_time", -1.0), str(get("model_structure", "")),
            str(get("sha256", "")), tuple(str(value) for value in get("reference_aliases", ())),
            tuple(_attachment_key(value) for value in get("group_members", ())))


def _attachment_stats(keys):
    """Only called by queued TIMER work, never by a draw-time send guard."""
    paths = set()
    def collect(values):
        for value in values:
            paths.update(path for path in (value[0], value[2]) if path)
            collect(value[8])
    collect(keys)
    values = []
    for path in sorted(paths):
        try:
            stat = Path(path).stat()
        except OSError as error:
            raise ValueError("An attachment file is unavailable. Remove or replace it before sending.") from error
        values.append((path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_mode))
    return tuple(values)


@dataclass(frozen=True)
class AgentCharge:
    action_id: str
    session_id: str
    fingerprint: tuple
    policy: object
    resume: object
    draft: bool
    title: str
    file_signature: tuple = ()
    model_key: str = ""
    model_binding: str = ""
    validate: Callable[[], str] | None = None


class CardAgentSpending:
    def _init_agent_spending(self):
        self._agent_policies = {}
        self._agent_charges = {}
        self._agent_approved = {}
        self._agent_intents = {}
        self._agent_charge_ui = None

    def _agent_spending_service(self):
        return getattr(getattr(self.app, "action_cards", None), "service", None)

    def _agent_account_key(self):
        service = self._agent_spending_service()
        return service.spending_account_key() if service and hasattr(service, "spending_account_key") else None

    def remember_agent_policy(self, action_id, *, policy=None):
        if action_id not in self._agent_policies:
            service = self._agent_spending_service()
            self._agent_policies[action_id] = policy or (service.capture_spending_policy() if service and
                hasattr(service, "capture_spending_policy") else SpendingPolicy(account_key=self._agent_account_key()))
        return self._agent_policies[action_id]

    def _agent_charge_fingerprint(self, session, text, attachments, *, model_key="", model_binding=""):
        config = self.app.agent_panel.service.config
        key = model_key or getattr(session, "model_key", "") or getattr(config, "default_model_key", "")
        resolve = getattr(config, "resolve_model", None)
        model = resolve(key) if resolve else None
        # Detect credential/model replacement without storing or displaying a key.
        credential = sha256(str(getattr(model, "api_key", "")).encode()).hexdigest()
        binding = sha256(json.dumps(vars(model), sort_keys=True, ensure_ascii=False).encode()).hexdigest() if model_binding and model is not None else ""
        return (session.id, key, getattr(model, "provider", ""), getattr(model, "base_url", ""),
                credential, str(text), tuple(_attachment_key(item) for item in attachments), self._agent_account_key(), binding)

    def guard_agent_send(self, session, text, attachments, *, card_action_id="", resume=None, draft=True,
                         model_key: str = "", model_binding: str = "", validate: Callable[[], str] | None = None):
        action_id = card_action_id or getattr(session, "_next_card_action_id", "")
        if not action_id:
            return True
        policy = self.remember_agent_policy(action_id)
        fingerprint = self._agent_charge_fingerprint(session, text, attachments, model_key=model_key, model_binding=model_binding)
        reason = validate() if validate is not None else ""
        if reason or model_binding and fingerprint[8] != model_binding:
            reason = reason or "The requested model changed; review this request again"
            self._finish_agent_charge(action_id, "error", reason)
            self._report(None, reason, "error")
            return False
        if self._agent_approved.pop(action_id, None) == fingerprint:
            self._agent_charges.pop(action_id, None)
            return True
        allowed, reason = policy.automatic(account_key=self._agent_account_key(), amount=None,
                                           key=action_id, enforceable=False)
        if reason == ACCOUNT_CHANGED:
            self._finish_agent_charge(action_id, "error", reason)
            self._report(None, reason, "error")
            return False
        store = self.result_store
        record = store.records.get(action_id) if store else None
        title = getattr(record, "title", "AI card")
        existing = self._agent_intents.get(action_id) or self._agent_charges.get(action_id)
        if existing is not None and existing.fingerprint == fingerprint:
            return False
        charge = AgentCharge(action_id, session.id, fingerprint, policy, resume, draft, title,
                             model_key=model_key, model_binding=model_binding, validate=validate)
        self._agent_charges.pop(action_id, None)
        self._agent_intents[action_id] = charge
        self._queue.append(("agent_prepare", charge))
        self._redraw()
        return False

    def enqueue_agent_charge(self, action_id, confirm):
        charge = self._agent_charges.get(action_id)
        if charge is not None:
            self._queue.append(("agent_charge", charge, bool(confirm)))
            self._redraw()

    def _process_agent_charge(self, event):
        if event[0] not in {"agent_prepare", "agent_charge"}:
            return False
        try:
            return self._process_agent_charge_event(event)
        except Exception as error:
            self._finish_agent_charge(event[1].action_id, "error", str(error))
            raise

    def _finish_agent_charge(self, action_id: str, status: str, reason: str = "") -> None:
        self._agent_intents.pop(action_id, None)
        self._agent_charges.pop(action_id, None)
        self._agent_approved.pop(action_id, None)
        record = self.result_store.records.get(action_id) if self.result_store is not None else None
        if record is not None and record.status not in {"complete", "cancelled"}:
            record.status, record.error = status, reason
            self.result_store.save(record)

    def _process_agent_charge_event(self, event: tuple) -> bool:
        if event[0] == "agent_prepare":
            charge = event[1]
            if self._agent_intents.get(charge.action_id) is not charge:
                return True
            self._agent_intents.pop(charge.action_id, None)
            current = self._current_agent_fingerprint(charge)
            if current != charge.fingerprint:
                raise ValueError("The card draft changed; review this request again")
            charge = replace(charge, file_signature=_attachment_stats(charge.fingerprint[6]))
            allowed, reason = charge.policy.automatic(account_key=self._agent_account_key(), amount=None,
                key=charge.action_id, enforceable=False)
            if reason == ACCOUNT_CHANGED:
                raise ValueError(reason)
            if allowed:
                self._resume_agent_charge(charge)
            else:
                self._agent_charges[charge.action_id] = charge
                island = getattr(self.app, "activity_island", None)
                reveal = getattr(island, "reveal_card_charge", None)
                if callable(reveal):
                    reveal(charge.action_id, attention=True)
            self._redraw()
            return True
        charge, confirmed = event[1:]
        if self._agent_charges.get(charge.action_id) is not charge:
            return True
        self._agent_charges.pop(charge.action_id, None)
        if not confirmed:
            self._finish_agent_charge(charge.action_id, "cancelled")
            self._redraw()
            return True
        current = self._current_agent_fingerprint(charge)
        if current != charge.fingerprint or _attachment_stats(current[6]) != charge.file_signature:
            raise ValueError("The card draft changed; review this request again")
        self._resume_agent_charge(charge)
        return True

    def _current_agent_fingerprint(self, charge):
        reason = charge.validate() if charge.validate is not None else ""
        if reason:
            raise ValueError(reason)
        panel = self.app.agent_panel
        session = panel.service.get_session(charge.session_id)
        if session is None:
            raise ValueError("The task conversation is no longer available")
        text, attachments = charge.fingerprint[5], charge.fingerprint[6]
        if charge.draft:
            if panel._session_id != charge.session_id:
                raise ValueError("The card draft changed; review this request again")
            text = panel._input_text.strip()
            attachments = tuple(_attachment_key(item) for item in panel._pending_attachments.get(session.id, ()))
        current = self._agent_charge_fingerprint(session, text, (), model_key=charge.model_key, model_binding=charge.model_binding)
        current = (*current[:6], attachments, *current[7:])
        return current

    def _resume_agent_charge(self, charge):
        if callable(charge.resume):
            if self._current_agent_fingerprint(charge) != charge.fingerprint:
                raise ValueError("The requested model changed; review this request again")
            self._agent_approved[charge.action_id] = charge.fingerprint
            try:
                charge.resume()
            finally:
                self._agent_approved.pop(charge.action_id, None)

    def _dispatch_agent_card(self, card, record, text, *, attachments: tuple = ()):
        panel = self.app.agent_panel
        session = panel.service.get_session(record.session_id)
        if session is None:
            raise ValueError("The task conversation is no longer available")
        reason = self._owned_agent_dispatch_reason(record)
        if reason:
            record.status, record.error = "error", reason
            self.result_store.save(record)
            raise ValueError(reason)
        if not self.guard_agent_send(session, text, attachments, card_action_id=record.id, draft=False,
                                     resume=lambda: self._dispatch_agent_card(card, record, text, attachments=attachments)):
            return
        try:
            status = panel.send_suggestion(session.id, text, card_action_id=record.id,
                                           **({"attachments": attachments} if attachments else {}))
        except Exception:
            record.status, record.error = "error", "AI task could not be started"
            self.result_store.save(record)
            raise
        record.status = "error" if status == "failed" else "queued" if status == "queued" else "running"
        record.error = "AI task could not be started" if status == "failed" else ""
        self.result_store.save(record)
        self._report(card, "AI task queued" if status == "queued" else "AI task started" if status == "sent"
                     else "AI task could not be started", "error" if status == "failed" else "running")

    def _draw_agent_charges(self):
        # The island owns the only charge surface and its hit testing.
        if self._agent_charge_ui is not None:
            self._agent_charge_ui.window_rect = None

    def draw_activity_charge(self, action_id, unit, width):
        charge = self._agent_charges.get(action_id)
        if charge is None:
            return False
        if self._agent_charge_ui is None:
            from ..component.card_agent_charge import CardAgentChargeUI
            self._agent_charge_ui = CardAgentChargeUI(self.app, self)
        self._agent_charge_ui.draw_inline(charge, unit, width)
        return True

    def _agent_charge_hit_test(self, position):
        rect = getattr(self._agent_charge_ui, "window_rect", None)
        return bool(rect and rect[0] <= position[0] < rect[0] + rect[2]
                    and rect[1] <= position[1] < rect[1] + rect[3])
