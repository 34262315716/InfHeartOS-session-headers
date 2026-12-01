"""Small history records and transparent, lossless on-demand session bodies."""
from __future__ import annotations

from collections.abc import Callable
from threading import RLock

from .session import Session
from ..transcript import TextBlock

SUMMARY_FIELDS = (
    "id", "title", "model_key", "kind", "parent_session_id", "root_session_id",
    "agent_name", "role_id", "role_state_id", "job_id", "stage_id", "task_name",
    "spawn_depth", "interaction_mode", "permission_mode", "run_status", "run_error",
    "started_at", "finished_at", "created_at", "updated_at", "workspace_root",
    "project_id", "project_path", "archived", "pinned",
    "continuation_source_session_id", "continuation_source_project_id", "continuation_source_project_path",
    "source_runs", "source_locations",
    "card_action_results",
)
# History rows read these on every frame; one set probe beats a tuple scan.
_INDEXED_ATTRIBUTES = frozenset((*SUMMARY_FIELDS, "display_title"))


def _presentation_details(session: Session) -> dict:
    """Small derived fields used by history without opening saved transcripts."""
    scope = session.tool_scope
    training = session.training_scope_required or scope.get("kind") == "training"
    kind = "training" if training else "scoped" if scope else "creative"
    title = session.title or ""
    full_title = title
    if not title or title.endswith("…"):
        prefix = title[:-1] if title.endswith("…") else ""
        for message in session.transcript.messages:
            if message.role != "user":
                continue
            visible_text = " ".join(" ".join(block.text for block in message.blocks
                                               if isinstance(block, TextBlock)).split())
            if visible_text and (not prefix or visible_text.startswith(prefix)):
                full_title = visible_text
                break
    drafts = (session.composer_draft, session.local_reference_draft, session.local_capture_draft)
    has_content = bool(session.transcript.messages or any(
        draft.get("text") or draft.get("attachments") or draft.get("items") for draft in drafts))
    return {"history_kind": kind, "full_title": full_title or "New Goal", "has_content": has_content,
            "continuation_allowed": session.kind == "chat" and not training and not scope}


def summarize(session: Session, data: dict) -> dict:
    record = {key: data.get(key) for key in SUMMARY_FIELDS}
    record.update(_presentation_details(session))
    draft = data.get("composer_draft") or data.get("local_reference_draft") or data.get("local_capture_draft") or {}
    messages = data.get("transcript", {}).get("messages", [])
    record["history_visible"] = bool(data.get("title") or messages or draft.get("text")
                                     or draft.get("attachments") or draft.get("items"))
    preview = str(data.get("final_result") or draft.get("text") or "")
    if not preview:
        preview = " ".join(str(block.get("text", "")) for message in messages[-2:]
                           for block in message.get("blocks", []) if isinstance(block, dict))
    record["summary"] = " ".join(preview.split())[:240]
    record["needs_recovery"] = (session.run_status in {"running", "waiting_for_user"}
                                or session.has_open_blocks() or session.has_unpaired_api_tool_calls())
    # Lets the host find chats to continue by themselves without loading every body.
    record["auto_continue"] = session.auto_continue_reason()
    record["pending_outcomes"] = any(
        asset.get("task_id") and asset.get("status") not in {"available", "failed", "cancelled"}
        for message in messages for block in message.get("blocks", [])
        for asset in block.get("output_assets", []) if isinstance(asset, dict)
    )
    record["has_card_results"] = bool(data.get("card_action_results"))
    return record


def history_visible(session: Session) -> bool:
    """Return only ``history_record(session)["history_visible"]``.

    Session lists filter on this flag during periodic UI refreshes; it must
    not pay for titles and previews it immediately discards.
    """
    if isinstance(session, LazySession) and not session._body_loaded:
        return session._history_record["history_visible"]
    with session.transcript.lock:
        draft = session.composer_draft or session.local_reference_draft or session.local_capture_draft
        return bool(session.title or session.transcript.messages or draft.get("text")
                    or draft.get("attachments") or draft.get("items"))


def history_record(session: Session) -> dict:
    """Return presentation fields without serializing transcripts or evidence."""
    if isinstance(session, LazySession) and not session._body_loaded:
        return session._history_record
    with session.transcript.lock:
        draft = session.composer_draft or session.local_reference_draft or session.local_capture_draft
        messages = session.transcript.messages
        values = session.__dict__
        record = {key: values.get(key) for key in SUMMARY_FIELDS}
        record.update(_presentation_details(session))
        record["history_visible"] = bool(session.title or messages or draft.get("text")
                                         or draft.get("attachments") or draft.get("items"))
        preview = str(session.final_result or draft.get("text") or "")[:2000]
        if not preview:
            preview = " ".join(block.text[:240] for message in messages[-2:]
                               for block in message.blocks if isinstance(block, TextBlock))[:2000]
        record["summary"] = " ".join(preview.split())[:240]
        return record


class LazySession(Session):
    """Session-compatible handle; reading or writing a body loads it exactly once.

    Index fields are safe to read for thousands of history rows. Any mutation
    hydrates first, including title changes, so save can never overwrite a body
    with an empty summary. The live object retains its identity after hydration.
    """

    def __init__(self, record: dict, loader: Callable[[str], Session]) -> None:
        values = self.__dict__
        values.update({key: record.get(key) for key in SUMMARY_FIELDS})
        values["_history_record"] = dict(record)
        values["_body_loader"] = loader
        values["_body_lock"] = RLock()
        values["_body_loaded"] = False

    def _hydrate(self) -> None:
        values = super().__getattribute__("__dict__")
        # Hydration is one-way; skip the lock on every later attribute read.
        if values["_body_loaded"]:
            return
        with values["_body_lock"]:
            if values["_body_loaded"]:
                return
            loaded = values["_body_loader"](values["id"])
            values.update(loaded.__dict__)
            values["_body_loaded"] = True

    def __getattribute__(self, name: str):
        if name in _INDEXED_ATTRIBUTES or name.startswith("_"):
            return super().__getattribute__(name)
        self._hydrate()
        return super().__getattribute__(name)

    def __setattr__(self, name: str, value) -> None:
        if not name.startswith("_body_"):
            self._hydrate()
        super().__setattr__(name, value)


def is_loaded(session: Session) -> bool:
    return not isinstance(session, LazySession) or session._body_loaded


def indexed_text(session: Session, key: str, compute: Callable[[], str]) -> str:
    """A text field of an unloaded session's index record; ``compute`` it for a loaded one."""
    if isinstance(session, LazySession) and not session._body_loaded:
        return str(session._history_record.get(key) or "")
    return compute()


def indexed_flag(session: Session, key: str, default: bool = True) -> bool:
    if isinstance(session, LazySession) and not session._body_loaded:
        return bool(session._history_record.get(key, default))
    return default


def update_project_path(session: Session, path: str) -> None:
    """Change only durable project metadata without hydrating indexed bodies."""
    if isinstance(session, LazySession):
        values = session.__dict__
        with values["_body_lock"]:
            if not values["_body_loaded"]:
                values["project_path"] = path
                values["_history_record"]["project_path"] = path
                return
    with session.transcript.lock:
        session.project_path = path
