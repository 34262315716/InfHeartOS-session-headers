"""Card entry points into the existing, reviewable image-document workflow.

The image editor owns submission, recovery and candidates. Cards keep only an
execution handle; they neither replace source pixels nor start a second backend.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from ..gui.asset_drag_payload import AssetDragPayload, history_result_slot, iter_asset_payloads
from ..image_edit.document import ImageDocument, ImageTarget
from ..core.exception import StudioException
from .spending import SpendingPolicy

if TYPE_CHECKING:
    from bpy.types import Object
    from .catalog import CatalogCard
    from ..scene_actions.models import SelectionSnapshot


EXTRACT_SUBJECT = "extract_subject"


@dataclass(frozen=True)
class ImageEditRequest:
    scene_uid: int
    snapshot: SelectionSnapshot
    file_revision: str = ""
    spending_policy: SpendingPolicy | None = None


def image_edit_payload_reason(payload: AssetDragPayload) -> str:
    """Metadata-only preflight; reject a whole batch before any submission."""
    items = tuple(iter_asset_payloads(payload))
    if len(items) != 1 or payload.items or payload.group_items or payload.media_kind == "group":
        return "Extract subject supports one image at a time; choose one image"
    if payload.media_kind != "image" or payload.video_frame >= 0:
        return "Extract subject requires a static image"
    if payload.source == "scene_image_empty":
        return "Choose a static image board or a saved image for this card"
    if payload.source == "reference_virtual":
        return "Save the asset before using this action"
    if payload.local_reference:
        return "Open this focused image in the image editor before extracting its subject"
    if not (payload.path or payload.scene_object or (
            payload.source == "online_history" and payload.asset_id and payload.source_list_id)):
        return "The source reference is unavailable"
    return ""


def image_edit_source_binding(payload: AssetDragPayload) -> tuple[str, str, str, ImageTarget]:
    """Reuse the exact identities used by history and reference editor entries."""
    if payload.source == "history" and payload.task_id:
        slot = history_result_slot(payload.asset_id, payload.path)
        return "history_result", payload.task_id, slot, ImageTarget("history_result", payload.task_id, slot)
    if payload.source == "reference" and payload.asset_id:
        slot = str(payload.source_seq) if payload.source_seq else ""
        return "reference", payload.asset_id, slot, ImageTarget("reference", payload.asset_id, slot)
    if payload.source in {"library", "online_history"} and payload.asset_id:
        owner = payload.source + ":" + payload.source_list_id + ":" + payload.asset_id
        return "local_reference", owner, "", ImageTarget()
    return "file", "", "", ImageTarget()


class CardImageEditActions:
    def _init_image_edit_actions(self) -> None:
        self._image_edit_documents: dict[str, ImageDocument] = {}
        self._image_edit_runs: dict[str, tuple[CatalogCard, dict[str, str]]] = {}
        self._image_edit_service_cache: tuple[float, str] = (-100.0, "Checking image-output service")
        self._image_edit_noticed: dict[str, str] = {}
        self._image_edit_record_ids: dict[str, str] = {}

    def _image_edit_service_reason(self, *, refresh: bool = False) -> str:
        editor = self.app.__dict__.get("image_edit")
        if editor is None:
            return "The image editor is unavailable"
        if editor.__dict__.get("training_offline", False):
            return "AI actions are unavailable during this local practice."
        checked, reason = self._image_edit_service_cache
        now = self._clock()
        if not refresh:
            return reason
        # Cards are registered before the image model/client configuration;
        # resolve that startup dependency only on the host's poll or explicit use.
        from ..image_edit.model_matting import matting_model_contract
        try:
            matting_model_contract(self.app.state)
            reason = ""
        except (KeyError, ValueError, OSError, RuntimeError, StudioException) as error:
            reason = str(error)
        self._image_edit_service_cache = (now, reason)
        return reason

    def _refresh_image_edit_service(self) -> None:
        """Host-timer sampling keeps model resolution out of drag/hover draws."""
        if self._clock() - self._image_edit_service_cache[0] >= 1.0:
            self._image_edit_service_reason(refresh=True)

    def image_edit_asset_reason(self, card: CatalogCard, payload: AssetDragPayload) -> str:
        if card.action_id != EXTRACT_SUBJECT:
            return "This card has no supported execution action"
        return image_edit_payload_reason(payload) or self._image_edit_service_reason()

    def image_edit_reason(self, card: CatalogCard, objects: tuple[Object, ...] | None = None) -> str:
        if card.action_id != EXTRACT_SUBJECT:
            return "This card has no supported execution action"
        values = tuple(self.app.context.selected_objects if objects is None else objects)
        if len(values) != 1:
            return "Extract subject supports one image at a time; choose one image"
        # Importing the Blender transfer owner during cards registration would
        # re-enter Studio initialization; sampling happens on its existing timer.
        from ...utils.asset_transfer import scene_asset_payload
        payload = scene_asset_payload(self.app.context, values[0])
        if payload is None:
            return "Extract subject requires a static image"
        return self.image_edit_asset_reason(card, payload)

    def prepare_image_edit(self, card: CatalogCard, *, objects: tuple[Object, ...] | None = None,
                           payload: AssetDragPayload | None = None,
                           snapshot: SelectionSnapshot | None = None,
                           spending_policy: SpendingPolicy | None = None) -> ImageEditRequest:
        reason = self.image_edit_asset_reason(card, payload) if payload is not None else self.image_edit_reason(card, objects)
        if reason:
            raise ValueError(reason)
        owner = self.app.scene_actions.service
        captured = snapshot or owner.capture(self.app.context, objects=objects, payload=payload)
        try:
            owner.validate_snapshot_source(captured)
            reason = image_edit_payload_reason(captured.payload) or captured.issue
            if reason:
                raise ValueError(reason)
            revision = ""
            if captured.payload.path and not captured.payload.scene_object:
                # Only explicit capture reads filesystem identity, never hover.
                from ..local_references.imaging import source_file_revision
                revision = source_file_revision(captured.payload.path)
            service = self._agent_spending_service()
            policy = spending_policy or (service.capture_spending_policy() if service is not None else SpendingPolicy(
                account_key=self._agent_account_key()))
            return ImageEditRequest(int(self.app.context.scene.session_uid), deepcopy(captured), revision, policy)
        finally:
            if snapshot is None:
                owner.release(captured)

    def image_edit_request_reason(self, request: ImageEditRequest | None) -> str:
        if request is None:
            return "Extract subject supports one image at a time; choose one image"
        if self._closed or int(self.app.context.scene.session_uid) != request.scene_uid:
            return "The source scene changed; select the asset again"
        try:
            self.app.scene_actions.service.validate_snapshot_source(request.snapshot)
            if request.file_revision:
                from ..local_references.imaging import source_file_revision
                if source_file_revision(request.snapshot.payload.path) != request.file_revision:
                    return "The asset source changed; select it again"
            return self._image_edit_service_reason(refresh=True)
        except (OSError, ValueError, RuntimeError, ReferenceError) as error:
            return str(error)

    def _open_image_edit_source(self, payload: AssetDragPayload, *, image_identity: int = 0) -> bool:
        editor = self.app.image_edit
        path = payload.path
        kind, owner_id, slot_id, target = image_edit_source_binding(payload)
        color_space = "sRGB"
        if payload.scene_object:
            # Native operator registration imports the Studio shell. At action
            # time its source-binding helpers are fully registered and reusable.
            from ...ops.image_edit_mode import _selected_material_image_binding, _target_identity
            from ...ops.copy_material_image_to_clipboard import _resolve_image_path
            from ...utils.asset_transfer import _source_object
            from ...utils import get_temp_folder, save_image_to_temp_folder
            obj = _source_object(self.app.context, payload)
            binding = _selected_material_image_binding(obj)
            if binding is None:
                raise ValueError("This image has no editable image-board source")
            image = binding[3]
            if image_identity and image.as_pointer() != image_identity:
                raise ValueError("The asset source changed; select it again")
            if image.source not in {"FILE", "GENERATED"}:
                raise ValueError("Extract subject requires a static image")
            owner_id, slot_id = _target_identity(obj, binding)
            kind = "image_plane"
            target = ImageTarget("image_plane", owner_id, slot_id)
            color_space = image.colorspace_settings.name
            path = (save_image_to_temp_folder(image, get_temp_folder(prefix="bas_image_edit", suffix="_source"))
                    if image.is_dirty else _resolve_image_path(image))
        if not path or not Path(path).is_file():
            raise ValueError("Source image is unavailable")
        return editor.open(path, source_kind=kind, source_owner_id=owner_id,
                           source_slot_id=slot_id, target=target, color_space=color_space)

    def _image_edit_model_contract(self) -> tuple[str, str]:
        # Same late startup edge as service eligibility; this is a user action.
        from ..image_edit.model_matting import matting_model_contract
        return matting_model_contract(self.app.state)

    def guard_image_edit_start(self, card: CatalogCard, request: ImageEditRequest, *,
                               action_id: str, session_id: str,
                               spending_policy: SpendingPolicy | None = None,
                               resume: Callable[[], None]) -> bool:
        """Use the card system's existing metered-cost authorization surface."""
        reason = self.image_edit_request_reason(request)
        if reason:
            raise ValueError(reason)
        store = self._ensure_result_store()
        record = store.records.get(action_id)
        if record is None:
            raise ValueError("The image-card execution is unavailable")
        session = self.app.agent_panel.service.get_session(session_id)
        if session is None:
            raise ValueError("The task conversation is no longer available")
        model_key, model_binding = self._image_edit_model_contract()
        expected = record.origin.get("image_edit_model")
        current = {"key": model_key, "binding": model_binding}
        if expected is not None and expected != current:
            raise ValueError("The requested model changed; review this request again")
        if expected is None:
            record.origin["image_edit_model"] = current
            store.save(record)
        self.remember_agent_policy(action_id, policy=spending_policy or request.spending_policy)
        payload = request.snapshot.payload
        text = json.dumps({"action": card.action_id, "scene": request.scene_uid,
                           "image_model": model_key, "image_model_binding": model_binding,
                           "payload": json.loads(payload.to_bytes())}, sort_keys=True, ensure_ascii=False)
        attachments = ({"path": payload.path, "name": payload.label},) if payload.path else ()

        def validate() -> str:
            reason = self.image_edit_request_reason(request)
            if reason:
                return reason
            try:
                if self._image_edit_model_contract() != (model_key, model_binding):
                    return "The requested model changed; review this request again"
            except (KeyError, OSError, ValueError, RuntimeError, StudioException) as error:
                return str(error)
            return ""

        # The image catalog is independent of Agent text/vision settings. Bind
        # the route in the signed-off text and revalidate it at every resume.
        return self.guard_agent_send(session, text, attachments, card_action_id=action_id,
            resume=resume, draft=False, model_key=model_key, validate=validate)

    def start_image_edit(self, card: CatalogCard, payload: AssetDragPayload, *,
                         snapshot: SelectionSnapshot | None = None,
                         request: ImageEditRequest | None = None) -> dict[str, str]:
        """Submit once and return only the original document's durable handle."""
        request = request or self.prepare_image_edit(card, payload=payload, snapshot=snapshot)
        reason = self.image_edit_request_reason(request)
        if reason:
            raise ValueError(reason)
        image_identity = next((source.image_identity for source in request.snapshot.sources
                               if source.image_identity), 0)
        if not self._open_image_edit_source(request.snapshot.payload, image_identity=image_identity):
            raise ValueError("Save the current image document before switching images")
        editor = self.app.image_edit
        document = editor.document
        if document is None:
            raise ValueError("The image document is unavailable")
        previous = {item.task_id for item in document.submissions}
        submission = editor.request_background_removal()
        if submission is None:
            # The existing matte route journals an ambiguous dispatch as unknown.
            # Preserve that identity and observe it; never describe it as unstarted.
            submitted = [item for item in document.submissions if item.task_id not in previous
                         and item.kind == "matting" and item.status == "unknown"]
            if len(submitted) != 1:
                raise ValueError(editor._error or "Background removal did not start")
            submission = submitted[0]
        if submission.kind != "matting" or submission.status not in {"pending", "unknown"}:
            raise ValueError("Background removal did not start")
        self._image_edit_documents[document.id] = document
        return {"document_id": document.id, "document_workspace": str(document.workspace),
                "task_id": submission.task_id, "source_label": payload.label or Path(payload.path).name,
                "source_locations": json.dumps(request.snapshot.source_locations, ensure_ascii=False),
                "submission_state": submission.status}

    def poll_image_edit(self, handle: dict[str, str]) -> dict:
        """Observe candidates without resubmission, even after a document switch."""
        document_id = handle.get("document_id", "")
        task_id = handle.get("task_id", "")
        base = {"document_id": document_id, "task_id": task_id, "artifacts": []}
        try:
            document = self._image_edit_documents.get(document_id)
            recovered = document is None
            if document is None:
                workspace = Path(handle["document_workspace"]).resolve()
                root = self.app.image_edit.document_registry.root.resolve()
                if workspace.parent != root:
                    raise ValueError("The image-document execution handle is invalid")
                document = ImageDocument.recover(workspace)
                if document.id != document_id:
                    raise ValueError("The image document no longer matches this task")
                self._image_edit_documents[document_id] = document
            submission = next((item for item in document.submissions if item.task_id == task_id), None)
            if submission is None or submission.kind != "matting":
                raise ValueError("The image-document submission is unavailable")
            if submission.matting_transform is not None and submission.status in {"pending", "unknown"}:
                # As with eligibility, defer the image runtime dependency until
                # cards registration has completed. Poll the owned document even
                # after its editor has closed or switched to a different image.
                from ..image_edit.model_matting import RESULT_PROCESSOR
                from ..image_edit.result_binding import sync_image_submissions
                from ...utils.image_processor import ImageProcessor
                sync_image_submissions(document, self.app.client.history, ImageProcessor.get_image_size,
                    matting_result=lambda owner, job, path: RESULT_PROCESSOR.sync(
                        owner, job, path, self.app.push_error_message))
                submission = next(item for item in document.submissions if item.task_id == task_id)
            if submission.status in {"failed", "cancelled"}:
                return dict(base, state="error", reason="Background removal failed; review the image document before retrying")
            if submission.status == "unknown":
                return dict(base, state="uncertain", reason="Background-removal submission status is unknown; no automatic retry")
            if submission.status == "pending":
                if recovered:
                    document.set_submission_status(task_id, "unknown")
                    return dict(base, state="uncertain", reason="Background-removal submission status is unknown; no automatic retry")
                return dict(base, state="running", reason="Extracting the subject")
            candidate = next((item for item in document.candidates if item.id == submission.candidate_id), None)
            if candidate is None or candidate.status != "ready" or candidate.base_revision != document.revision:
                return dict(base, state="error", reason="The image changed; review the subject extraction in its original document")
            # The provider only supplies alpha. Export the same review composite
            # the editor displays, keeping every original RGB pixel intact.
            from ..image_edit.document_elements import DocumentElements, _write_png
            from ..image_edit.matting import preview_matting_candidate
            output = document.workspace / "card-previews" / (task_id + ".png")
            if not output.is_file():
                output.parent.mkdir(parents=True, exist_ok=True)
                _write_png(output, preview_matting_candidate(document, DocumentElements(document), candidate.id))
            artifact = AssetDragPayload("image", str(output), label=handle.get("source_label", "") or "Extracted subject",
                                        source="image_edit_candidate", asset_id=candidate.id, task_id=task_id,
                                        source_locations=json.loads(handle.get("source_locations", "[]")))
            return dict(base, state="complete", reason="Subject extracted; review the image-document candidate",
                        candidate_id=candidate.id, artifacts=[json.loads(artifact.to_bytes())], review_required=True)
        except (KeyError, OSError, RuntimeError, ValueError) as error:
            return dict(base, state="error", reason=str(error))

    def review_image_edit(self, handle: dict[str, str]) -> bool:
        """Open the existing owner document, including its unaccepted candidate."""
        result = self.poll_image_edit(handle)
        document = self._image_edit_documents.get(handle.get("document_id", ""))
        if document is None:
            raise ValueError(result["reason"])
        if not self.app.image_edit.open(str(document.current_path), document=document):
            raise ValueError("Save the current image document before switching images")
        # Expand the open-images bar so the result waiting for review is visible.
        self.app.image_edit._open_images_collapsed = False
        if self.results_ui is not None:
            self.results_ui.close()
        return True

    def leave_image_edit_for_result(self) -> None:
        editor = self.app.image_edit
        if editor.visible:
            editor.close()
            if editor.visible:
                raise ValueError("Save the current image document before continuing")

    def cancel_image_edit(self, handle: dict[str, str]) -> bool:
        """The existing matte worker has no cancellation acknowledgement."""
        return False

    def enqueue_image_edit_asset(self, card: CatalogCard, payload: AssetDragPayload, *,
                                 snapshot: SelectionSnapshot | None = None,
                                 spending_policy: SpendingPolicy | None = None) -> bool:
        if self._closed:
            return False
        reason = self.image_edit_asset_reason(card, payload)
        if reason:
            self._report(card, reason, "error")
            return False
        scene = self.app.context.scene
        service = self._agent_spending_service()
        policy = spending_policy or (service.capture_spending_policy() if service is not None else SpendingPolicy(
            account_key=self._agent_account_key()))
        queued = False

        def valid() -> bool:
            return (not self._closed and self.app.context.scene == scene
                    and self._agent_account_key() == policy.account_key)

        def ready(resolved: AssetDragPayload) -> bool:
            nonlocal queued
            if queued or not valid():
                return False
            try:
                request = self.prepare_image_edit(card, payload=resolved,
                    snapshot=snapshot if resolved == payload else None, spending_policy=policy)
            except (OSError, ValueError, RuntimeError, ReferenceError) as error:
                self._report(card, str(error), "error")
                return False
            queued = True
            self._queue.append(("image_edit_start", card, request))
            self._redraw()
            return True
        if payload.source == "online_history":
            return bool(self.app.asset_drag.resolve_for_drop(payload, ready, label=card.title,
                valid=valid))
        return ready(payload)

    def _dispatch_image_edit_record(self, card: CatalogCard, request: ImageEditRequest,
                                    record_id: str, session_id: str) -> None:
        store = self._ensure_result_store()
        record = store.records[record_id]
        if record.status == "cancelled":
            return
        if not self.guard_image_edit_start(card, request, action_id=record_id, session_id=session_id,
                resume=lambda: self._dispatch_image_edit_record(card, request, record_id, session_id)):
            return
        try:
            handle = self.start_image_edit(card, request.snapshot.payload, request=request)
        except (OSError, ValueError, RuntimeError, ReferenceError) as error:
            record.status, record.error = "error", str(error)
            store.save(record)
            raise
        record.origin["image_edit_handle"] = dict(handle)
        record.task_id, record.status = handle["task_id"], "running"
        store.save(record)
        self._image_edit_runs[handle["task_id"]] = (card, handle)
        self._image_edit_record_ids[handle["task_id"]] = record.id
        if self.ui is not None:
            self.ui.close()
        self._report(card, "Extracting the subject", "running", task_id=handle["task_id"])

    def _process_image_edit_event(self, event: tuple) -> bool:
        if event[0] != "image_edit_start":
            return False
        card, request = event[1:]
        reason = self.image_edit_request_reason(request)
        if reason:
            raise ValueError(reason)
        session = self.app.agent_panel._current_session()
        record = self._ensure_result_store().create(card.id, card.title, kind="task", status="prepared",
                                                   origin={"kind": "image_document"})
        self._dispatch_image_edit_record(card, request, record.id, session.id)
        return True

    def _poll_image_edit_actions(self) -> None:
        for task_id, (card, handle) in tuple(self._image_edit_runs.items()):
            result = self.poll_image_edit(handle)
            if result["state"] in {"running", "uncertain"}:
                if result["state"] == "uncertain" and self._image_edit_noticed.get(task_id) != "uncertain":
                    self._image_edit_noticed[task_id] = "uncertain"
                    self._report(card, result["reason"], "uncertain", task_id=task_id)
                continue
            del self._image_edit_runs[task_id]
            self._image_edit_noticed.pop(task_id, None)
            if result["state"] == "complete":
                store = self._ensure_result_store()
                record = store.records.get(self._image_edit_record_ids.pop(task_id, ""))
                if record is None:
                    record = store.create(card.id, card.title, kind="task", task_id=task_id,
                                          origin={"kind": "image_document"})
                record.kind, record.status, record.assets = "assets", "complete", result["artifacts"]
                record.origin.update(image_edit_handle=dict(handle), candidate_id=result["candidate_id"],
                                     review_required=True)
                store.save(record)
                self._report(card, result["reason"], "complete", task_id=task_id, target=record.id)
            else:
                record_id = self._image_edit_record_ids.pop(task_id, "")
                record = self._ensure_result_store().records.get(record_id)
                if record is not None:
                    record.status, record.error = "error", result["reason"]
                    self._ensure_result_store().save(record)
                self._report(card, result["reason"], "error", task_id=task_id)
