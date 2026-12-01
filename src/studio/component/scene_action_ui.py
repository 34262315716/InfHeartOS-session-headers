"""Object actions on frozen snapshots; each result is shown in its destination or a short toast.

Master Move, drops and chat suggestions hand a snapshot here. This owner
starts the action, keeps one activity for the island and reports where the
result landed; it draws nothing of its own.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import time
from typing import TYPE_CHECKING
from uuid import uuid4

from ..cards.spending import SpendingPolicy
from ..gui.asset_drag_payload import iter_asset_payloads
from ..scene_actions.models import ActionResult, SelectionSnapshot
from ..scene_actions.service import SceneActionService
from ...i18n import _T
from ...logger import logger

if TYPE_CHECKING:
    from ..panels.app import AIStudio

# The object draft is gone: writing an idea attaches the objects to the chat, and thinking also fills in this request.
_THINK_REQUEST = "Analyze these assets and suggest three useful next steps."


def _without_draft(action_id: str, kwargs: dict) -> str:
    """Writing an idea and thinking about the objects both continue in the chat's composer."""
    if action_id == "think":
        kwargs.setdefault("request_text", _T(_THINK_REQUEST))
    return "send_genesis" if action_id in {"write_intent", "think"} else action_id


class SceneActionUI:
    # Results with no panel or conversation to open live in their output folder.
    _FILE_RESULT_ACTIONS = frozenset({"capture_image", "export_image", "copy_image"})

    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.service = SceneActionService(app)
        # Master Move hears of every finished action, to keep saved pictures in Just done.
        self.result_listener: Callable[[ActionResult], None] | None = None
        self._activity_id = ""
        self._activity_finished_at = 0.0
        self._activity_started_at = 0.0
        self._activity_source = None
        self._running = False
        self._result = None
        self._closed = False
        self._picker = None
        self._picker_done = None

    def _release(self, snapshot):
        if snapshot is not None:
            self.service.release(snapshot)

    def draw(self):
        if self._closed:
            return
        self.service.tick()
        self._check_picker_cancelled()

    def start_move(self, snapshot: SelectionSnapshot, move_id: str) -> bool:
        """Run a Master Move on the snapshot it froze at the click; the snapshot is this owner's from here on."""
        if self._closed:
            self._release(snapshot)
            return False
        return bool(self._start(snapshot, move_id))

    def send_to_agent(self, snapshot: SelectionSnapshot, text: str) -> bool:
        """Attach the snapshot to the current conversation with ``text`` in the composer; nothing is sent."""
        if self._closed:
            self._release(snapshot)
            return False
        return bool(self._start(snapshot, "send_genesis", request_text=text))

    def _start(self, snapshot, action_id, **kwargs):
        on_done = kwargs.pop("on_done", None)
        action_id = _without_draft(action_id, kwargs)
        if action_id == "refine_model":
            action_id = "card:preserve_refine"
        if action_id.startswith("card:"):
            try:
                return self._prepare_card_snapshot(snapshot, action_id.removeprefix("card:"))
            finally:
                self._release(snapshot)
        if action_id in {"image_to_scene", "retexture"}:
            try:
                return self.app.refinement.open_snapshot(snapshot, action_id)
            finally:
                self._release(snapshot)
        if action_id in {"prepare_video", "prepare_model"}:
            try:
                return self.app.generation_drafts.open_snapshot(snapshot, action_id)
            finally:
                self._release(snapshot)
        if action_id == "forge":
            self.app.forge.open_snapshot(snapshot)
            self._release(snapshot)
            return
        if action_id == "export_image" and not kwargs.get("export_directory"):
            return self._choose_export_directory(snapshot, on_done=on_done)
        self._running = True
        self._activity_id = uuid4().hex
        self._activity_started_at = time.time()
        self._activity_source = snapshot
        self._activity_finished_at = 0.0
        self._result = None

        def complete(result):
            self._release(snapshot)
            if self._closed:
                return
            self._running = False
            self._activity_finished_at = time.time()
            self._result = result
            workspace = getattr(self.app, "card_workspace", None)
            if result.status == "success" and workspace is not None:
                scope = workspace.asset_recommendation_scope(snapshot.payload, snapshot.scene_identity)
                workspace._recommendation_memory.suppress(scope, action_id, workspace._clock())
            # A caller with its own completion (suggestion chips, card
            # context) already reports failures; one toast is enough.
            self._report_result(result, report_errors=on_done is None)
            self._notify(result)
            if on_done is not None:
                on_done(result)

        try:
            accepted = self.service.execute(snapshot, action_id, on_done=complete, **kwargs)
            if not accepted:
                self._running = False
                self._activity_finished_at = time.time()
                self._release(snapshot)
                if self._result is None:
                    self._result = ActionResult(action_id, "error", message="Could not start the action")
                    if on_done is None:
                        self.app.push_error_message(_T(self._result.message))
            return bool(accepted)
        except Exception as exc:
            self._running = False
            self._activity_finished_at = time.time()
            self._release(snapshot)
            logger.exception("Scene action could not start")
            self._result = ActionResult(action_id, "error", message=str(exc))
            self.app.push_error_message(_T(str(exc)))
            return False

    def _notify(self, result: ActionResult) -> None:
        if self.result_listener is not None:
            try:
                self.result_listener(result)
            except Exception:
                logger.exception("Scene action result listener failed")

    def start_dropped_snapshot(self, snapshot, action_id, **kwargs):
        """Adopt a drag's frozen input, leaving its cancellation owner intact."""
        if self._closed:
            return False
        replace_existing = bool(kwargs.pop("replace_existing", False))
        action_id = _without_draft(action_id, kwargs)
        if action_id == "refine_model":
            action_id = "card:preserve_refine"
        if replace_existing and action_id in {"send_reference", "prepare_video", "prepare_model"}:
            return self._start_quick_generation(snapshot, action_id, on_done=kwargs.pop("on_done", None))
        if action_id.startswith("card:"):
            return self._prepare_card_snapshot(snapshot, action_id.removeprefix("card:"))
        if action_id in {"image_to_scene", "retexture"}:
            return self.app.refinement.open_snapshot(snapshot, action_id)
        if action_id == "forge":
            if replace_existing and not bool(getattr(self.app.forge.service, "busy", False)):
                self.app.forge.service.clear()
            return self.app.forge.open_snapshot(snapshot)
        if action_id in {"prepare_video", "prepare_model"}:
            return self.app.generation_drafts.open_snapshot(snapshot, action_id)
        if self._running or self.service.busy:
            return False
        adopted = self.service.adopt_snapshot(snapshot)
        try:
            return self._start(adopted, action_id, **kwargs)
        except Exception:
            self._release(adopted)
            raise

    def _prepare_card_snapshot(self, snapshot: SelectionSnapshot, card_id: str) -> bool:
        """Queue a frozen reference into the card task's explicit review path."""
        cards = self.app.action_cards
        if card_id == "reference_fusion" and len(tuple(iter_asset_payloads(snapshot.payload))) == 1:
            card_id = "replicate"
        policy = SpendingPolicy(account_key=cards.service.spending_account_key())
        workspace = self.app.card_workspace
        if workspace.library is None:
            workspace._initialize()
        card = workspace.library.get_card(card_id)
        if card is not None:
            workspace._recommendation_pending_scopes[card.id] = workspace.asset_recommendation_scope(snapshot.payload,
                                                                                                    snapshot.scene_identity)
        if card is not None and card.kind == "local":
            self.service.validate_snapshot_source(snapshot)
            # A scene card acts on the selection, so it runs only on objects the click froze.
            selected = tuple(self.app.context.selected_objects)
            frozen = {source.name for source in snapshot.sources}
            if not selected or any(obj.name not in frozen for obj in selected):
                self.app.push_error_message(_T("The source objects changed; select them again"))
                return False
            return bool(workspace.enqueue_use(card.id, objects=selected))
        return bool(card and workspace.enqueue_asset_card(card, snapshot.payload, snapshot=snapshot, spending_policy=policy))

    def _start_quick_generation(self, snapshot, action_id, *, on_done=None):
        """Prepare one frozen batch, then atomically enter the existing panel."""
        if self._running or self.service.busy:
            return False
        from ..scene_actions.generation_draft_transfer import quick_generation_model, transfer_quick_generation

        generation_type = {"send_reference": "IMAGE_GENERATION", "prepare_video": "VIDEO_GENERATION",
                           "prepare_model": "MODEL_GENERATION"}[action_id]
        try:
            config = quick_generation_model(self.app, generation_type)
            model_key = config.catalog_key
            adopted = self.service.adopt_snapshot(snapshot)
        except Exception as error:
            self.app.push_error_message(_T(str(error)))
            return False
        self._running = True
        self._activity_id = uuid4().hex
        self._activity_started_at = time.time()
        self._activity_source = adopted
        self._activity_finished_at = 0.0
        self._result = None

        def complete(result, attachments):
            self._release(adopted)
            self._running = False
            self._activity_finished_at = time.time()
            if self._closed:
                return
            if result.status == "success":
                transferred = transfer_quick_generation(self.app, generation_type=generation_type,
                    model_key=model_key, attachments=attachments)
                result = ActionResult(action_id,
                    "success" if transferred.status == "transferred" else "error",
                    tuple(item.path for item in attachments), transferred.message or "Generation inputs replaced")
                if transferred.status == "transferred":
                    # Legacy object drafts remain available, but never cover the
                    # full-panel destination of a creation shortcut.
                    self.app.generation_drafts.visible = False
            # The transfer itself opened the generation panel; only a failure
            # needs a separate message.
            self._result = result
            if result.status == "error":
                self.app.push_error_message(_T(result.message))
            if on_done is not None:
                on_done(result)

        try:
            accepted = self.service.prepare_attachments(adopted, complete, as_images=True)
        except Exception as error:
            complete(ActionResult(action_id, "error", message=str(error)), ())
            return False
        if not accepted:
            self._release(adopted)
            self._running = False
        return bool(accepted)

    def _choose_export_directory(self, snapshot, *, on_done=None):
        from ..ops import FileCallbackRegistry
        import bpy

        def selected(directory):
            self._picker = None
            self._picker_done = None
            if self._closed:
                self._release(snapshot)
                return
            self._start(snapshot, "export_image", export_directory=directory, on_done=on_done)

        callback_id = FileCallbackRegistry.register_callback(selected)
        if not callback_id:
            self._release(snapshot)
            self.app.push_error_message(_T("The file picker is busy. Close it and try again."))
            return
        self._picker = (callback_id, snapshot)
        self._picker_done = on_done

        def invoke(_context):
            if self._closed or self._picker is None or self._picker[0] != callback_id:
                return
            try:
                bpy.ops.bas.directory_selector("INVOKE_DEFAULT", callback_id=callback_id)
            except Exception:
                FileCallbackRegistry.unregister_callback(callback_id)
                logger.exception("Cannot open scene image export directory selector")
                self.app.push_error_message(_T("Could not open the export folder picker"))

        self.app.schedule_action(invoke)
        return True

    def _check_picker_cancelled(self):
        if self._picker is not None:
            from ..ops import FileCallbackRegistry
            callback_id, snapshot = self._picker
            if callback_id not in FileCallbackRegistry._registry:
                self._picker = None
                self._release(snapshot)
                result = ActionResult("export_image", "cancelled", message="Export cancelled")
                self._notify(result)
                callback, self._picker_done = self._picker_done, None
                if callback is not None:
                    callback(result)

    def _report_result(self, result: ActionResult, *, report_errors: bool = True) -> None:
        """Show a finished action where it landed; files without a destination get a toast."""
        if result.status == "error":
            if report_errors:
                self.app.push_error_message(_T(result.message or "Could not start the action"))
            return
        if result.status != "success":
            return
        if result.action_id in {"send_reference", "send_genesis"}:
            self._view_target(result)
            if result.action_id == "send_reference" and result.message != "Added to image references":
                # Only the local draft was saved; the panel explains nothing by itself.
                self.app.push_info_message(_T(result.message))
        elif result.action_id == "copy_image":
            self.app.push_success_message(_T("Copied to clipboard"))
        elif result.action_id in self._FILE_RESULT_ACTIONS and result.paths:
            paths = tuple(result.paths)
            self.app.bubble_logger.push_action_message(
                _T("Images saved: {count}").format(count=len(paths)), _T("Open result folder"),
                lambda: self._open_result_folder(paths), status="success")

    def _open_result_folder(self, paths: tuple[str, ...]) -> None:
        import bpy

        folder = str(Path(paths[0]).parent)
        self.app.schedule_action(lambda _context: bpy.ops.wm.path_open(filepath=folder))

    def _view_target(self, result):
        from ..panels.types import AIStudioPanelType

        if result.action_id == "send_genesis":
            session_id = getattr(result, "target_session_id", "")
            if session_id:
                if self.app.agent_panel.service.get_session(session_id) is None:
                    self.app.push_error_message(_T("The Agent Mode attachment target changed"))
                    return
                self.app.agent_panel._switch_session(session_id)
            self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
        elif result.action_id == "prepare_video":
            self.app.select_active_panel(AIStudioPanelType.VIDEO_GENERATION)
        elif result.action_id == "prepare_model":
            self.app.select_active_panel(AIStudioPanelType.MODEL_GENERATION)
        else:
            self.app.select_active_panel(AIStudioPanelType.IMAGE_GENERATION)

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._picker is not None:
            from ..ops import FileCallbackRegistry
            FileCallbackRegistry.unregister_callback(self._picker[0])
            self._picker = None
        self.service.close()

    @property
    def activity_status(self):
        if not self._activity_id:
            return None
        result = self._result
        return dict(id=self._activity_id, title="Master Move",
                    status="running" if self._running else ("error" if result and result.status == "error" else "completed"),
                    message="Preparing local assets…" if self._running else getattr(result, "message", ""),
                    result_id=self._activity_id, source_snapshot=self._activity_source,
                    target_session_id=getattr(result, "target_session_id", ""),
                    created_at=self._activity_started_at,
                    finished_at=self._activity_finished_at)

    def reveal_activity(self, activity_id=""):
        activity = self.activity_status
        identifier = activity_id.removeprefix("local:") or (activity["id"] if activity else "")
        if not identifier or identifier != self._activity_id:
            return False
        result = self._result
        if self._running or result is None:
            # Progress stays in the island until there is a destination to open.
            return True
        if result.status == "error":
            self.app.push_error_message(_T(result.message))
        elif result.status != "success":
            self.app.push_info_message(_T(result.message))
        elif result.action_id in self._FILE_RESULT_ACTIONS:
            if result.paths:
                self._open_result_folder(tuple(result.paths))
        else:
            self._view_target(result)
        return True
