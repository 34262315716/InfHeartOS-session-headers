"""Point/region references with explicit scene picking and frozen attachments."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from time import monotonic
from typing import TYPE_CHECKING, Callable, ParamSpec, TypeVar
from uuid import uuid4

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector
from slimgui import imgui

from ..gui.panel_header import PanelHeaderAction, PanelHeaderState, draw_panel_header

from ..agent.attachment_inputs import CapturePlaceholder, PendingAttachment, attachment_resource_count
from ..agent.attachment_references import attachment_reference_label, attachment_reference_token, remove_attachment_references
from ..core.source_locations import normalize_source_locations
from ..gui.app.style_scopes import push_shell_window
from ..gui.app.themes import get_theme
from ..gui.components.sampling_hint import (SamplingHintSpec, SamplingHintState, SamplingPointerKind,
                                            SamplingPointerSpec, draw_sampling_hint, draw_sampling_pointer,
                                            sampling_hint_position, sampling_hint_size)
from ..gui.display_scale import ui_unit
from ..gui.overlay_manager import OverlayLevel
from ..gui.scene_surfaces import draw_framed_surface, scene_label
from ..gui.texture import TexturePool
from ..gui.window_bounds import get_viewport_safe_rect
from ..local_references.imaging import create_region_snapshot, prepare_source_preview
from ..local_references.models import normalize_local_reference
from ..local_references.recognition_queue import LocalRecognitionQueue
from ..local_references.capture_queue import CaptureHandle, CaptureJob, CaptureQueue
from ..local_references.performance import FOCUS_PERFORMANCE
from ..local_references.scene import capture_scene_reference, focus_scene_reference, pick_scene_reference
from ..local_references.scene_selection import box_candidates, frozen_board_projection
from ..local_references.selection_gesture import (bounded_region, box_rect, box_samples, box_target, clip_rect,
                                                  drag_threshold, moved, viewport_outline, viewport_region)
from ..spaces.identity import IDENTITIES, OBJECT_ID_PROP, SCENE_ID_PROP
from ..spaces.store import document_id
from ..panels.types import AIStudioPanelType
from .local_reference_review import LocalReferenceReview
from ...i18n import _T
from ...logger import logger
from ...utils import get_temp_folder
from ...utils.asset_video_preview import request_video_preview, video_preview_ready, release_video_preview, retain_video_preview
from ..gui.tooltip import request_item_tooltip

if TYPE_CHECKING:
    from ..panels.app import AIStudio
    from ..local_references.scene import ScenePick

Parameters = ParamSpec("Parameters")
Result = TypeVar("Result")


class LocalReferenceUI:
    """The drag-independent owner; all Blender work runs on the modal TIMER."""

    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self._header_state = PanelHeaderState()
        # The compact header keeps the asset bench's coordinates; its last drawn height sizes the window.
        self._header_height = 36.0
        self.visible = False
        self.scene_picking = False
        self._single_capture_id = ""
        # A plain click samples once and ends the tool; Shift keeps sampling.
        self._kept_samples = 0
        self._shift_held = False
        self._layout_begun = False
        self._pointer_focus_label = ""
        self._pointer_on_delete = False
        self._hint_error: tuple[str, float] = ("", 0.)
        self._pointer_error: tuple[str, float] = ("", 0.)
        # A second line under the hint's error, such as how to start a box beside the object.
        self._hint_detail = ""
        # attachment id, session id, label and end time of a single sample's confirmation.
        self._farewell: tuple[str, str, str, float] = ("", "", "", 0.)
        # That sample was only marked on the object ("Add recognition results to the chat" is off),
        # and the focus that marks it once it is reserved.
        self._farewell_marked = False
        self._farewell_focus = ""
        self._scene_release_pending = False
        self._sampling_pointer: tuple[float, float] | None = None
        self._navigating = False
        self.rect: tuple[float, float, float, float] | None = None
        self.layout_rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self.mode = "point"
        self.session_id = ""
        self.source_path = ""
        self.preview_path = ""
        self.source_size = (1, 1)
        self.metadata: dict = {}
        self.point: tuple[float, float] | None = None
        self.region: tuple[float, float, float, float] | None = None
        self._press: tuple[float, float] | None = None
        self._preview_gesture: dict | None = None
        self._error = ""
        self._status = ""
        self._executor: ThreadPoolExecutor | None = None
        self._future: Future | None = None
        self._future_kind = ""
        self._epoch = 0
        self._job_epoch = 0
        self._poll_scheduled_epoch: int | None = None
        self._closed = False
        self._directory = ""
        self._video_wait: tuple[str, float, ScenePick | None] | None = None
        self._retained_video = ""
        self._pending_video_releases: dict[str, list[str]] = {}
        self._hover_reference: dict = {}
        self._hover_until = 0.0
        self._hover_object: bpy.types.Object | None = None
        self._hover_key: tuple[str, str] | None = None
        self._scene_press = False
        self._scene_origin: tuple[float, float] | None = None
        self._scene_region: tuple[float, float, float, float] | None = None
        self._scene_gesture: dict | None = None
        self._marker: tuple[float, float, float] | None = None
        self._marker_until = 0.0
        self._source_scene: bpy.types.Scene | None = None
        self._queued_capture = False
        self._read_only = False
        self._portable = False
        self._project_snapshot: tuple[int, str, str] | None = None
        self._draft_epoch = 0
        self._image_revision = ""
        self._added_count = 0
        self.anchor: tuple[tuple[float, float], tuple[float, float]] | None = None
        self.recognition = LocalRecognitionQueue(app)
        self.review = LocalReferenceReview(self)
        self.captures = CaptureQueue()
        self._capture_poll_queued = False
        self._capture_poll_cursor = ""
        self._capture_picks: dict[str, tuple[ScenePick, tuple[float, float, float, float] | None]] = {}
        self._capture_ui_epochs: dict[str, int] = {}
        self._completed_captures: dict[str, float] = {}
        self._failed_captures: dict[str, CaptureJob] = {}
        self._suspended_captures: set[str] = set()
        self._retry_sources: dict[str, tuple[str, tuple[float, float] | None, tuple[float, float, float, float] | None, str]] = {}
        self._undone_focus_references: dict[str, list[tuple[str, PendingAttachment | CapturePlaceholder, tuple[int, ...]]]] = {}
        # Placing a discovered part: its name, who hears the result, and whether it joins the chat.
        self._placement: tuple[str, Callable[[CaptureHandle | None], None], bool] | None = None
        self._placed = ""
        self.app.asset_focus.subscribe(self._focus_changed)

    @property
    def exclusive(self) -> bool:
        return False

    @property
    def sampling_active(self) -> bool:
        return self.visible and not self._read_only

    @property
    def portable(self) -> bool:
        return self._portable

    def recognition_status(self, item: PendingAttachment | CapturePlaceholder, session_id: str) -> str:
        if isinstance(item, CapturePlaceholder):
            return item.state
        return self.recognition.state(item.id, session_id).state

    def recognition_reason(self, item: PendingAttachment | CapturePlaceholder, session_id: str) -> str:
        if isinstance(item, CapturePlaceholder):
            return item.reason or "Preparing local reference"
        return self.recognition.state(item.id, session_id).reason

    @property
    def busy(self) -> bool:
        return self._queued_capture or self._future is not None or self._video_wait is not None

    def _session_valid(self) -> bool:
        panel = self.app.agent_panel
        if self._closed or self.app.is_closed() or self.app.should_exit():
            return False
        if panel._session_id != self.session_id or panel.service.get_session(self.session_id) is None:
            return False
        if self._project_snapshot != panel.service.project_snapshot():
            return False
        if not self._read_only and self._draft_epoch != panel.focus_draft_epoch(self.session_id):
            return False
        parent = self.metadata.get("parent_attachment_id", "")
        return ((self._source_scene is None or self.app.context.scene == self._source_scene)
                and (self._read_only or not parent or any(item.id == parent for item in panel._pending_attachments.get(self.session_id, ()))))

    def _reject_start(self, reason: str) -> bool:
        self._error = reason
        self.app.push_warning_message(_T(reason))
        self.app._tag_host_redraw()
        return False

    def _start(self, session_id: str, *, reveal_composer: bool = True) -> bool:
        """``reveal_composer`` opens the draft now; scene sampling waits for its first reference."""
        if self._closed or self.app.is_closed() or self.app.should_exit():
            return self._reject_start("Local selection is unavailable because the workspace is closing")
        if self.app.image_edit.visible:
            return self._reject_start("Close the image editor before selecting a local reference")
        if self.app.asset_drag.payload is not None:
            return self._reject_start("Finish dragging the resource before selecting a local reference")
        panel = self.app.agent_panel
        if panel._session_id != session_id or panel.service.get_session(session_id) is None:
            return self._reject_start("The conversation changed; reopen the resource and try again")
        self.close()
        self.session_id = session_id
        self._project_snapshot = panel.service.project_snapshot()
        self._draft_epoch = panel.focus_draft_epoch(session_id)
        self.visible = True
        if reveal_composer:
            self.app.begin_local_reference_layout()
            self._layout_begun = True
        self._source_scene = self.app.context.scene
        self._error = ""
        self._status = ""
        self.mode = "point"
        self._single_capture_id = ""
        self._added_count = 0
        self._kept_samples = 0
        self._hint_error = self._pointer_error = ("", 0.)
        self._farewell = ("", "", "", 0.)
        self._farewell_marked, self._farewell_focus = False, ""
        self._placed = ""
        self._read_only = False
        self.review.start(session_id)
        self.app.restore_keyboard_focus()
        self.app._tag_host_redraw()
        return True

    def open_scene(self, session_id: str) -> None:
        if not self.app.focus_discovery.require_current_session(
                lambda: self.open_scene(self.app.agent_panel._session_id)):
            return
        if self.visible and self.scene_picking and self.session_id == session_id:
            self.finish()
            return
        if self._start(session_id, reveal_composer=False):
            self.scene_picking = True
            # Both sit beside the rail; sampling by hand replaces the discovery panel.
            self.app.focus_discovery.close()

    def begin_placement(self, label: str, done: Callable[[CaptureHandle | None], None], *,
                        attach_to_draft: bool) -> bool:
        """One click on the object places a discovered part that has no position yet.

        ``done`` receives the new marker's handle, or ``None`` when the user cancels.
        """
        session_id = self.app.agent_panel._session_id
        if not self._start(session_id, reveal_composer=False):
            return False
        self.scene_picking = True
        self._placement = (label, done, attach_to_draft)
        return True

    def open_attachment(self, item: PendingAttachment, session_id: str, *, portable: bool = False) -> bool:
        portable = portable or not self.app.agent_panel.service.session_matches_current_project(session_id)
        if item.local_reference:
            return self.open_reference(item, session_id, portable=portable)
        panel = self.app.agent_panel
        if portable:
            session = panel.service.get_session(session_id)
            if session is None or not panel._history_composer().eligible(session):
                return self._reject_start("Continue this conversation from its original workspace")
        if item.media_kind not in {"image", "video", "model"}:
            return self._reject_start("This attachment has no visual surface to sample")
        path = item.preview_path if item.media_kind == "model" else item.path
        if item.media_kind == "model" and not path:
            return self._reject_start("This model has no preview image to select from")
        if not path or not Path(path).is_file():
            return self._reject_start("The source file is unavailable; restore it before selecting a local reference")
        if not self._start(session_id):
            return False
        self._portable = portable
        if portable:
            self._source_scene = None
        self.metadata = dict(
            version=1, id=uuid4().hex, kind="point", source_kind=item.media_kind,
            source_path=item.path, source_asset_id=item.source_asset_id,
            parent_attachment_id=item.id if not portable and any(value.id == item.id for value in
                self.app.agent_panel._pending_attachments.get(session_id, ())) else "",
            source_object="" if portable else item.source_object,
            source_locations=[] if portable else item.source_locations,
            video_frame=item.video_frame,
            video_time=item.video_time,
        )
        # A model attachment's cover is explicitly an appearance reference.
        # Actual surfaces/materials are picked from the visible scene.
        if item.media_kind == "model":
            self._status = "Appearance reference from the model preview"
        epoch = self._epoch

        def prepare(context: bpy.types.Context) -> None:
            if epoch != self._epoch or not self._session_valid():
                return
            try:
                if item.media_kind == "video":
                    path = request_video_preview(item.path, timestamp=item.video_time, frame_index=item.video_frame)
                    self._video_wait = (path, monotonic(), None)
                    self._status = "Preparing the frozen video frame"
                    self._schedule_poll()
                else:
                    self._load_image(item.preview_path if item.media_kind == "model" else item.path)
            except Exception as error:
                self._fail(error)
        self.app.schedule_action(prepare)
        return True

    @staticmethod
    def _portable_metadata(metadata: dict) -> dict:
        """Frozen appearance does not confer ownership of the source scene."""
        value = deepcopy(metadata)
        for key in ("focus_id", "focus_owner", "focus_parent_id", "focus_revision", "focus_generation",
                    "focus_state", "focus_ordinal", "parent_attachment_id", "source_object", "source_object_id",
                    "source_mesh_id", "mesh_signature", "source_scene_id", "source_file_id", "source_locations",
                    "anchor", "local_position", "normal", "face_index", "material_id", "material_name",
                    "material_slot", "material_details", "image_id", "view", "projection",
                    "source_file_revision", "source_frame", "discovery"):
            value.pop(key, None)
        if isinstance(value.get("sample_reference"), dict):
            value["sample_reference"] = LocalReferenceUI._portable_metadata(value["sample_reference"])
        target = value.get("target_candidate")
        if isinstance(target, dict):
            target.pop("material_id", None)
            target.pop("source", None)
        semantic = value.get("semantic")
        if isinstance(semantic, dict):
            for candidate in semantic.get("candidates", ()):
                candidate.pop("material_id", None)
                candidate.pop("source", None)
        return value

    def open_reference(self, item: PendingAttachment, session_id: str, *,
                       anchor: tuple[tuple[float, float], tuple[float, float]] | None = None,
                       portable: bool = False) -> bool:
        portable = portable or not self.app.agent_panel.service.session_matches_current_project(session_id)
        focus_id = item.local_reference.get("focus_id", "")
        if not portable and focus_id and self.app.asset_focus.snapshot_record(focus_id) is not None:
            # A reference to a marker in this file opens the marker's details.
            self.app.asset_focus.request("inspect", focus_id, anchor=(*anchor[0], *anchor[1]) if anchor else None)
            return True
        path = item.local_reference.get("source_snapshot_path") or item.local_reference.get("context_path", "")
        if not path or not Path(path).is_file():
            return self._reject_start("The frozen reference image is unavailable")
        if not self._start(session_id):
            return False
        self._read_only = True
        self._portable = portable
        self.anchor = anchor
        self.metadata = self._portable_metadata(item.local_reference) if portable else dict(item.local_reference)
        self._source_scene = None
        current = next((value for value in self.app.agent_panel._pending_attachments.get(session_id, ())
                        if item.id in (value.id, *value.reference_aliases)), None)
        if portable:
            self.review.select(replace(item, local_reference=self.metadata, source_object="", source_locations=[]), readonly=True)
        else:
            self.review.select(current or item, readonly=current is None)
        if self.metadata.get("source_snapshot_path"):
            self.point = tuple(self.metadata["point"]) if "point" in self.metadata else None
            self.region = tuple(self.metadata["rect"]) if "rect" in self.metadata else None
        epoch = self._epoch

        def prepare(context: bpy.types.Context) -> None:
            if epoch == self._epoch and self._session_valid():
                try:
                    self._load_image(path)
                    self._status = "Frozen reference context"
                except Exception as error:
                    self._fail(error)
        self.app.schedule_action(prepare)
        return True

    def _ensure_directory(self) -> str:
        if not self._directory:
            self._directory = get_temp_folder(prefix="local_reference")
        return self._directory

    def _load_image(self, path: str) -> None:
        if self._retained_video:
            snapshot = str(Path(self._ensure_directory()) / ("video-frame-" + uuid4().hex + ".png"))
            copyfile(path, snapshot)
            path = snapshot
        self.source_path = path
        self.scene_picking = False
        self.preview_path = ""
        self._submit("preview", prepare_source_preview, path, self._ensure_directory())

    def _submit(self, kind: str, function: Callable[Parameters, Result],
                *args: Parameters.args, **kwargs: Parameters.kwargs) -> None:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="iho-local-reference")
        self._future = self._executor.submit(function, *args, **kwargs)
        self._future_kind = kind
        self._job_epoch = self._epoch
        self._schedule_poll()

    def _schedule_poll(self) -> None:
        epoch = self._epoch
        if self._poll_scheduled_epoch == epoch:
            return
        self._poll_scheduled_epoch = epoch

        def poll(context: bpy.types.Context) -> None:
            # A cancelled job cannot consume a new dialog's future or video lease.
            if epoch != self._epoch:
                return
            self._poll_scheduled_epoch = None
            self._poll(context)
        self.app.schedule_action(poll)

    def _poll(self, context: bpy.types.Context) -> None:
        if not self.visible or not self._session_valid():
            self.close()
            return
        if self._video_wait is not None:
            path, started, pick = self._video_wait
            if monotonic() - started > 30:
                self._fail(TimeoutError("Video frame preparation timed out"))
                return
            if not video_preview_ready(path):
                self._schedule_poll()
                return
            self._video_wait = None
            self._retained_video = path
            try:
                if pick is not None:
                    self._capture_pick(context, pick)
                else:
                    job = retain_video_preview(path)
                    if job is not None:
                        self.metadata["video_time"] = job.timestamp
                        release_video_preview(path)
                    self._load_image(path)
            except Exception as error:
                self._fail(error)
        future = self._future
        if future is None:
            return
        if not future.done():
            self._schedule_poll()
            return
        self._future = None
        self._queued_capture = False
        self._release_video()
        if self._job_epoch != self._epoch:
            return
        try:
            result = future.result()
            if self._future_kind == "preview":
                self.preview_path = result.path
                self.source_size = (result.width, result.height)
                self.metadata.setdefault("source_revision", result.source_revision)
                self._image_revision = result.source_revision
                if not self._status:
                    self._status = "Click to reference a point, or drag to select a region"
            else:
                if self._image_revision and not self.scene_picking and result.source_revision != self._image_revision:
                    raise ValueError("The source image changed; open it again before selecting a region")
                point = (self.metadata["point"] if self.metadata.get("source_kind") == "model"
                         and self.metadata.get("anchor") else result.point)
                metadata = normalize_local_reference(dict(
                    self.metadata, version=1, id=uuid4().hex,
                    kind=self.metadata.get("kind", "point") if self.scene_picking else self.mode,
                    point=list(point), rect=list(result.rect),
                    context_path=result.context_path, preview_path=result.preview_path,
                    evidence_path=result.evidence_path,
                    source_snapshot_path=result.source_snapshot_path,
                    source_revision=self.metadata.get("source_revision") or result.source_revision,
                ))
                item = PendingAttachment(path=result.path, preview_path=result.preview_path,
                    source_object=metadata.get("source_object", ""),
                    source_asset_id=metadata.get("source_asset_id", ""), local_reference=metadata,
                    source_locations=normalize_source_locations(self.metadata.get("source_locations", [])),
                    video_frame=metadata.get("video_frame", -1), video_time=metadata.get("video_time", -1.0))
                item = self._reuse_sample(item)
                if not self.app.agent_panel.add_local_reference(item, self.session_id):
                    raise ValueError("The reference destination changed; select the region again")
                self._added_count += 1
                attached = next(value for value in self.app.agent_panel._pending_attachments[self.session_id]
                                if item.id in (value.id, *value.reference_aliases))
                self.review.select(attached)
                self.recognition.enqueue(attached, self.session_id)
                self._status = "Local reference added to the conversation"
                self._error = ""
                if not self.scene_picking:
                    self.region, self.point = result.rect, result.point
            self.app._tag_host_redraw()
        except Exception as error:
            self._fail(error)

    def _reuse_sample(self, item: PendingAttachment) -> PendingAttachment:
        """An unchanged point can reuse its draft evidence and recognition job."""
        source = item.local_reference
        fields = ("source_path", "source_kind", "source_revision", "source_object_id", "source_scene_id",
                  "source_file_id", "source_mesh_id", "mesh_signature", "material_id", "material_details",
                  "parent_attachment_id", "video_frame", "video_time", "view", "kind", "source_file_revision",
                  "anchor", "material_slot", "source_frame", "normal")
        for previous in self.app.agent_panel._pending_attachments.get(self.session_id, ()):
            reference = previous.local_reference
            if not reference or reference.get("sample_reference"):
                continue
            if any(reference.get(key) != source.get(key) for key in fields):
                continue
            if all(len(reference.get(key, ())) == len(source.get(key, ())) and
                   all(abs(a - b) <= .00001 for a, b in zip(reference.get(key, ()), source.get(key, ())))
                   for key in ("point", "rect", "local_position")):
                return previous
        return item

    def _release_video(self, *, deferred: bool = False) -> None:
        paths = []
        if self._video_wait is not None:
            paths.append(self._video_wait[0])
            self._video_wait = None
        if self._retained_video:
            paths.append(self._retained_video)
            self._retained_video = ""
        if not paths:
            return

        token = uuid4().hex
        self._pending_video_releases[token] = paths
        def release(context: bpy.types.Context) -> None:
            for path in self._pending_video_releases.pop(token, ()):
                release_video_preview(path)
        if deferred:
            self.app.schedule_action(release)
        else:
            release(self.app.context)

    def _fail(self, error: Exception, *, detail: str = "") -> None:
        self._queued_capture = False
        self._hover_key = None
        self._hover_object = None
        self._hover_reference = {}
        self._release_video()
        logger.warning("Local reference failed: %s", error)
        self._error = str(error)
        self._status = ""
        self._show_error(str(error), detail=detail)
        self.app._tag_host_redraw()

    def _show_error(self, message: str, *, detail: str = "") -> None:
        """Scene sampling reports a failure beside the rail and the pointer without exiting."""
        if self.visible and self.scene_picking:
            now = monotonic()
            self._hint_error, self._pointer_error = (message, now + 2.5), (message, now + 1.8)
            self._hint_detail = detail

    def _reveal_composer(self) -> None:
        """The first reference of a scene sampling session opens the conversation draft."""
        if self.visible and self.scene_picking and not self._layout_begun:
            self.app.begin_local_reference_layout()
            self._layout_begun = True

    def _reserve_capture(self, metadata: dict, session_id: str, *, file_id: str = "", attach_to_draft: bool = True,
                         draft_epoch: int | None = None, portable: bool = False,
                         focus_input: bool = True, reveal: bool = True) -> CaptureJob | None:
        panel = self.app.agent_panel
        try:
            job = self.captures.reserve(session_id, dict(metadata, version=1, id=uuid4().hex, focus_state="preparing"), file_id=file_id)
            job.portable = portable
            job.project_snapshot = panel.service.project_snapshot()
            base = metadata.get("label_base") or metadata.get("label") or _T({"material": "Material", "surface": "Surface"}.get(metadata.get("kind"), "Local"))
            names = panel._local_reference_auto_name(job.placeholder, base, session_id)
            job.metadata.update(names)
            job.placeholder = replace(job.placeholder, local_reference=deepcopy(job.metadata))
            job.draft_epoch = panel.focus_draft_epoch(session_id) if draft_epoch is None else draft_epoch
            job.attach_to_draft = attach_to_draft and panel.add_capture_placeholder(
                job.placeholder, session_id, expected_epoch=job.draft_epoch, focus_input=focus_input)
            if portable and not job.attach_to_draft:
                self.captures.cancel(job.placeholder.id)
                self.captures.retire(job)
                self._reject_start("The reference destination changed; select the region again")
                return None
            if job.attach_to_draft and reveal:
                # Only a reference that joined the draft brings the composer forward.
                self._added_count += 1
                self._reveal_composer()
            self._capture_ui_epochs[job.placeholder.id] = self._epoch
            self._schedule_capture_poll()
            return job
        except (ValueError, RuntimeError) as error:
            self._error = str(error)
            self.app.push_warning_message(_T(str(error)))
            return None

    def detach_capture(self, attachment_id: str) -> None:
        """Removing a draft reference does not delete or stop the asset focus."""
        job = self.captures.jobs.get(attachment_id)
        if job is not None:
            job.attach_to_draft = False

    def _bind_capture_reference(self, job: CaptureJob, metadata: dict, *,
                                state: str | None = None, reason: str | None = None) -> None:
        """Publish the reserved identity to this existing editable placeholder.

        Send snapshots retain their original interpretation; deletion resolves
        pre-reservation frozen placeholders through the capture's stable ID.
        """
        job.metadata = deepcopy(metadata)
        job.placeholder = replace(job.placeholder, local_reference=deepcopy(metadata),
            state=state if state is not None else job.placeholder.state,
            reason=reason if reason is not None else job.placeholder.reason)
        panel = self.app.agent_panel
        if panel.focus_draft_epoch(job.session_id) != job.draft_epoch:
            return
        placeholders = panel._capture_placeholders.get(job.session_id, [])
        changed = False
        for index, item in enumerate(placeholders):
            if item.id != job.placeholder.id:
                continue
            replacement = replace(item, local_reference=deepcopy(metadata),
                state=state if state is not None else item.state,
                reason=reason if reason is not None else item.reason)
            if replacement != item:
                placeholders[index] = replacement
                changed = True
        if changed:
            panel._attachment_mentions(job.session_id).set_items(panel._composer_reference_items(job.session_id))
            panel._persist_capture_draft(job.session_id)
            self.app._tag_host_redraw()

    def _capture_alive(self, job: CaptureJob) -> bool:
        if job.cancelled or self._closed:
            return False
        if self.app.agent_panel.service.get_session(job.session_id) is None:
            return False
        if job.project_snapshot is not None and job.project_snapshot != self.app.agent_panel.service.project_snapshot():
            return False
        identifier = job.metadata.get("focus_id", "")
        if not identifier:
            return True
        record = self.app.asset_focus.get(identifier)
        return (record is not None and
                record.reference().get("focus_generation") == job.metadata.get("focus_generation"))

    def capture_handle(self, attachment_id: str) -> CaptureHandle | None:
        job = self.captures.jobs.get(attachment_id) or self._failed_captures.get(attachment_id)
        return CaptureHandle(attachment_id, job.session_id, job.draft_epoch, job) if job is not None else None

    def cancel_capture(self, attachment_id: str) -> None:
        if self._single_capture_id == attachment_id:
            self._single_capture_id = ""
        self._retry_sources.pop(attachment_id, None)
        self._failed_captures.pop(attachment_id, None)
        self.captures.cancel(attachment_id)
        self._schedule_capture_poll()

    def retry_capture(self, attachment_id: str, session_id: str) -> CaptureHandle | None:
        """Retry a focus independently of its optional draft subscription."""
        panel = self.app.agent_panel
        previous = self._failed_captures.get(attachment_id)
        placeholder = next((item for item in panel._capture_placeholders.get(session_id, ()) if item.id == attachment_id), None)
        if self._closed or (previous is None and (placeholder is None or placeholder.state != "failed")):
            return None
        if attachment_id in self.captures.jobs or (previous is not None and previous.session_id != session_id):
            return None
        if (previous is not None and previous.project_snapshot is not None
                and previous.project_snapshot != panel.service.project_snapshot()):
            self._reject_start("The reference destination changed; select the region again")
            return None
        metadata = deepcopy(previous.metadata if previous is not None else placeholder.local_reference)
        try:
            job = self.captures.reserve(session_id, dict(metadata, focus_state="preparing"),
                file_id=metadata.get("source_file_id", ""), attachment_id=attachment_id)
        except (ValueError, RuntimeError) as error:
            self._error = str(error)
            return None
        job.draft_epoch = previous.draft_epoch if previous is not None else panel.focus_draft_epoch(session_id)
        job.attach_to_draft = placeholder is not None and (previous is None or previous.attach_to_draft)
        job.portable = previous.portable if previous is not None else False
        job.project_snapshot = panel.service.project_snapshot()
        if previous is not None:
            job.recognize = previous.recognize
        handle = CaptureHandle(attachment_id, session_id, job.draft_epoch, job)
        self._failed_captures.pop(attachment_id, None)

        def retry(_context: bpy.types.Context) -> None:
            if not self._capture_alive(job):
                return
            metadata = deepcopy(job.metadata)
            path, point, rect, revision = self._retry_sources.get(attachment_id, (
                metadata.get("source_snapshot_path") or metadata.get("source_path", "") if metadata.get("source_kind") == "image" else "",
                tuple(metadata["point"]) if metadata.get("point") else None,
                tuple(metadata["rect"]) if metadata.get("kind") == "region" and metadata.get("rect") else None,
                metadata.get("source_revision", "")))
            if not path or not Path(path).is_file():
                self._capture_error(job, ValueError("The frozen source is unavailable; locate and sample this reference again"))
                self._retire_capture(job)
                return
            try:
                if job.portable:
                    metadata = self._portable_metadata(metadata)
                elif metadata.get("focus_id"):
                    current = self.app.asset_focus.get(metadata["focus_id"])
                    if current is None or current.generation != metadata.get("focus_generation"):
                        raise ValueError("The focus changed before this result was ready")
                    metadata = self.app.asset_focus.update_reference(dict(current.reference(), focus_state="preparing"),
                        session_id=session_id, attachment_id=attachment_id, advance_generation=True)
                else:
                    metadata = self.app.asset_focus.reserve_reference(metadata, session_id=session_id, attachment_id=attachment_id)
                self._bind_capture_reference(job, metadata, state="preparing", reason="")
                self.captures.submit(job, create_region_snapshot, path, self._capture_directory(job), point=point, rect=rect, expected_revision=revision)
                panel._persist_capture_draft(session_id)
                self._schedule_capture_poll()
            except (ValueError, RuntimeError, OSError) as error:
                self._capture_error(job, error)
                self._schedule_capture_poll()
        self.app.schedule_action(retry)
        return handle

    def reposition_capture(self, attachment_id: str, session_id: str) -> None:
        """Reopen the original source without discarding its recoverable failed tag."""
        def locate(_context: bpy.types.Context) -> None:
            panel = self.app.agent_panel
            item = next((value for value in panel._capture_placeholders.get(session_id, ()) if value.id == attachment_id), None)
            if item is None or panel._session_id != session_id:
                return
            metadata = item.local_reference
            if metadata.get("source_object_id"):
                self.open_scene(session_id)
                self.focus(metadata)
            else:
                path = metadata.get("source_path", "")
                if path and Path(path).is_file():
                    self.open_attachment(PendingAttachment(path), session_id)
                else:
                    panel.fail_capture(attachment_id, session_id, "The source is unavailable; attach it again before sampling")
        self.app.schedule_action(locate)

    def invalidate_file(self) -> None:
        """Invalidate old file callbacks without replaying retained send intent."""
        panel = self.app.agent_panel
        for job in tuple(self.captures.jobs.values()):
            panel.fail_capture(job.placeholder.id, job.session_id, "The source file changed; sample it again")
            self.captures.cancel(job.placeholder.id)
        for session_id, items in tuple(panel._pending_attachments.items()):
            for item in tuple(items):
                if item.local_reference:
                    self.recognition.cancel(item.id, session_id)
        for session_id in tuple(panel._frozen_sends):
            panel.cancel_local_send(session_id, "The source file changed; review the prepared draft")
        self.close()
        # New files get their own evidence output owner. Accepted old captures
        # retain their original paths; clearing a picker never deletes them.
        self._directory = ""
        self._schedule_capture_poll()

    def session_changed(self, session_id: str) -> None:
        """Preparation retains its owner; automatic interpretation does not resume."""
        panel = self.app.agent_panel
        if self.visible and self.session_id == session_id:
            self.close()

    def _schedule_capture_poll(self) -> None:
        if self._capture_poll_queued or self._closed:
            return
        self._capture_poll_queued = True
        def poll(context: bpy.types.Context) -> None:
            self._capture_poll_queued = False
            self._poll_captures(context)
        self.app.schedule_action(poll)

    def _capture_error(self, job: CaptureJob, error: Exception) -> None:
        if self._single_capture_id == job.placeholder.id:
            self._single_capture_id = ""
            self._error = str(error)
            self._farewell = ("", "", "", 0.)
            self._show_error(str(error))
        self.app.agent_panel.fail_capture(job.placeholder.id, job.session_id, str(error))
        if job.metadata.get("focus_id"):
            try:
                job.metadata = self.app.asset_focus.update_reference(dict(job.metadata, focus_state="failed"),
                    session_id=job.session_id, attachment_id=job.placeholder.id)
            except (ValueError, RuntimeError, OSError):
                logger.debug("The failed focus no longer belongs to this capture", exc_info=True)
        self._bind_capture_reference(job, job.metadata, state="failed", reason=str(error))
        self._failed_captures[job.placeholder.id] = job
        job.cancelled = True
        logger.warning("Local reference evidence failed: %s", error)

    def _prepare_pick_job(self, context: bpy.types.Context, job: CaptureJob, pick: ScenePick,
                          region: tuple[float, float, float, float] | None) -> None:
        with FOCUS_PERFORMANCE.measure("capture_scene"):
            result = capture_scene_reference(context, pick, self._ensure_directory())
        job.metadata = dict(result.metadata, **{key: value for key, value in job.metadata.items()
                            if key in {"id", "label", "label_origin", "label_base", "label_index", "focus_id", "focus_ordinal", "focus_revision", "focus_generation", "focus_owner", "focus_state"}})
        job.metadata["focus_state"] = "preparing"
        job.file_id = job.metadata.get("source_file_id", job.file_id)
        if region is not None:
            job.metadata.update(kind="region", rect=list(region))
        job.metadata.setdefault("point", list(result.image_point))
        if not job.metadata.get("focus_id"):
            job.metadata = self.app.asset_focus.reserve_reference(job.metadata, session_id=job.session_id,
                                                                  attachment_id=job.placeholder.id)
        self._bind_capture_reference(job, job.metadata)
        self._marker, self._marker_until = pick.world_position, monotonic() + .6
        point = result.image_point if region is None or job.metadata.get("source_kind") == "model" else None
        self._retry_sources[job.placeholder.id] = (result.image_path, point, region, "")
        self.captures.submit(job, create_region_snapshot, result.image_path, self._ensure_directory(),
                             point=point, rect=region)
        if self._single_capture_id == job.placeholder.id:
            # The view is frozen now. Encoding/recognition belongs to the job,
            # so the next click can safely return to ordinary Blender controls.
            # Its confirmation stays beside the rail briefly after the tool ends;
            # a placed part's own row reports it instead.
            self._farewell = (job.placeholder.id, job.session_id, "", 0. if self._placed else monotonic() + 2.)
            self.stop_picking()

    def _poll_captures(self, context: bpy.types.Context) -> None:
        with FOCUS_PERFORMANCE.measure("capture_poll"):
            self._poll_capture_jobs(context)

    def _poll_capture_jobs(self, context: bpy.types.Context) -> None:
        if self._closed:
            return
        panel = self.app.agent_panel
        # Evidence persistence and viewport capture cannot be interrupted, so
        # admit at most one such job per TIMER. Cheap waiting/identity checks
        # share a 6 ms soft budget and rotate, avoiding head-of-line starvation.
        deadline = monotonic() + .006
        jobs = tuple(self.captures.jobs.values())
        start = next((index for index, job in enumerate(jobs)
                      if job.placeholder.id == self._capture_poll_cursor), 0)
        jobs = jobs[start:] + jobs[:start]
        expensive = False
        for index, job in enumerate(jobs):
            if expensive or (index and monotonic() >= deadline):
                break
            self._capture_poll_cursor = jobs[(index + 1) % len(jobs)].placeholder.id
            if job.file_id and job.file_id != document_id(create=False):
                expensive = True
                panel.fail_capture(job.placeholder.id, job.session_id, "The source file changed; sample it again")
                panel.cancel_local_send(job.session_id, "The source file changed; review the prepared draft")
                self.captures.cancel(job.placeholder.id)
            if not self._capture_alive(job):
                self.captures.cancel(job.placeholder.id)
            try:
                if job.cancelled:
                    if job.future is not None and not job.future.done():
                        continue
                    expensive = True
                    self._retire_capture(job)
                    continue
                if job.future is None:
                    pick_data = self._capture_picks.get(job.placeholder.id)
                    if pick_data is not None:
                        if monotonic() - job.created_at > 30:
                            raise TimeoutError("Video frame preparation timed out")
                        if not job.video_path or video_preview_ready(job.video_path):
                            expensive = True
                            self._capture_picks.pop(job.placeholder.id, None)
                            self._prepare_pick_job(context, job, *pick_data)
                    continue
                if not job.future.done():
                    continue
                expensive = True
                result = job.future.result()
                point = (job.metadata["point"] if job.metadata.get("source_kind") == "model"
                         and job.metadata.get("anchor") else result.point)
                metadata = normalize_local_reference(dict(job.metadata,
                    focus_state="ready",
                    point=list(point), rect=list(result.rect),
                    context_path=result.context_path, preview_path=result.preview_path,
                    crop_path=result.preview_path,
                    evidence_path=result.evidence_path, source_snapshot_path=result.source_snapshot_path,
                    source_revision=job.metadata.get("source_revision") or result.source_revision))
                if not job.portable:
                    with FOCUS_PERFORMANCE.measure("capture_apply"):
                        metadata = self.app.asset_focus.persist_reference(metadata, session_id=job.session_id,
                            attachment_id=job.placeholder.id, attachment_path=result.preview_path)
                item = PendingAttachment(id=job.placeholder.id, path=result.path, preview_path=result.preview_path,
                    source_object=metadata.get("source_object", ""), source_asset_id=metadata.get("source_asset_id", ""),
                    local_reference=metadata, source_locations=normalize_source_locations(job.metadata.get("source_locations", [])),
                    video_frame=metadata.get("video_frame", -1), video_time=metadata.get("video_time", -1.0))
                attached = panel.complete_capture(item, job.session_id)
                self._retry_sources.pop(item.id, None)
                self._completed_captures[item.id] = monotonic()
                if job.recognize:
                    self.recognition.enqueue(item, job.session_id)
                if (self.visible and self.session_id == job.session_id
                        and self._capture_ui_epochs.get(job.placeholder.id) == self._epoch):
                    if attached:
                        self.review.select(item, readonly=job.portable)
                    self._status = "Local reference added to the conversation" if attached else "Focus saved"
                self._retire_capture(job)
            except Exception as error:
                expensive = True
                self._capture_error(job, error)
                self._retire_capture(job)
        if expensive:
            self.app._tag_host_redraw()
        if self.captures.jobs:
            self._schedule_capture_poll()

    def _retire_capture(self, job: CaptureJob) -> None:
        if self._single_capture_id == job.placeholder.id:
            self._single_capture_id = ""
        self._capture_ui_epochs.pop(job.placeholder.id, None)
        self._capture_picks.pop(job.placeholder.id, None)
        if (job.cancelled and job.metadata.get("focus_id")
                and (job.project_snapshot is None or job.project_snapshot == self.app.agent_panel.service.project_snapshot())):
            try:
                record = self.app.asset_focus.get(job.metadata["focus_id"])
                current = record.reference() if record is not None else {}
                if (current.get("focus_state") == "preparing"
                        and current.get("focus_generation") == job.metadata.get("focus_generation")):
                    self.app.asset_focus.update_reference(dict(current, focus_state="cancelled"),
                        session_id=job.session_id, attachment_id=job.placeholder.id)
            except (ValueError, RuntimeError, OSError):
                logger.debug("The cancelled focus no longer belongs to this capture", exc_info=True)
        if job.video_path:
            release_video_preview(job.video_path)
            job.video_path = ""
        self.captures.retire(job)
        self._suspended_captures.discard(job.placeholder.id)

    def _focus_changed(self, action: str, focus_id: str, metadata: dict) -> None:
        if action not in {"deleted", "undo", "redo"}:
            return
        self.app.schedule_action(lambda _context: self._apply_focus_change(action, focus_id))

    def _apply_focus_change(self, action: str, focus_id: str) -> None:
        """Bridge only editable draft tokens; sent/frozen evidence stays independent."""
        if self._closed:
            return
        panel = self.app.agent_panel
        record = self.app.asset_focus.get(focus_id)
        current = record.reference() if record is not None else None
        missing = current is None
        if missing:
            pending_capture_ids = {job.placeholder.id for job in self.captures.jobs.values()
                                   if job.metadata.get("focus_id") == focus_id}
            for session_id, transaction in tuple(panel._frozen_sends.items()):
                if transaction.state == "sent":
                    continue
                # A ready focus can share a frozen send with another pending
                # capture. Its own capture job has already retired by now.
                waiting = list(transaction.items) + list(transaction.resolved.values())
                while waiting:
                    item = waiting.pop()
                    if (item.local_reference.get("focus_id") == focus_id
                            or isinstance(item, CapturePlaceholder) and item.id in pending_capture_ids):
                        panel.cancel_local_send(session_id, "The source focus changed; review the prepared draft")
                        break
                    waiting.extend(getattr(item, "group_members", ()))
        for job in tuple(self.captures.jobs.values()):
            if missing and job.metadata.get("focus_id") == focus_id:
                self.captures.cancel(job.placeholder.id)
                if action == "deleted":
                    panel.fail_capture(job.placeholder.id, job.session_id, "The focus was deleted before its evidence was ready")
        if missing and action in {"undo", "redo", "deleted"}:
            saved = []
            for session_id in set(panel._pending_attachments) | set(panel._capture_placeholders):
                items = panel._composer_reference_items(session_id)
                removed = tuple(item for item in items if item.local_reference.get("focus_id") == focus_id)
                if not removed:
                    continue
                text = panel._input_text if session_id == panel._session_id else panel._input_drafts.get(session_id, "")
                for item in removed:
                    token = attachment_reference_token(item)
                    positions = tuple(index for index in range(len(text)) if text.startswith(token, index))
                    saved.append((session_id, deepcopy(item), positions))
                    self.recognition.cancel(item.id, session_id)
                panel._pending_attachments.setdefault(session_id, [])[:] = [item for item in panel._pending_attachments.get(session_id, ()) if item not in removed]
                panel._capture_placeholders.setdefault(session_id, [])[:] = [item for item in panel._capture_placeholders.get(session_id, ()) if item not in removed]
                updated = remove_attachment_references(text, removed)
                if session_id == panel._session_id:
                    panel._input_text = updated
                else:
                    panel._input_drafts[session_id] = updated
                panel._attachment_mentions(session_id).set_items(panel._composer_reference_items(session_id))
                panel._persist_capture_draft(session_id)
            if saved:
                self._undone_focus_references[focus_id] = saved
        elif current is not None and action in {"undo", "redo"} and focus_id in self._undone_focus_references:
            restored = self._undone_focus_references.pop(focus_id, ())
            for session_id, original, positions in restored:
                if panel.service.get_session(session_id) is None:
                    continue
                if any(item.id == original.id for item in panel._composer_reference_items(session_id)):
                    continue
                reference = dict(current, id=original.local_reference["id"])
                if original.local_reference.get("parent_attachment_id"):
                    reference["parent_attachment_id"] = original.local_reference["parent_attachment_id"]
                path = reference.get("evidence_path", "")
                if isinstance(original, PendingAttachment):
                    item = replace(original, path=path or original.path,
                                   preview_path=reference.get("preview_path", original.preview_path), local_reference=reference)
                elif path and Path(path).is_file():
                    item = PendingAttachment(id=original.id, path=path, preview_path=reference.get("preview_path", ""), local_reference=reference)
                else:
                    item = replace(original, local_reference=reference, state="failed", reason="The restored focus needs its evidence prepared again")
                target = panel._capture_placeholders if isinstance(item, CapturePlaceholder) else panel._pending_attachments
                target.setdefault(session_id, []).append(item)
                text = panel._input_text if session_id == panel._session_id else panel._input_drafts.get(session_id, "")
                token = attachment_reference_token(item)
                for position in sorted(positions or (len(text),), reverse=True):
                    index = min(position, len(text))
                    text = text[:index] + token + text[index:]
                if session_id == panel._session_id:
                    panel._input_text = text
                else:
                    panel._input_drafts[session_id] = text
                panel._attachment_mentions(session_id).set_items(panel._composer_reference_items(session_id))
                panel._persist_capture_draft(session_id)
        else:
            for session_id, items in panel._pending_attachments.items():
                changed = False
                for index, item in enumerate(items):
                    if item.local_reference.get("focus_id") != focus_id:
                        continue
                    self.recognition.cancel(item.id, session_id)
                    reference = dict(current or item.local_reference, id=item.local_reference["id"])
                    if missing:
                        for key in ("focus_id", "focus_ordinal", "focus_owner", "focus_revision", "focus_generation", "focus_state"):
                            reference.pop(key, None)
                    items[index] = replace(item, path=reference.get("evidence_path", item.path),
                        preview_path=reference.get("preview_path", item.preview_path), local_reference=normalize_local_reference(reference))
                    changed = True
                if changed:
                    panel._attachment_mentions(session_id).set_items(panel._composer_reference_items(session_id))
                    panel._persist_capture_draft(session_id)
        self._schedule_capture_poll()
        self.app._tag_host_redraw()

    def reuse_focus(self, metadata: dict, session_id: str = "", *,
                    expected_epoch: int | None = None, focus_input: bool = True) -> bool:
        panel = self.app.agent_panel
        target = session_id or panel._session_id
        if (not target or panel.service.get_session(target) is None
                or not panel.service.session_matches_current_project(target)):
            return False
        if expected_epoch is not None and expected_epoch != panel.focus_draft_epoch(target):
            return False
        focus_id, reference_id = metadata.get("focus_id", ""), metadata.get("id", "")
        previous = next((item for item in panel._pending_attachments.get(target, ())
                         if (focus_id and item.local_reference.get("focus_id") == focus_id)
                         or (not focus_id and reference_id and item.local_reference.get("id") == reference_id)), None)
        if previous is None:
            reference = deepcopy(metadata)
            reference["id"] = uuid4().hex
            path = reference.get("evidence_path") or reference.get("preview_path", "")
            if not path:
                self.app.push_warning_message(_T("This focus has no prepared evidence; sample its location again"))
                return False
            previous = PendingAttachment(path=path, preview_path=reference.get("preview_path", ""), local_reference=reference)
            # Inserting a mention normally asks for composer focus. Tool
            # reuse keeps the existing request, even for a new draft tag.
            if not panel.add_local_reference(previous, target, focus_input=focus_input):
                return False
        else:
            editor = panel._attachment_mentions(target)
            token = "[[attachment:" + previous.id + "]]"
            text = panel._input_text if panel._session_id == target else panel._input_drafts.get(target, "")
            index = text.find(token)
            if index < 0:
                text = editor.insert(text, (previous,), editor.cursor_raw)
                if panel._session_id == target:
                    panel._input_text = text
                else:
                    panel._input_drafts[target] = text
            else:
                editor.pending_cursor = editor.cursor_raw = index + len(token)
            panel._persist_capture_draft(target)
        if focus_input and panel._session_id == target:
            panel._focus_input = True
        return True

    def capture_region(self, *, point: tuple[float, float] | None = None,
                       rect: tuple[float, float, float, float] | None = None) -> None:
        if self._read_only or not self._session_valid() or not self.source_path:
            return
        self.mode = "region" if rect is not None else "point"
        self.point, self.region = point, rect
        self._error = ""
        self._status = "Preparing local reference"
        metadata = dict(self.metadata, kind=self.mode)
        if point is not None:
            metadata["point"] = list(point)
        if rect is not None:
            metadata["rect"] = list(rect)
        # A portable picture reference always joins the draft; markers follow the global switch.
        attach = self._portable or self.recognition.settings.read().auto_insert
        self.capture_frozen_job(self.source_path, metadata, point=point, rect=rect, session_id=self.session_id,
                                expected_revision=self._image_revision, attach_to_draft=attach, portable=self._portable)

    def capture_frozen(self, path: str, metadata: dict, *, point: tuple[float, float] | None,
                       rect: tuple[float, float, float, float] | None = None, label: str = "",
                       session_id: str = "", expected_revision: str = "", portable: bool = False) -> bool:
        return self.capture_frozen_job(path, metadata, point=point, rect=rect, label=label,
            session_id=session_id, expected_revision=expected_revision, portable=portable) is not None

    def _capture_directory(self, job: CaptureJob) -> str:
        if not job.portable:
            return self._ensure_directory()
        directory = self.app.agent_panel._history_composer().reference_directory(job.session_id) / job.placeholder.id
        directory.mkdir(parents=True, exist_ok=True)
        return str(directory)

    def capture_frozen_job(self, path: str, metadata: dict, *, point: tuple[float, float] | None,
                       rect: tuple[float, float, float, float] | None = None, label: str = "",
                       session_id: str = "", expected_revision: str = "",
                       attach_to_draft: bool = True, draft_epoch: int | None = None,
                       portable: bool = False, focus_input: bool = True) -> CaptureHandle | None:
        """Adopt a frozen discovery result through the ordinary capture boundary.

        ``focus_input=False`` (the samplers) leaves the keyboard where it is.
        """
        target = session_id or self.app.agent_panel._session_id
        if self._closed or not path or self.app.agent_panel.service.get_session(target) is None:
            return None
        metadata = self._portable_metadata(metadata) if portable else deepcopy(metadata)
        metadata.update(kind="region" if rect is not None else metadata.get("kind", "point"))
        if point is not None:
            metadata["point"] = list(point)
        if rect is not None:
            metadata["rect"] = list(rect)
        if label:
            origin = metadata.get("label_origin") or "manual"
            metadata.update(label=label[:24], label_origin="auto" if origin == "automatic" else origin)
        # The same screen pixel must resolve to the existing draft focus before
        # any GPU capture, decoding, disk writes or model request is queued.
        fields = ("source_path", "source_kind", "source_revision", "source_object_id", "source_scene_id",
                  "source_file_id", "parent_attachment_id", "video_frame", "video_time", "kind")
        normalized = normalize_local_reference(metadata)
        for previous in self.app.agent_panel._pending_attachments.get(target, ()):
            reference = previous.local_reference
            if (not reference or reference.get("sample_reference")
                    or any(reference.get(key) != normalized.get(key) for key in fields)):
                continue
            coordinates, expected = (reference.get("rect"), rect) if rect is not None else (reference.get("point"), point)
            if coordinates is None or expected is None or len(coordinates) != len(expected):
                continue
            if all(abs(a - b) <= 1e-5 for a, b in zip(coordinates, expected)):
                self.review.select(previous, readonly=portable)
                self._added_count += 1
                self._reveal_composer()
                self._status = "Local reference added to the conversation"
                if attach_to_draft and (draft_epoch is None or draft_epoch == self.app.agent_panel.focus_draft_epoch(target)):
                    self.reuse_focus(reference, target, focus_input=False)
                return CaptureHandle(previous.id, target, self.app.agent_panel.focus_draft_epoch(target), existing_focus_id=reference.get("focus_id", ""))
        job = self._reserve_capture(metadata, target, file_id=metadata.get("source_file_id", ""),
            attach_to_draft=attach_to_draft, draft_epoch=draft_epoch, portable=portable, focus_input=focus_input)
        if job is None:
            return None
        job.recognize = not (label or metadata.get("label_origin") == "manual")
        self._retry_sources[job.placeholder.id] = (path, point, rect, expected_revision)
        def prepare(context: bpy.types.Context) -> None:
            if self._capture_alive(job):
                try:
                    if not job.portable:
                        self._bind_capture_reference(job, self.app.asset_focus.reserve_reference(job.metadata,
                            session_id=job.session_id, attachment_id=job.placeholder.id))
                    self.captures.submit(job, create_region_snapshot, path,
                        self._capture_directory(job), point=point, rect=rect, expected_revision=expected_revision)
                except Exception as error:
                    self._capture_error(job, error)
        self.app.schedule_action(prepare)
        return CaptureHandle(job.placeholder.id, target, job.draft_epoch, job)

    def _capture_pick(self, context: bpy.types.Context, pick: ScenePick) -> None:
        result = capture_scene_reference(context, pick, self._ensure_directory())
        self.metadata = result.metadata
        self.source_path = result.image_path
        self._marker = pick.world_position
        self._marker_until = monotonic() + 8.0
        if self._scene_region is not None:
            self.metadata.update(kind="region", rect=list(self._scene_region))
            self._submit("capture", create_region_snapshot, result.image_path,
                         self._ensure_directory(), point=result.image_point if self.metadata.get("source_kind") == "model" else None,
                         rect=self._scene_region)
        elif self.mode == "region" and self.metadata.get("source_kind") in {"image", "video"}:
            self.point = result.image_point
            self._load_image(result.image_path)
        else:
            self._submit("capture", create_region_snapshot, result.image_path,
                         self._ensure_directory(), point=result.image_point)

    @property
    def owns_scene_release(self) -> bool:
        """Keep a consumed press paired even after cancellation or tool exit."""
        return self._scene_release_pending

    def clear_scene_release(self) -> None:
        self._scene_release_pending = False

    def clear_sampling_cursor(self) -> None:
        self._sampling_pointer = None

    def end_navigation(self) -> None:
        self._navigating = False

    @property
    def owns_pointer_gesture(self) -> bool:
        return self._scene_press or self._press is not None

    def cancel_pointer_gesture(self) -> None:
        """Cancel only unfinished pointer input, never an accepted capture."""
        gesture, self._scene_gesture = self._scene_gesture, None
        if gesture is not None and gesture["pick"] is not None and gesture["pick"].video_preview_path:
            release_video_preview(gesture["pick"].video_preview_path)
        if self._preview_gesture is not None:
            self.point, self.region = self._preview_gesture["previous"]
        self._press = None
        self._preview_gesture = None
        self._scene_press = False
        self._scene_origin = self._scene_region = None

    @staticmethod
    def _scene_view_signature(context) -> tuple:
        region = context.region
        view = context.region_data
        return (context.scene, region.as_pointer(), region.width, region.height,
                tuple(tuple(row) for row in view.view_matrix),
                tuple(tuple(row) for row in view.window_matrix), context.scene.frame_current)

    def _update_scene_gesture(self, point: tuple[float, float]) -> None:
        gesture = self._scene_gesture
        if gesture is None:
            return
        gesture["point"] = point
        gesture["dragged"] = gesture["dragged"] or moved(self._scene_origin, point, drag_threshold())
        if gesture["pick"] is None:
            # A box started beside the object: the object it covers most, among those frozen at press.
            if gesture["dragged"]:
                gesture["target"] = box_target(box_rect(self._scene_origin, point), gesture["candidates"])
            self.app._tag_host_redraw()
            return
        if gesture["dragged"] and gesture.get("projection_error"):
            raise ValueError(gesture["projection_error"])
        projection = gesture["projection"]
        if projection is not None and gesture["dragged"]:
            endpoint = projection.image_point(point)
            self._scene_region = bounded_region(gesture["pick"].image_point, endpoint, projection.image_size)
        elif gesture["dragged"] and gesture["pick"].local_reference.get("source_kind") == "model":
            size = tuple(gesture["pick"].local_reference["view"]["viewport_size"])
            self._scene_region = viewport_region(self._scene_origin, point, size)
        self.app._tag_host_redraw()

    def _free_box_pick(self, context, gesture: dict) -> tuple[ScenePick, tuple[float, float, float, float]]:
        """A box started beside the object: a surface point of the object it covers most, and its region.

        A model's region is the box clipped to the object's screen rectangle; a
        board's is the box mapped onto its picture, which clamps it to the image.
        """
        if self._scene_view_signature(context) != gesture["view"]:
            raise ValueError("The source view changed before capture; sample it again")
        box = box_rect(self._scene_origin, gesture["point"])
        target = box_target(box, gesture["candidates"])
        if target is None:
            raise ValueError("No model or board in the box")
        clip = clip_rect(box, target.rect) or box
        pick = None
        for sample in box_samples(clip):
            try:
                found = pick_scene_reference(context, sample, material=self.mode == "material")
            except ValueError:
                continue
            if found.local_reference.get("source_object") == target.name:
                pick = found
                break
            if found.video_preview_path:
                release_video_preview(found.video_preview_path)
        if pick is None:
            raise ValueError("No model or board in the box")
        try:
            projection = frozen_board_projection(context, pick)
            if projection is not None:
                region = bounded_region(projection.image_point(box[:2]), projection.image_point(box[2:]),
                                        projection.image_size)
            else:
                region = viewport_region(clip[:2], clip[2:], tuple(pick.local_reference["view"]["viewport_size"]))
        except ValueError:
            if pick.video_preview_path:
                release_video_preview(pick.video_preview_path)
            raise
        return pick, region

    def _commit_scene_gesture(self, context, *, keep: bool = False) -> None:
        """``keep`` (Shift at press or release) continues sampling; otherwise the tool ends.

        Sampling never moves the keyboard: the draft shows the new mention, while
        Escape and Blender's shortcuts keep working until the user clicks into it.
        """
        gesture = self._scene_gesture
        if gesture is None:
            return
        placement = self._placement
        if placement is not None:
            # A placement is one new marker with the part's own name, never a reused focus.
            keep = False
            if gesture["pick"] is None:
                self.cancel_pointer_gesture()
                self._fail(ValueError("Click the object itself to place this part"))
                return
        elif not gesture["dragged"] and gesture["focus_ids"]:
            self.cancel_pointer_gesture()
            identifiers = gesture["focus_ids"]
            # A click on an existing focus reuses it rather than sampling again.
            if self.app.asset_focus_overlay.activate_ids(identifiers) and len(identifiers) == 1:
                self._added_count += 1
                self._reveal_composer()
                if keep:
                    self._kept_samples += 1
                else:
                    label = self.app.asset_focus_overlay.focus_label(identifiers[0])
                    self._farewell = ("", self.session_id, "@" + label if label else "", monotonic() + 2.)
                    self._farewell_marked, self._farewell_focus = False, ""
                    self.stop_picking()
            return
        if gesture["pick"] is None:
            # A press beside the object: a click explains how to start a box there, a box samples its object.
            if not gesture["dragged"]:
                self.cancel_pointer_gesture()
                self._fail(ValueError("No visible model or board at this point"),
                           detail="Drag from empty space to select a box")
                return
            try:
                gesture["pick"], self._scene_region = self._free_box_pick(context, gesture)
            except ValueError as error:
                self.cancel_pointer_gesture()
                self._fail(error)
                return
        # Transfer the retained frame to the capture job before clearing input.
        pick, region = gesture["pick"], self._scene_region
        self._scene_gesture = None
        self.cancel_pointer_gesture()
        try:
            if self._scene_view_signature(context) != gesture["view"]:
                raise ValueError("The source view changed before capture; sample it again")
            metadata = dict(pick.local_reference)
            if region is not None:
                metadata.update(kind="region", rect=list(region))
            if pick.image_point is not None:
                metadata["point"] = list(pick.image_point)
            if placement is not None:
                metadata.update(label=placement[0][:24], label_origin="manual")
            # Sampling follows "Add recognition results to the chat"; off, the sample is only marked.
            attach = placement[2] if placement is not None else self.recognition.settings.read().auto_insert
            job = self._reserve_capture(metadata, gesture["session_id"],
                                        file_id=metadata.get("source_file_id", ""),
                                        attach_to_draft=attach,
                                        draft_epoch=gesture["draft_epoch"], focus_input=False,
                                        reveal=placement is None)
            if job is None:
                if pick.video_preview_path:
                    release_video_preview(pick.video_preview_path)
                return
        except Exception as error:
            if pick.video_preview_path:
                release_video_preview(pick.video_preview_path)
            self._fail(error)
            return
        job.video_path = pick.video_preview_path
        if placement is not None:
            # The part already has its name; placing it never asks the model again.
            job.recognize = False
            self._placement, self._placed = None, placement[0]
            placement[1](CaptureHandle(job.placeholder.id, job.session_id, job.draft_epoch, job))
        if keep:
            self._kept_samples += 1
        else:
            self._single_capture_id = job.placeholder.id
            self._farewell = (job.placeholder.id, job.session_id, "", float("inf"))
            self._farewell_marked, self._farewell_focus = not job.attach_to_draft, ""
        self._marker, self._marker_until = pick.world_position, monotonic() + .6

        def capture(context: bpy.types.Context) -> None:
            if not self._capture_alive(job):
                self.captures.cancel(job.placeholder.id)
                return
            try:
                if self._scene_view_signature(context) != gesture["view"]:
                    raise ValueError("The source view changed before capture; sample it again")
                self._bind_capture_reference(job, self.app.asset_focus.reserve_reference(job.metadata, session_id=job.session_id,
                                                                     attachment_id=job.placeholder.id))
                if pick.video_preview_path and not video_preview_ready(pick.video_preview_path):
                    self._capture_picks[job.placeholder.id] = (pick, region)
                else:
                    self._prepare_pick_job(context, job, pick, region)
            except Exception as error:
                self._capture_error(job, error)
        self.app.schedule_action(capture)

    def handle_event(self, context: bpy.types.Context, event: bpy.types.Event, *, ui_blocked: bool) -> bool:
        if event.type == "LEFTMOUSE" and event.value == "RELEASE" and self._scene_release_pending:
            self.clear_scene_release()
            if not self.visible or not self._scene_press:
                return True
        if not self.visible:
            return False
        # Every Blender event carries its modifiers, including those over the preview window.
        self._shift_held = bool(event.shift)
        if event.type == "WINDOW_DEACTIVATE":
            self.clear_scene_release()
            self.close()
            return False
        if self.app.overlay_manager.native_popup_active:
            self.clear_sampling_cursor()
            self.cancel_pointer_gesture()
            return False
        if self._read_only and event.type == "LEFTMOUSE" and event.value == "PRESS" and self.rect is not None:
            if not self.hit_test(self.app.event_imgui_mouse_position(event)):
                self.close()
                return False
        if event.type == "ESC" and self.app.owns_text_keyboard() and not self.owns_pointer_gesture:
            return False
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            if self.owns_pointer_gesture:
                self.cancel_pointer_gesture()
                self.app._tag_host_redraw()
            else:
                self.close()
            return True
        if (
            not self.scene_picking
            or self.app.image_edit.visible
        ):
            return False
        if ui_blocked:
            self.clear_sampling_cursor()
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM", "NDOF_MOTION"}:
            self.clear_sampling_cursor()
            if event.type == "MIDDLEMOUSE":
                self._navigating = event.value != "RELEASE"
            self.cancel_pointer_gesture()
            return False
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"} and not ui_blocked and not self._navigating:
            self._sampling_pointer = (float(event.mouse_region_x), float(event.mouse_region_y))
            self._refresh_pointer_target(self.app.event_imgui_mouse_position(event))
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            self.clear_scene_release()
            if ui_blocked:
                return False
            self._scene_release_pending = True
            if self._single_capture_id:
                return True
            self.cancel_pointer_gesture()
            point = (float(event.mouse_region_x), float(event.mouse_region_y))
            pick = None
            focus_ids = self.app.asset_focus_overlay.focus_ids_at(self.app.event_imgui_mouse_position(event))
            try:
                view = self._scene_view_signature(context)
                # PRESS is already on Blender's main thread. Freeze once here;
                # motion uses the frozen mapping and never scans/raycasts again.
                try:
                    pick = pick_scene_reference(context, point, material=self.mode == "material")
                except ValueError:
                    # Beside the object a press may start a box; placing a part needs the object itself.
                    if not focus_ids and self._placement is not None:
                        raise
                projection_error = ""
                try:
                    projection = frozen_board_projection(context, pick) if pick is not None else None
                except ValueError as error:
                    # Point sampling remains valid on edited/non-planar boards;
                    # only reject the gesture if it actually becomes a box.
                    projection, projection_error = None, str(error)
                self._scene_gesture = dict(pick=pick, projection=projection, point=point,
                                          view=view, dragged=False, session_id=self.session_id, focus_ids=focus_ids,
                                          projection_error=projection_error, shift=bool(event.shift),
                                          draft_epoch=self.app.agent_panel.focus_draft_epoch(self.session_id),
                                          # Without an object under the press, the objects a box may select.
                                          candidates=box_candidates(context) if pick is None else (), target=None)
                self._scene_press, self._scene_origin = True, point
                self._error = ""
            except Exception as error:
                if pick is not None and pick.video_preview_path:
                    release_video_preview(pick.video_preview_path)
                self._fail(error)
            return True
        if self._scene_press and event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "LEFTMOUSE"}:
            try:
                if self._scene_view_signature(context) != self._scene_gesture["view"]:
                    raise ValueError("The source view changed before capture; sample it again")
                self._update_scene_gesture((float(event.mouse_region_x), float(event.mouse_region_y)))
                if event.type == "LEFTMOUSE" and event.value == "RELEASE":
                    # A panel or another object under release never replaces
                    # the image selected at press; its coordinates are clamped.
                    self._commit_scene_gesture(context, keep=self._scene_gesture["shift"] or bool(event.shift))
            except Exception as error:
                self.cancel_pointer_gesture()
                self._fail(error)
            return True
        return False

    def focus(self, metadata: dict) -> None:
        value = normalize_local_reference(metadata)
        if not value:
            return

        def locate(context: bpy.types.Context) -> None:
            if value.get("source_object_id"):
                success, reason = focus_scene_reference(context, value)
                if not success:
                    self.app.push_warning_message(_T(reason))
                else:
                    self.hover(value)
                    self._hover_until = monotonic() + 3.0
                return
            path = value.get("context_path", "")
            if path and Path(path).is_file():
                panel = self.app.agent_panel
                if self._start(panel._session_id):
                    self._read_only = True
                    self.metadata = value
                    self._load_image(path)
                    self._status = "Frozen reference context"
        self.app.schedule_action(locate)

    def hover(self, metadata: dict) -> None:
        """A cached visual hint only; no filesystem or Blender mutations in draw."""
        if metadata.get("focus_id"):
            self.app.asset_focus.highlight(metadata["focus_id"])
            return
        self._hover_reference = metadata
        self._hover_until = monotonic() + .12
        key = (metadata.get("source_file_id", ""), metadata.get("source_object_id", ""))
        if key == self._hover_key:
            return
        self._hover_key = key
        self._hover_object = None

        def resolve(context: bpy.types.Context) -> None:
            if key != self._hover_key or not key[1] or key[0] != document_id(create=False):
                return
            if str(context.scene.get(SCENE_ID_PROP, "")) != metadata.get("source_scene_id", ""):
                return
            self._hover_object = IDENTITIES.ensure(context.scene.objects, OBJECT_ID_PROP).get(key[1])
        self.app.schedule_action(resolve)

    def close(self) -> None:
        placement, self._placement = self._placement, None
        if placement is not None:
            placement[1](None)
        self.review.close()
        if self._layout_begun:
            if self.scene_picking and self._added_count:
                # References were added: stay on the draft instead of restoring.
                self.app.keep_local_reference_layout()
            else:
                self.app.end_local_reference_layout()
        self._layout_begun = False
        self._epoch += 1
        self._poll_scheduled_epoch = None
        self._hover_key = None
        self._hover_object = None
        self._hover_reference = {}
        self.visible = self.scene_picking = False
        self._single_capture_id = ""
        self._navigating = False
        self.clear_sampling_cursor()
        self.rect = None
        self.layout_rects.clear()
        self.cancel_pointer_gesture()
        self._release_video(deferred=True)
        if self._future is not None:
            self._future.cancel()
            self._future = None
        self.source_path = self.preview_path = ""
        self.metadata = {}
        self.point = self.region = None
        self._image_revision = ""
        self._source_scene = None
        self._portable = False
        self._project_snapshot = None
        self._queued_capture = False
        self.anchor = None
        self.app.overlay_manager.invalidate_owner("local:reference")

    def stop_picking(self) -> None:
        """Release the tool without cancelling accepted jobs or focusing text.

        CaptureQueue and LocalRecognitionQueue own accepted work independently
        from this dialog. close() only retires dialog preparation/preview work.
        """
        self.close()

    def finish(self) -> None:
        self.stop_picking()

    def discovery_source(self) -> dict:
        return {"path": self.source_path, "metadata": deepcopy(self.metadata), "session_id": self.session_id}

    def shutdown(self) -> None:
        self.app.agent_panel.flush_local_reference_drafts()
        self.captures.shutdown()
        for job in tuple(self.captures.jobs.values()):
            if job.video_path and job.future is not None and not job.future.done():
                path, job.video_path = job.video_path, ""
                job.future.add_done_callback(lambda _future, value=path: release_video_preview(value))
            self._retire_capture(job)
        self.recognition.shutdown()
        self.review.shutdown()
        self._release_video()
        self.close()
        for paths in self._pending_video_releases.values():
            for path in paths:
                release_video_preview(path)
        self._pending_video_releases.clear()
        self._failed_captures.clear()
        self._retry_sources.clear()
        self._closed = True
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def hit_test(self, position: tuple[float, float] | None) -> bool:
        if position is None or self.rect is None:
            return False
        x, y, w, h = self.rect
        return x <= position[0] <= x + w and y <= position[1] <= y + h

    def _sampling_controls_height(self, available: float, unit: float) -> float:
        return self._header_height + 6 * unit

    def _draw_sampling_controls(self, unit: float, available: float) -> bool:
        """The preview sampler's header: no modes; Discover is a header action."""
        start = tuple(imgui.get_cursor_screen_pos())
        actions = () if self._portable else (
            PanelHeaderAction("discover", "material_symbols/auto_awesome", "Auto-discover parts"),)
        header = draw_panel_header(self.app.font_manager, self._header_state, "LocalSamplingHeader",
                                   "Local recognition", "material_symbols/dropper_eye", compact=True,
                                   actions=actions, close_tooltip="Stop sampling (Esc)")
        tx, ty, tw, th = header.title_rect
        self._header_height = th
        self.layout_rects["tool_state"] = ((tx, ty), (tx + tw, ty + th))
        cx, cy, cw, ch = header.close_rect
        self.layout_rects["close"] = ((cx, cy), (cx + cw, cy + ch))
        for key, (ax, ay, aw, ah) in header.action_rects.items():
            self.layout_rects[key] = ((ax, ay), (ax + aw, ay + ah))
        if header.action == "discover":
            self.app.focus_discovery.open()
        if header.closed:
            self.stop_picking()
            return True
        imgui.set_cursor_screen_pos((start[0], ty + th + 6 * unit))
        return False

    def _hint_spec(self) -> SamplingHintSpec | None:
        """What the hint beside the rail says now; a single sample's confirmation outlives the tool."""
        now = monotonic()
        attachment_id, session_id, label, until = self._farewell
        farewell = bool((attachment_id or label) and now < until)
        if not self.visible:
            return self._farewell_spec() if farewell else None
        if not self.scene_picking or self._read_only or self.app._scene_action_rail_popup:
            return None
        discover = "" if self._placement is not None else _T("Auto-discover parts")
        message, error_until = self._hint_error
        if message and now < error_until:
            return SamplingHintSpec(SamplingHintState.ERROR, _T(message),
                                    "· " + _T(self._hint_detail) if self._hint_detail else "",
                                    discover_label=discover, show_close=True)
        if self._single_capture_id and farewell:
            return self._farewell_spec()
        if self._placement is not None:
            return SamplingHintSpec(SamplingHintState.IDLE,
                                    _T("Click the object to place “{label}”").format(label=self._placement[0]),
                                    "· " + _T("Esc cancels"), show_close=True)
        if self._scene_gesture is not None and self._scene_gesture["dragged"]:
            return SamplingHintSpec(SamplingHintState.DRAGGING, _T("Release to finish the selection"),
                                    "· " + _T("Right-click cancels"))
        if self._kept_samples:
            return SamplingHintSpec(SamplingHintState.CONTINUOUS,
                                    _T("Sampled {count}").format(count=self._kept_samples),
                                    "· " + _T("Keep clicking, Esc finishes"), discover_label=discover, show_close=True)
        return SamplingHintSpec(SamplingHintState.IDLE, _T("Click a spot or drag to select"),
                                "· " + _T("Shift: continuous"), discover_label=discover, show_close=True)

    def _farewell_spec(self) -> SamplingHintSpec:
        attachment_id, session_id, label, _until = self._farewell
        if self._placed:
            return SamplingHintSpec(SamplingHintState.DONE, _T("Placed on the object"), "", self._placed)
        if self._farewell_marked:
            return self._marked_spec(attachment_id)
        panel = self.app.agent_panel
        item = next((value for value in panel._composer_reference_items(session_id)
                     if value.id == attachment_id), None) if attachment_id else None
        recognizing = item is not None and self.recognition_status(item, session_id) in {"preparing", "queued", "running"}
        return SamplingHintSpec(SamplingHintState.DONE, _T("Added to the conversation"),
                                "· " + _T("Recognizing") if recognizing else "",
                                attachment_reference_label(item, translate=_T) if item is not None else label)

    def _marked_spec(self, attachment_id: str) -> SamplingHintSpec:
        """A sample that only marks the object: its marker's label, and how to add it to the chat."""
        job = self.captures.jobs.get(attachment_id)
        if job is not None:
            self._farewell_focus = job.metadata.get("focus_id", "") or self._farewell_focus
        record = next((value for value in self.app.asset_focus.snapshot if value.id == self._farewell_focus),
                      None) if self._farewell_focus else None
        if record is not None:
            chip = f"#{record.display_ordinal} · {record.metadata.get('label', '')}"
        else:
            chip = job.metadata.get("label", "") if job is not None else ""
        return SamplingHintSpec(SamplingHintState.MARKED, _T("Marked on the object"),
                                "· " + _T("Click the marker to add it to the chat"), chip)

    def _draw_scene_hint(self, unit: float) -> None:
        spec = self._hint_spec()
        if spec is None:
            return
        app = self.app
        safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
        anchor, side = app._scene_local_recognition_anchor or (None, "RIGHT")
        size = sampling_hint_size(spec, unit=unit)
        position = sampling_hint_position(size, anchor, side, app._scene_asset_handle_rect,
                                          (safe.x_min, safe.y_min, safe.x_max, safe.y_max),
                                          gap=8 * unit, top=70 * unit)
        imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
        imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        flags = (imgui.WindowFlags.NO_DECORATION | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_MOVE
                 | imgui.WindowFlags.NO_BACKGROUND | imgui.WindowFlags.NO_SCROLLBAR
                 | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_NAV)
        try:
            shown = imgui.begin("##LocalSamplingHint", False, flags)[0]
            try:
                if not shown:
                    return
                if self.visible:
                    # Only the live tool's hint takes input; a confirmation is passive.
                    self.rect = (*position, *size)
                    app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner="local:reference")
                result = draw_sampling_hint("##LocalSamplingHint", spec, unit=unit)
                self.layout_rects["hint"] = result.rect
                for key, rect in (("discover", result.discover_rect), ("close", result.close_rect)):
                    if rect is not None:
                        self.layout_rects[key] = rect
                if result.discover:
                    self.stop_picking()
                    app.focus_discovery.open()
                elif result.close:
                    self.stop_picking()
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var()

    def _refresh_pointer_target(self, position: tuple[float, float] | None) -> None:
        """The pointer label says whether a click samples or reuses an existing focus."""
        overlay = self.app.asset_focus_overlay
        self._pointer_on_delete = bool(overlay.delete_hit_test(position))
        identifiers = () if self._pointer_on_delete else overlay.focus_ids_at(position)
        self._pointer_focus_label = overlay.focus_label(identifiers[0]) if len(identifiers) == 1 else ""

    def _pointer_spec(self) -> SamplingPointerSpec:
        message, until = self._pointer_error
        if message and monotonic() < until:
            return SamplingPointerSpec(SamplingPointerKind.ERROR, _T(message))
        gesture = self._scene_gesture
        if gesture is not None and gesture["dragged"]:
            if gesture["pick"] is None:
                target = gesture["target"]
                if target is None:
                    return SamplingPointerSpec(SamplingPointerKind.ERROR, _T("No model or board in the box"))
                return SamplingPointerSpec(SamplingPointerKind.SAMPLE,
                                           _T("Select in “{name}”").format(name=target.name))
            return SamplingPointerSpec(SamplingPointerKind.SAMPLE, _T("Select area"))
        if self._pointer_focus_label:
            return SamplingPointerSpec(SamplingPointerKind.REUSE,
                                       _T("Reference “{label}”").format(label=self._pointer_focus_label))
        if self._shift_held:
            return SamplingPointerSpec(SamplingPointerKind.CONTINUOUS, _T("Continuous sampling"))
        return SamplingPointerSpec(SamplingPointerKind.SAMPLE, _T("Sample this spot"))

    def _draw_scene_feedback(self, unit: float) -> None:
        """Pointer label, box outline and the brief pulse where a sample landed."""
        if (self._sampling_pointer is not None and not self.app.overlay_manager.native_popup_active
                and not self._single_capture_id):
            pointer = self.app.region_to_imgui_position(self._sampling_pointer)
            # A bubble can appear under a still pointer once its sample lands.
            self._refresh_pointer_target(pointer)
            # Decoration only: Blender keeps its own cursor and navigation owner;
            # native-region routing clears the pointer before buttons receive input.
            if not self._pointer_on_delete and not self.app.any_hovered() and not self.hit_test(pointer):
                draw_sampling_pointer(imgui.get_foreground_draw_list(), pointer, self._pointer_spec(),
                                      tuple(imgui.get_io().display_size), unit=unit)
        gesture = self._scene_gesture
        if gesture is not None and gesture["pick"] is None and gesture["dragged"]:
            self._draw_free_box(gesture, unit)
        if self._scene_gesture is not None and self._scene_region is not None:
            projection = self._scene_gesture["projection"]
            try:
                if projection is not None:
                    outline = projection.outline(self._scene_region)
                else:
                    size = tuple(self._scene_gesture["pick"].local_reference["view"]["viewport_size"])
                    outline = viewport_outline(self._scene_region, size)
                corners = tuple(self.app.region_to_imgui_position(point) for point in outline)
                dl = imgui.get_foreground_draw_list()
                color = imgui.get_color_u32(get_theme().palette.accent)
                for index, corner in enumerate(corners):
                    dl.add_line(corner, corners[(index + 1) % 4], color, 2 * unit)
                    dl.add_circle_filled(corner, 3 * unit, color)
            except ValueError:
                pass
        if self._marker is not None and monotonic() < self._marker_until:
            context = self.app.context
            pixel = location_3d_to_region_2d(context.region, context.region_data, Vector(self._marker))
            if pixel is not None:
                point = self.app.region_to_imgui_position((pixel.x, pixel.y))
                age = max(0., .6 - (self._marker_until - monotonic()))
                pulse = max(0., 1. - age / .45)
                imgui.get_foreground_draw_list().add_circle(point, (10 + 10 * pulse) * unit,
                    imgui.get_color_u32(get_theme().palette.accent), thickness=2 * unit)

    def _draw_free_box(self, gesture: dict, unit: float) -> None:
        """A box started beside the object, and the object it would select outlined; red when it covers none."""
        palette = get_theme().palette
        dl = imgui.get_foreground_draw_list()
        to_imgui = self.app.region_to_imgui_position
        target = gesture["target"]
        if target is not None:
            left, bottom, right, top = target.rect
            dl.add_rect(to_imgui((left, top)), to_imgui((right, bottom)), imgui.get_color_u32(palette.warning),
                        8 * unit, 0, 2.5 * unit)
        left, bottom, right, top = box_rect(self._scene_origin, gesture["point"])
        lo, hi = to_imgui((left, top)), to_imgui((right, bottom))
        color = palette.accent if target is not None else palette.danger
        dl.add_rect_filled(lo, hi, imgui.get_color_u32((*color[:3], .12)))
        dl.add_rect(lo, hi, imgui.get_color_u32(color), 0, 0, 2 * unit)

    def draw(self) -> None:
        self.rect = None
        self.layout_rects.clear()
        self._draw_hover()
        unit = ui_unit(self.app.screen_scale)
        if not self.visible:
            self._draw_scene_hint(unit)
            return
        if not self._session_valid():
            self.close()
            return
        if self.scene_picking and not self._read_only:
            # Scene sampling has no window: a hint beside the rail and a pointer label.
            self._draw_scene_hint(unit)
            self._draw_scene_feedback(unit)
            return
        safe = get_viewport_safe_rect(self.app.screen_width, self.app.screen_height, self.app.screen_scale)
        inspector = self._read_only
        width = min((500 if inspector else 820) * unit, safe.width - 16 * unit)
        # The body keeps its panel-unit size below the header's actual height and gap.
        header_space = self._sampling_controls_height(max(1., width - 32 * unit), unit)
        natural_height = ((172 + self.review.height) if inspector else 608) * unit + header_space
        height = min(natural_height, safe.height - 24 * unit)
        if min(width, height) <= 0:
            return
        if inspector and self.anchor is not None:
            lo, hi = self.anchor
            x = max(safe.x_min + 8 * unit, min(lo[0], safe.x_max - width - 8 * unit))
            y = lo[1] - height - 8 * unit
            if y < safe.y_min:
                y = hi[1] + 8 * unit
            y = max(safe.y_min + 8 * unit, min(y, safe.y_max - height - 8 * unit))
            position = (x, y)
        else:
            position = (safe.x_min + (safe.width - width) * .5, safe.y_min + (safe.height - height) * .5)
        imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (16 * unit, 12 * unit))
        flags = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_SAVED_SETTINGS |
                 imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE | imgui.WindowFlags.NO_BACKGROUND)
        try:
            shown = imgui.begin("##LocalReferenceTool", False, flags)[0]
            try:
                self.rect = (*imgui.get_window_pos(), *imgui.get_window_size())
                self.app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner="local:reference")
                dl = imgui.get_window_draw_list()
                draw_framed_surface(dl, position, (position[0] + width, position[1] + height), unit=unit)
                if not shown:
                    return
                available = imgui.get_content_region_avail()[0]
                start = imgui.get_cursor_screen_pos()
                if inspector:
                    item = self.review.item
                    ordinal = item.local_reference.get("focus_ordinal", 0) if item is not None else 0
                    title = _T("Focus #{number}").format(number=ordinal) if ordinal else _T("Local reference")
                    header = draw_panel_header(self.app.font_manager, self._header_state, "LocalReferenceHeader",
                                               title, "material_symbols/dropper_eye", compact=True)
                    self._header_height = header.title_rect[3]
                    self.layout_rects["close"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
                    if header.closed:
                        self.finish()
                        return
                    imgui.set_cursor_screen_pos((start[0], header.title_rect[1] + header.title_rect[3] + 6 * unit))
                    self._draw_image(unit, 142 * unit)
                    self.review.draw(unit, available)
                else:
                    if self._draw_sampling_controls(unit, available):
                        return
                    self._draw_image(unit, height - controls_height - 80 * unit)
                    if not self.visible:
                        return
                    self._draw_pick_status(unit, available)
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var()
            scope.pop()

    def _draw_pick_status(self, unit: float, available: float) -> None:
        if self._error:
            label = _T(self._error)
        elif self._single_capture_id:
            label = _T("Preparing the sample; normal controls resume shortly")
        elif self._kept_samples:
            label = (_T("Sampled {count}").format(count=self._kept_samples) + " · "
                     + _T("Keep clicking, Esc finishes"))
        else:
            label = _T("Click a spot or drag to select") + " · " + _T("Shift: continuous")
        lo = tuple(imgui.get_cursor_screen_pos())
        self.layout_rects["status"] = (lo, (lo[0] + available, lo[1] + 32 * unit))
        scene_label(imgui.get_window_draw_list(), lo, (lo[0] + available, lo[1] + 32 * unit),
                    label, unit=unit, size=16, color=get_theme().palette.danger if self._error else get_theme().palette.text_muted)
        imgui.invisible_button("##LocalPickStatus", (available, 32 * unit))
        if imgui.is_item_hovered():
            request_item_tooltip(label + "\n" + _T("Uses the selected vision model; provider usage charges may apply"))

    def _draw_hover(self) -> None:
        value = self._hover_reference
        if monotonic() > self._hover_until or not value.get("source_object_id"):
            return
        context = self.app.context
        obj = self._hover_object
        if obj is None or "local_position" not in value or str(context.scene.get(SCENE_ID_PROP, "")) != value.get("source_scene_id"):
            return
        # The backend validates identity on focus. Never target a same-name
        # replacement merely for a hover cue.
        try:
            if value.get("source_object_id") != str(obj.get(OBJECT_ID_PROP, "")) or context.scene.objects.get(obj.name) is not obj:
                return
            world = obj.matrix_world @ Vector(value["local_position"])
        except (ReferenceError, RuntimeError):
            self._hover_object = None
            return
        pixel = location_3d_to_region_2d(context.region, context.region_data, world)
        if pixel is not None:
            unit = ui_unit(self.app.screen_scale)
            position = self.app.region_to_imgui_position((pixel.x, pixel.y))
            imgui.get_foreground_draw_list().add_circle(position, 12 * unit,
                imgui.get_color_u32(get_theme().palette.accent), thickness=2 * unit)

    def _draw_image(self, unit: float, height: float) -> None:
        available = imgui.get_content_region_avail()[0]
        height = max(60 * unit, height)
        start = tuple(imgui.get_cursor_screen_pos())
        imgui.invisible_button("##LocalRefCanvas", (available, height))
        canvas_hovered = imgui.is_item_hovered()
        self.layout_rects["canvas"] = (start, (start[0] + available, start[1] + height))
        if not self.preview_path:
            return
        width_px, height_px = self.source_size
        ratio = min(available / max(1, width_px), height / max(1, height_px))
        width, shown_h = width_px * ratio, height_px * ratio
        lo = (start[0] + (available - width) * .5, start[1] + (height - shown_h) * .5)
        hi = (lo[0] + width, lo[1] + shown_h)
        self.layout_rects["image"] = (lo, hi)
        dl = imgui.get_window_draw_list()
        dl.add_image(TexturePool.get_tex_id(self.preview_path), lo, hi)
        if not self._portable and (not self._read_only or self.metadata.get("source_snapshot_path")):
            self.app.asset_focus_overlay.draw_preview((lo[0], lo[1], width, shown_h),
                source_path=self.metadata.get("source_path", self.source_path),
                asset_id=self.metadata.get("source_asset_id", ""), session_id=self.session_id,
                source_object_id=self.metadata.get("source_object_id", ""),
                video_frame=self.metadata.get("video_frame", -1),
                sampling_active=not self._read_only, gesture_active=self._press is not None)
        mx, my = imgui.get_mouse_pos()
        inside = lo[0] <= mx <= hi[0] and lo[1] <= my <= hi[1]
        uv = (max(0., min(1., (mx - lo[0]) / width)), max(0., min(1., (my - lo[1]) / shown_h)))
        overlay = self.app.asset_focus_overlay
        # Cache canvas hover before overlay popups submit their own ImGui items.
        blocked = not self._portable and (overlay.preview_event_blocked is True or overlay.preview_delete_active is True)
        if (not self._read_only and canvas_hovered and inside and not blocked
                and imgui.is_mouse_clicked(imgui.MouseButton.LEFT)):
            self._press = uv
            self._preview_gesture = dict(origin=(mx, my), bounds=(lo, width, shown_h),
                dragged=False, path=self.source_path, metadata=deepcopy(self.metadata),
                revision=self._image_revision, session_id=self.session_id, size=self.source_size,
                portable=self._portable, shift=imgui.get_io().key_shift or self._shift_held,
                draft_epoch=self.app.agent_panel.focus_draft_epoch(self.session_id),
                previous=(self.point, self.region), focus_ids=() if self._portable else overlay.preview_focus_ids_at((mx, my)))
            self.region = None
        if self._press is not None and self._preview_gesture is not None:
            gesture = self._preview_gesture
            frozen_lo, frozen_width, frozen_height = gesture["bounds"]
            uv = (max(0., min(1., (mx - frozen_lo[0]) / frozen_width)),
                  max(0., min(1., (my - frozen_lo[1]) / frozen_height)))
            gesture["dragged"] = gesture["dragged"] or moved(gesture["origin"], (mx, my), drag_threshold(unit))
            rect = bounded_region(self._press, uv, gesture["size"]) if gesture["dragged"] else None
            if rect is not None:
                self.region = rect
            if imgui.is_mouse_released(imgui.MouseButton.LEFT):
                pressed = self._press
                self._press, self._preview_gesture = None, None
                if rect is None and gesture["focus_ids"]:
                    self.point, self.region = gesture["previous"]
                    overlay.activate_ids(gesture["focus_ids"], preview=True)
                else:
                    self.mode = "region" if rect is not None else "point"
                    self.point = pressed if rect is None else None
                    self.region, self._error = rect, ""
                    self._status = "Preparing local reference"
                    handle = self.capture_frozen_job(gesture["path"], dict(gesture["metadata"], kind=self.mode),
                        point=pressed, rect=rect, session_id=gesture["session_id"],
                        expected_revision=gesture["revision"], draft_epoch=gesture["draft_epoch"],
                        portable=gesture["portable"], focus_input=False)
                    # Shift at press or release keeps sampling; a plain sample closes the window.
                    if handle is not None and (gesture["shift"] or imgui.get_io().key_shift or self._shift_held):
                        self._kept_samples += 1
                    elif handle is not None:
                        self.stop_picking()
                        return
        color = imgui.get_color_u32(get_theme().palette.accent)
        if self.region:
            a, b, c, d = self.region
            dl.add_rect((lo[0] + min(a, c) * width, lo[1] + min(b, d) * shown_h),
                        (lo[0] + max(a, c) * width, lo[1] + max(b, d) * shown_h), color, thickness=2 * unit)
        if self.point:
            point = (lo[0] + self.point[0] * width, lo[1] + self.point[1] * shown_h)
            dl.add_circle_filled(point, 11 * unit, color)
            item = self.review.item
            ordinal = item.local_reference.get("focus_ordinal", 0) if item is not None else 0
            scene_label(dl, (point[0] - 9 * unit, point[1] - 10 * unit),
                        (point[0] + 9 * unit, point[1] + 10 * unit), str(ordinal or max(1, self._added_count)), unit=unit, size=14, align=(.5, .5))
