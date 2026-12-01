"""One-layer local-reference inspector; picking and recognition stay independent."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from math import ceil
from typing import TYPE_CHECKING
from uuid import uuid4

import bpy
from slimgui import imgui

from ..agent.attachment_inputs import PendingAttachment
from ..agent.attachment_references import attachment_reference_token
from ..gui.app.style_scopes import push_text_input
from ..gui.app.themes import get_theme
from ..gui.scene_surfaces import scene_button, scene_label
from ..local_references.candidates import candidate_scope_notice, local_reference_candidates, prepare_candidate_attachment
from ..local_references.editing import prepare_local_reference_edit
from ..panels.types import AIStudioPanelType
from ...i18n import _T
from ...logger import logger
from ..gui.tooltip import request_item_tooltip

if TYPE_CHECKING:
    from .local_reference_ui import LocalReferenceUI
    from ..image_edit.layers import EditSession


class LocalReferenceReview:
    """The inspector owns only explicit edits, never the background recognition."""

    def __init__(self, owner: LocalReferenceUI) -> None:
        self.owner, self.app = owner, owner.app
        self.name = self.notice = self.error = ""
        self._item_id = self._session_id = ""
        self._readonly_item: PendingAttachment | None = None
        self._epoch = 0
        self._closed = False
        self._executor: ThreadPoolExecutor | None = None
        self._future: Future[EditSession | PendingAttachment] | None = None
        self._queued = False
        self._job_kind = ""
        self._job_reference: dict = {}
        self._candidate_id = ""
        self._append = False
        self._resume_edit = False
        self._name_active = False
        self._watched_epoch: int | None = None
        self._candidate_source: dict | None = None
        self._candidates: tuple[dict, ...] = ()

    @property
    def item(self) -> PendingAttachment | None:
        if self._readonly_item is not None:
            return self._readonly_item
        return next((item for item in self.app.agent_panel._pending_attachments.get(self._session_id, ())
                     if self._item_id in (item.id, *item.reference_aliases)), None)

    @property
    def busy(self) -> bool:
        return self._queued or self._future is not None

    @property
    def candidates(self) -> tuple[dict, ...]:
        item = self.item
        source = item.local_reference if item else None
        if source is not self._candidate_source:
            self._candidate_source = source
            self._candidates = local_reference_candidates(source) if source else ()
        return self._candidates

    @property
    def height(self) -> float:
        values = self.candidates
        rows = sum(ceil(sum(value["kind"] in kinds for value in values) / 2)
                   for kinds in (("entity", "part"), ("appearance",), ("material",)))
        groups = sum(any(value["kind"] in kinds for value in values)
                     for kinds in (("entity", "part"), ("appearance",), ("material",)))
        return 160 + rows * 40 + groups * 25 + (40 if self._readonly_item else 0)

    def start(self, session_id: str) -> None:
        self._session_id = session_id
        self._queue_watch(self._epoch)

    def select(self, item: PendingAttachment, *, readonly: bool = False) -> None:
        self._cancel_jobs()
        self._item_id = item.id
        self._readonly_item = item if readonly else None
        self.name = item.local_reference.get("label", "")
        self.error = self.notice = ""
        self._resume_edit = self._name_active = False
        self.start(self.owner.session_id)

    def _valid(self, epoch: int) -> bool:
        return (not self._closed and epoch == self._epoch and self.owner.visible
                and self.owner._session_valid()
                and self.app.agent_panel._session_id == self._session_id
                and self.app.agent_panel.service.get_session(self._session_id) is not None)

    def _queue_watch(self, epoch: int) -> None:
        if self._watched_epoch == epoch:
            return
        self._watched_epoch = epoch

        def watch(context: bpy.types.Context) -> None:
            if not self._valid(epoch):
                return
            self._watched_epoch = None
            item = self.item
            if item is not None and not self._name_active:
                self.name = item.local_reference.get("label", "")
            future = self._future
            if future is not None and future.done():
                self._future = None
                try:
                    if item is None or item.local_reference != self._job_reference:
                        raise ValueError("The local reference changed before editing")
                    prepared = future.result()
                    if self._job_kind == "edit":
                        self.app.image_edit.open_session(prepared)
                        self.owner.close()
                        return
                    panel = self.app.agent_panel
                    applied = panel.apply_local_reference_candidate(item.id, self._candidate_id, self._session_id,
                        expected_reference_id=self._job_reference["id"], append=self._append, prepared=prepared)
                    if not applied:
                        raise ValueError("The reference destination changed; select the region again")
                    current = panel._pending_attachments[self._session_id][-1] if self._append else self.item
                    self.owner.open_reference(current, self._session_id, anchor=self.owner.anchor)
                    return
                except Exception as error:
                    self.error = str(error)
                    self._resume_edit = self.error == "Finish or discard the existing image-edit draft before opening a local reference"
                    logger.warning("Local reference action failed: %s", error)
            self._queue_watch(epoch)
        self.app.schedule_action(watch)

    def recognize(self) -> None:
        item = self.item
        if item is None or self._readonly_item is not None:
            return
        epoch = self._epoch
        def run(context: bpy.types.Context) -> None:
            current = self.item
            if self._valid(epoch) and current is not None:
                self.owner.recognition.enqueue(current, self._session_id, force=True)
        self.app.schedule_action(run)

    def rename(self, label: str) -> None:
        item = self.item
        if item is None or self._readonly_item is not None:
            return
        epoch = self._epoch
        def apply(context: bpy.types.Context) -> None:
            if not self._valid(epoch):
                return
            if self.app.agent_panel.rename_local_reference(item.id, label, self._session_id):
                current = self.item
                self.name = current.local_reference.get("label", "") if current else label
                self.notice, self.error = "Local reference name updated", ""
            else:
                self.error = "Use a unique local reference name of at most 24 characters"
        self.app.schedule_action(apply)

    def choose(self, candidate: dict, *, append: bool = False) -> None:
        item = self.item
        if item is None or self._readonly_item is not None or self.busy:
            return
        self._prepare("candidate", item, candidate=candidate, append=append)

    def _prepare(self, kind: str, item: PendingAttachment, *, candidate: dict | None = None,
                 append: bool = False) -> None:
        if self.owner.portable:
            return
        self._queued = True
        epoch = self._epoch
        frozen = deepcopy(item)
        def prepare(context: bpy.types.Context) -> None:
            if not self._valid(epoch):
                return
            self._queued = False
            current = self.item
            if current is None or current.local_reference != frozen.local_reference:
                self.error = "The local reference changed before editing"
                return
            self.owner.recognition.cancel(item.id, self._session_id)
            # Cancellation changes only the focus presentation state and its
            # store revision. Capture that acknowledged revision before the
            # worker starts, while retaining later-edit rejection below.
            prepared_source = deepcopy(self.item)
            if prepared_source is None:
                return
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="iho-local-actions")
            self._job_kind, self._job_reference = kind, deepcopy(prepared_source.local_reference)
            self.error = self.notice = ""
            self._append = append
            if kind == "edit":
                self._future = self._executor.submit(prepare_local_reference_edit, prepared_source.local_reference,
                    source_locations=prepared_source.source_locations)
            else:
                self._candidate_id = candidate["id"]
                self._future = self._executor.submit(prepare_candidate_attachment, prepared_source, deepcopy(candidate))
        self.app.schedule_action(prepare)

    def reuse(self) -> None:
        item = self.item
        if item is None or self._readonly_item is None or self.owner.portable:
            return
        epoch = self._epoch
        def attach(context: bpy.types.Context) -> None:
            if not self._valid(epoch):
                return
            value = replace(item, id=uuid4().hex, reference_aliases=(),
                            local_reference=dict(item.local_reference, parent_attachment_id=""))
            if self.app.agent_panel.add_local_reference(value, self._session_id):
                actual = next(candidate for candidate in self.app.agent_panel._pending_attachments[self._session_id]
                              if value.id in (candidate.id, *candidate.reference_aliases))
                self.owner._added_count += 1
                self.select(actual)
        self.app.schedule_action(attach)

    def edit(self) -> None:
        item = self.item
        if item is not None and not self.busy:
            self._prepare("edit", item)

    def resume_edit(self) -> None:
        epoch = self._epoch
        def resume(context: bpy.types.Context) -> None:
            if self._valid(epoch) and self.app.image_edit.resume():
                self.owner.close()
        self.app.schedule_action(resume)

    def write_prompt(self) -> None:
        item = self.item
        if item is None or self._readonly_item is not None:
            return
        epoch = self._epoch
        def write(context: bpy.types.Context) -> None:
            if not self._valid(epoch) or self.item is None:
                return
            panel = self.app.agent_panel
            phrase = ("Explain the sampled material and suggest specific parameter changes: {reference}"
                      if item.local_reference.get("kind") == "material" else
                      "Analyze this selected area and suggest improvements: {reference}")
            text = _T(phrase).replace("{reference}", attachment_reference_token(self.item))
            panel._input_text = panel._input_text.rstrip() + ("\n" if panel._input_text.strip() else "") + text
            panel._focus_input = True
            self.owner.close()
            self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
        self.app.schedule_action(write)

    def _cancel_jobs(self) -> None:
        self._epoch += 1
        self._queued = False
        if self._future is not None:
            self._future.cancel()
            self._future = None

    def cancel(self) -> None:
        item = self.item
        if item:
            session_id = self._session_id
            self.app.schedule_action(lambda context: self.owner.recognition.cancel(item.id, session_id))
        self._cancel_jobs()
        self.notice, self.error = "Local reference operation cancelled", ""
        self._queue_watch(self._epoch)

    def close(self) -> None:
        self._cancel_jobs()
        self._item_id = self._session_id = ""
        self._readonly_item = None
        self._candidate_source, self._candidates = None, ()

    def shutdown(self) -> None:
        self.close()
        self._closed = True
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)

    def _button(self, key: str, label: str, width: float, unit: float, *, enabled: bool = True,
                selected: bool = False, tip: str = "", glyph: str = "") -> bool:
        value = scene_button("##LocalReview" + key, _T(label), size=(width, 32 * unit),
                             unit=unit, enabled=enabled, selected=selected, kind="segment", label_size=15, glyph=glyph)
        self.owner.layout_rects[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        if tip and imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
            request_item_tooltip(tip)
        return value

    def draw(self, unit: float, width: float) -> None:
        item = self.item
        if item is None:
            return
        immutable = self._readonly_item is not None
        font = imgui.get_font()
        imgui.push_font(font, 16 * unit)
        try:
            scope = push_text_input()
            imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (10 * unit, 7 * unit))
            imgui.set_next_item_width(width)
            imgui.begin_disabled(immutable)
            changed, value = imgui.input_text_with_hint("##LocalReferenceName", _T("Short name (optional)"), self.name)
            self.owner.layout_rects["name"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            self._name_active = imgui.is_item_active()
            if changed:
                self.name = value[:24]
            if imgui.is_item_deactivated_after_edit() or (self._name_active and imgui.is_key_pressed(imgui.Key.KEY_ENTER, repeat=False)):
                self.rename(self.name)
            imgui.end_disabled()
            imgui.pop_style_var()
            scope.pop()
            if immutable and self._button("reuse", "Continue in draft", width, unit,
                    enabled=not self.owner.portable,
                    tip=_T("Use the resource preview to reference this image in the current draft") if self.owner.portable else ""):
                self.reuse()
            selected = item.local_reference.get("selected_candidate_id", "")
            for heading, kinds in (("Parts", ("entity", "part")), ("Appearance", ("appearance",)), ("Scene material", ("material",))):
                values = [value for value in self.candidates if value["kind"] in kinds]
                if not values:
                    continue
                lo = imgui.get_cursor_screen_pos()
                scene_label(imgui.get_window_draw_list(), lo, (lo[0] + width, lo[1] + 22 * unit), _T(heading),
                            unit=unit, size=13, color=get_theme().palette.text_muted)
                imgui.dummy((width, 22 * unit))
                columns = 2 if width >= 360 * unit else 1
                cell = max(1., (width - (columns - 1) * 8 * unit) / columns)
                for index, candidate in enumerate(values):
                    if index % columns:
                        imgui.same_line(spacing=8 * unit)
                    key = candidate["id"]
                    label = candidate["label"] + (" ?" if candidate.get("uncertain") else "")
                    tip = _T(candidate.get("description", ""))
                    if candidate["kind"] == "appearance":
                        tip += "\n" + _T("Visual appearance only; not a sampled Blender material")
                    if candidate.get("rect"):
                        tip += "\n" + _T("Approximate visual region; not an object mask")
                    if self._button("candidate:" + key, label, max(1., cell - 38 * unit), unit,
                                    enabled=not immutable and not self.busy, selected=key == selected, tip=tip):
                        self.choose(candidate)
                    imgui.same_line(spacing=4 * unit)
                    if self._button("append:" + key, "", 34 * unit, unit, glyph="plus",
                                    enabled=not immutable and not self.busy, tip=_T("Add as another reference")):
                        self.choose(candidate, append=True)
            state = self.owner.recognition.state(item.id, self._session_id)
            running = state.state in {"queued", "running"}
            actions = [("recognize", "Cancel" if running else "Retry recognition", not immutable,
                        self.cancel if running else self.recognize)]
            editable = item.local_reference.get("source_kind") in {"image", "video"} and bool(item.local_reference.get("source_snapshot_path"))
            if self._resume_edit:
                actions.append(("resume", "Resume existing edit", not self.owner.portable, self.resume_edit))
            elif editable:
                actions.append(("edit", "Edit selected area", not self.owner.portable, self.edit))
            if item.local_reference.get("source_object_id"):
                actions.append(("locate", "Locate", True, lambda: self.owner.focus(item.local_reference)))
            columns = max(1, min(len(actions), int((width + 6 * unit) / (142 * unit))))
            cell = max(1., (width - (columns - 1) * 6 * unit) / columns)
            for index, (key, label, enabled, callback) in enumerate(actions):
                if index % columns:
                    imgui.same_line(spacing=6 * unit)
                if self._button(key, label, cell, unit, enabled=enabled and not self.busy):
                    callback()
            message = self.error or self.notice or state.reason
            if not message and running:
                message = "Recognizing selected area"
            if not message and item.local_reference.get("semantic", {}).get("uncertain"):
                message = "Uncertain recognition"
            if not message:
                target = item.local_reference.get("target_candidate")
                message = candidate_scope_notice(target) if target else "Choose to replace; + adds another reference"
            lo = imgui.get_cursor_screen_pos()
            scene_label(imgui.get_window_draw_list(), lo, (lo[0] + width, lo[1] + 24 * unit),
                        _T(message), unit=unit, size=13, color=get_theme().palette.danger if self.error else get_theme().palette.text_muted)
            imgui.invisible_button("##LocalReviewNotice", (width, 24 * unit))
            if imgui.is_item_hovered():
                request_item_tooltip(_T(message))
            if not self.owner.portable:
                self.app.focus_actions.draw(item, unit, width)
        finally:
            imgui.pop_font()
