"""Browser-owned AI name review with frozen approval and durable batch undo."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from queue import Empty
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from ..agent import project_context
from ..agent.config import IMAGE_TRANSPORT_URL
from ..assets.naming import (NameProposal, NamingOptions, apply_names, asset_identity,
                             choose_names, name_conflicts, suggest_unique_names, undo_names, update_review_flags)
from ..assets.tagging import TAG_LANGUAGE_NAMES, resolve_tag_language
from ..gui.asset_browser_chrome import draw_browser_button
from ..gui.asset_filter_controls import draw_filter_field, draw_tag_switch
from ..gui.components.asset_naming import (NameRow, asset_dialog_style, draw_asset_dialog_header,
                                          draw_asset_select, draw_name_row, draw_name_selection, record)
from ..gui.material_symbols import material_icon
from ..gui.overlay_manager import OverlayLevel
from ..gui.window_bounds import center_pos_in_safe, get_viewport_safe_rect
from ..model_services.asset_names import VisualNamingJob
from ..model_services.asset_tags import FrozenTagSource, TagSource
from ..model_services.config import config_revision, get_shared_config, resolve_for_purpose
from ..model_services.ui import ModelPicker, billing_source
from ...i18n import _T
from ...i18n.locales import active_locale

if TYPE_CHECKING:
    from ..account.credential import Credential
    from .asset_browser import AssetBrowser


class AssetNaming:
    def __init__(self, browser: AssetBrowser) -> None:
        self.browser = browser
        self.phase = "idle"
        self.keys: tuple[str, ...] = ()
        self.options = NamingOptions()
        self.model_key = ""
        self.picker = ModelPicker("AssetNamingModel")
        self.job: VisualNamingJob | None = None
        self.jobs: list[VisualNamingJob] = []
        self.frozen: dict[str, FrozenTagSource] = {}
        self.proposals: dict[str, NameProposal] = {}
        self.bindings: dict[str, tuple[int, tuple[str, ...]]] = {}
        self.errors: dict[str, str] = {}
        self.names: dict[str, str] = {}
        self.error = ""
        self.batch_id = ""
        self.root = ""
        self.project: tuple[int, str, str] | None = None
        self._open = False
        self._previews_started = False
        self._conflict_key: tuple = ()
        self._conflict_cache: dict[str, str] = {}
        self._unselectable: dict[str, str] = {}
        self._eligible_count = 0
        self._poll_callback = self.poll

    @property
    def active(self) -> bool:
        return self.phase != "idle"

    def open(self, keys: tuple[str, ...] | list[str]) -> None:
        if self.phase in {"preparing", "running"}:
            self._open = True
            return
        self.close()
        self.browser.inspector._save()
        self.keys = tuple(keys)
        self.options = replace(self.options, language=self.browser.state.name_language)
        self.phase, self._open = "setup", True
        self.root, self.project = str(self.browser.service.store.root), project_context.snapshot()
        self.frozen, self.proposals, self.bindings, self.errors, self.names = {}, {}, {}, {}, {}
        self.error = ""
        batches = self.browser.service.snapshot().rename_batches
        self.batch_id = next((b["id"] for b in reversed(batches) if any(not e["undone"] for e in b["entries"])), "")

    def close(self) -> None:
        for job in self.jobs:
            job.close()
        self.jobs.clear()
        self.job = None
        self.phase = "idle"
        if bpy.app.timers.is_registered(self._poll_callback):
            bpy.app.timers.unregister(self._poll_callback)

    def suspend(self) -> None:
        self.close()

    def _account(self) -> tuple[str, str, Credential]:
        state = self.browser.app.state
        return state.attachment_binding()

    def _binding_current(self) -> bool:
        return bool(self.job and self.root == str(self.browser.service.store.root) and self.project == project_context.snapshot()
                    and self._account() == self.job.account and config_revision(get_shared_config()) == self.job.revision)

    def _source_current(self, frozen: FrozenTagSource) -> bool:
        asset = self.browser.service.snapshot().assets.get(frozen.source.asset_id)
        binding = self.bindings.get(frozen.source.asset_id)
        return bool(asset and not asset.hidden and binding == (asset.name_revision, asset_identity(asset))
                    and asset.display_name == frozen.source.name
                    and str(self.browser.service.store.managed_path(asset)) == frozen.source.path and frozen.current())

    def prepare(self, *, retry: bool = False) -> None:
        if self.phase in {"running", "preparing"}:
            return
        browser = self.browser
        rows = browser.resolve(self.keys)
        if retry:
            rows = [row for row in rows if row.managed and row.managed.id in self.errors]
        if not rows or browser.busy or browser.snapshot.read_only:
            return
        try:
            config = get_shared_config()
            model = deepcopy(resolve_for_purpose(config, "recognition", has_images=True, explicit_model_key=self.model_key))
            account = self._account()
            if model.image_transport == IMAGE_TRANSPORT_URL and not account[2]:
                raise ValueError("Sign in to upload images for this vision service")
        except ValueError as exc:
            self.error = str(exc)
            return
        if not retry:
            for old in self.jobs:
                old.close()
            self.jobs.clear()
            self.frozen, self.proposals, self.bindings, self.errors, self.names = {}, {}, {}, {}, {}
        self.phase, self.error, self.job = "preparing", "", None
        self._previews_started = False
        project, root = project_context.snapshot(), str(browser.service.store.root)
        options = replace(self.options, language=resolve_tag_language(self.options.language, active_locale()))
        revision = config_revision(config)

        def ready(ids: tuple[str, ...]) -> None:
            if self.phase != "preparing" or project_context.snapshot() != project or str(browser.service.store.root) != root:
                return
            try:
                snapshot = browser.service.snapshot()
                sources = []
                for key in ids:
                    asset = snapshot.assets[key]
                    self.names[key] = asset.display_name
                    if asset.hidden:
                        self.errors[key] = "The asset changed; review names again"
                        continue
                    self.bindings[key] = (asset.name_revision, asset_identity(asset))
                    preview = browser.service.model_previews.request(asset, browser.app) if asset.media_type.value == "model" else ""
                    sources.append(TagSource(key, asset.display_name, asset.media_type.value,
                                             str(browser.service.store.managed_path(asset)), preview))
                    self.frozen.pop(key, None)
                    self.errors.pop(key, None)
                    self.proposals.pop(key, None)
                if not sources:
                    raise ValueError("No assets selected")
                self.project, self.root = project, root
                self.job = VisualNamingJob(tuple(sources), model, options, account, revision)
                self.jobs.append(self.job)
                self._prepare_covers()
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                self.phase, self.error = "setup", str(exc)
        browser._managed_action(rows, ready)
        if not bpy.app.timers.is_registered(self._poll_callback):
            bpy.app.timers.register(self._poll_callback, first_interval=.1)

    def _prepare_covers(self) -> None:
        job = self.job
        if not job or self._previews_started or job.cancel.is_set():
            return
        sources = []
        snapshot = self.browser.service.snapshot()
        for source in job.sources:
            if source.kind == "model" and not source.preview:
                asset = snapshot.assets.get(source.asset_id)
                if asset:
                    cache = self.browser.service.model_previews
                    preview = cache.request(asset, self.browser.app)
                    if cache.status(asset) == "pending":
                        return
                    source = replace(source, preview=preview)
            sources.append(source)
        job.sources = tuple(sources)
        self._previews_started = True
        job.prepare()

    def approve(self) -> None:
        if self.phase != "approval" or not self.job:
            return
        try:
            pending = tuple(self.frozen[s.asset_id] for s in self.job.sources if s.asset_id in self.frozen)
            if not self._binding_current() or not pending or not all(self._source_current(p) for p in pending):
                raise ValueError("Asset previews or model changed; confirm again")
            self.job.run(pending)
            self.phase, self.error = "running", ""
        except (OSError, ValueError, RuntimeError) as exc:
            self.phase, self.error = "setup", str(exc)

    def poll(self) -> float | None:
        if not self.active:
            return None
        if self.browser.app.is_closed() or self.browser.app.should_exit():
            self.close()
            return None
        job = self.job
        if job is None:
            if self.phase == "preparing" and not self.browser.busy:
                self.phase, self.error = "setup", "Unable to prepare asset preview"
            return .15
        if self.phase in {"preparing", "approval", "running"} and not self._binding_current():
            job.cancel.set()
            self.error = "Asset previews or model changed; confirm again"
            if self.phase == "approval":
                self.phase = "setup"
        if self.phase == "preparing":
            if job.cancel.is_set() and not self._previews_started:
                self.phase = "review" if self.proposals else "setup"
            else:
                self._prepare_covers()
        while True:
            try:
                event = job.events.get_nowait()
            except Empty:
                break
            if event.kind == "prepared" and event.source:
                self.frozen[event.asset_id] = event.source
            elif event.kind == "error":
                self.errors[event.asset_id] = event.error
            elif event.kind == "dispatch" and event.source:
                if self._binding_current() and self._source_current(event.source):
                    job.dispatch.set()
                else:
                    job.cancel.set()
                    self.errors[event.asset_id] = "Asset previews or model changed; confirm again"
            elif event.kind == "result" and event.proposal:
                revision, identity = self.bindings[event.asset_id]
                event.proposal.name_revision, event.proposal.identity = revision, identity
                self.proposals[event.asset_id] = event.proposal
                self.errors.pop(event.asset_id, None)
            elif event.kind == "ready":
                self.phase = "approval" if any(s.asset_id in self.frozen for s in job.sources) and not job.cancel.is_set() else "review"
            elif event.kind == "done":
                self.phase = "review"
                fresh = frozenset(s.asset_id for s in job.sources)
                snapshot, proposals = self.browser.service.snapshot(), tuple(self.proposals.values())
                suggest_unique_names(snapshot, proposals, only_ids=fresh)
                choose_names(snapshot, proposals, automatic=True, only_ids=fresh)
        return .15

    def apply(self) -> None:
        if self.phase != "review":
            return
        try:
            if self.root != str(self.browser.service.store.root) or self.project != project_context.snapshot():
                raise ValueError("The asset changed; review names again")
            selected = tuple(p for p in self.proposals.values() if p.selected)
            if not selected:
                raise ValueError("No name changes selected")
            if not all(p.asset_id in self.frozen and self._source_current(self.frozen[p.asset_id]) for p in selected):
                raise ValueError("The asset changed; review names again")
            self.batch_id = apply_names(self.browser.service.store, selected)
            self.phase, self.error = "applied", ""
            self.browser.refresh(force=True)
            self.browser.inspector._selection = ()
        except (OSError, ValueError, RuntimeError) as exc:
            self.error = str(exc)

    def undo(self) -> None:
        try:
            if self.root != str(self.browser.service.store.root) or self.project != project_context.snapshot():
                raise ValueError("The asset changed; review names again")
            skipped = undo_names(self.browser.service.store, self.batch_id)
            self.error = "Later name changes were kept" if skipped else ""
            self.batch_id = ""
            self.proposals.clear()
            self.phase = "setup"
            self.browser.refresh(force=True)
            self.browser.inspector._selection = ()
        except (OSError, ValueError, RuntimeError) as exc:
            self.error = str(exc)

    def _button(self, key: str, label: str, width: float, *, primary: bool = False) -> bool:
        result = draw_browser_button("naming:" + key, _T(label), width, unit=self.browser.unit,
                                    height=36, radius=7, tone="primary" if primary else "")
        record(self.browser.control_rects, "naming:" + key)
        return result

    def _conflicts(self) -> dict[str, str]:
        key = (self.root, self.browser.snapshot.revision, tuple(
            (p.asset_id, p.before, p.name, p.selected, p.name_revision, p.identity)
            for p in self.proposals.values()))
        if key != self._conflict_key:
            self._conflict_key = key
            self._conflict_cache = name_conflicts(self.browser.snapshot, tuple(self.proposals.values()))
            candidates = tuple(replace(p) for p in self.proposals.values())
            self._unselectable = choose_names(self.browser.snapshot, candidates, automatic=False)
            self._eligible_count = sum(p.selected for p in candidates)
        return self._conflict_cache

    def draw(self) -> None:
        if not self.active:
            return
        unit, browser = self.browser.unit, self.browser
        viewport = imgui.get_main_viewport()
        safe = get_viewport_safe_rect(viewport.size[0], viewport.size[1], browser.app.screen_scale)
        width = max(1, min(880 * unit, safe.width - 32 * unit))
        height = max(1, min(650 * unit, safe.height - 32 * unit))
        with asset_dialog_style(unit):
            if self._open:
                imgui.open_popup("##AssetNaming")
                self._open = False
            imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
            x, y = center_pos_in_safe((width, height), safe)
            imgui.set_next_window_pos((viewport.pos[0] + x, viewport.pos[1] + y), imgui.Cond.ALWAYS)
            flags = imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
            if imgui.begin_popup_modal("##AssetNaming", flags=flags)[0]:
                try:
                    browser.app.overlay_manager.register_current_window(level=OverlayLevel.NATIVE, owner="assets:naming")
                    browser.control_rects["naming:dialog"] = (*imgui.get_window_pos(), *imgui.get_window_size())
                    content = imgui.get_content_region_avail()[0]
                    close = draw_asset_dialog_header("naming", "AI naming", content, unit=unit,
                        icon=material_icon("prompt_optimize"), rects=browser.control_rects)
                    if close or imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, False):
                        self.close()
                        imgui.close_current_popup()
                        return
                    body_height = max(60 * unit, imgui.get_content_region_avail()[1] - 82 * unit)
                    imgui.begin_child("##NamingBody", (content, body_height))
                    try:
                        self._body(max(1, imgui.get_content_region_avail()[0]))
                    finally:
                        imgui.end_child()
                    if self.error:
                        imgui.text_wrapped(_T(self.error))
                    self._footer(content)
                finally:
                    imgui.end_popup()

    def _body(self, width: float) -> None:
        unit, rects = self.browser.unit, self.browser.control_rects
        if self.phase in {"setup", "review"}:
            start = imgui.get_cursor_screen_pos()
            narrow = width < 590 * unit
            model_width = width if narrow else (width - 12 * unit) * .55
            imgui.text_disabled(_T("Vision model"))
            _, self.model_key = self.picker.draw(get_shared_config(), self.model_key, width=model_width, height=36 * unit, vision=True)
            record(rects, "naming:model")
            if not narrow:
                imgui.set_cursor_screen_pos((start[0] + model_width + 12 * unit, start[1]))
            language = resolve_tag_language(self.options.language, active_locale())
            choices = (("auto", _T("Blender · {language}").format(language=_T(TAG_LANGUAGE_NAMES[language]))),
                       *((key, _T(value)) for key, value in TAG_LANGUAGE_NAMES.items()))
            imgui.text_disabled(_T("Name language"))
            if not narrow:
                imgui.set_cursor_screen_pos((start[0] + model_width + 12 * unit, imgui.get_cursor_screen_pos()[1]))
            selected = draw_asset_select("naming:language", self.options.language, choices,
                width if narrow else width - model_width - 12 * unit, unit=unit, rects=rects)
            imgui.set_cursor_screen_pos((start[0], imgui.get_cursor_screen_pos()[1]))
            imgui.text_disabled(_T("Naming instructions"))
            _, instructions = draw_filter_field("##naming:instructions", self.options.instructions,
                "Subject and features; keep it short", width, unit=unit, height=36, radius=7)
            record(rects, "naming:instructions")
            action_y = imgui.get_cursor_screen_pos()[1]
            generate_width = max(156 * unit, imgui.calc_text_size(_T("Generate name suggestions"))[0] + 24 * unit)
            preserve_width = width if narrow else min(260 * unit, width - generate_width - 24 * unit)
            preserve = draw_tag_switch("naming:numbers", "Keep existing numbers", self.options.preserve_numbers, preserve_width, unit=unit)
            self.options = NamingOptions(selected, instructions[:500], preserve)
            if selected != self.browser.state.name_language:
                self.browser.state.name_language = selected
                self.browser.persist()
            if not narrow:
                imgui.set_cursor_screen_pos((start[0] + width - generate_width, action_y))
            if self._button("prepare", "Generate name suggestions", min(width, generate_width)):
                self.prepare()
            imgui.set_cursor_screen_pos((start[0], imgui.get_cursor_screen_pos()[1]))
        imgui.text_wrapped(_T("Only asset display names change; files and paths stay unchanged"))
        imgui.spacing()
        if self.phase == "approval" and self.job:
            pending = [self.frozen[s.asset_id] for s in self.job.sources if s.asset_id in self.frozen]
            imgui.text_wrapped(self.job.model.provider + " / " + self.job.model.label)
            imgui.text_wrapped(_T("Name language") + ": " + _T(TAG_LANGUAGE_NAMES[self.job.options.language]))
            imgui.text_wrapped(_T("Previews and existing names will be sent to this provider."))
            imgui.text_wrapped(_T("Billed by usage: {source}. No fixed quote is available.").format(source=billing_source(self.job.model)))
            imgui.text_wrapped(_T("Videos use three sampled frames; models use their cover image."))
            imgui.text(_T("{count} images to upload").format(count=sum(len(p.paths) for p in pending)))
            for source in pending:
                draw_name_row("naming:approval:" + source.source.asset_id,
                    NameRow(source.source.asset_id, source.source.name, "", False, preview=source.paths[0], enabled=False),
                    width, unit=unit, rects=rects)
        elif self.phase in {"preparing", "running"}:
            imgui.text_wrapped(_T("Preparing previews…") if self.phase == "preparing" else
                _T("Recognizing {done} / {total}").format(done=sum(s.asset_id in self.proposals or s.asset_id in self.errors for s in self.job.sources), total=len(self.job.sources)))
        elif self.phase in {"setup", "review", "applied"}:
            if self.phase == "review":
                proposals = tuple(self.proposals.values())
                selected = sum(p.selected for p in proposals)
                pending = sum(p.needs_confirmation and not p.selected for p in proposals)
                self._conflicts()
                action = draw_name_selection("naming:selection", selected, len(proposals) + len(self.errors), pending, self._eligible_count,
                    width, unit=unit, rects=rects)
                if action == "clear":
                    for p in proposals:
                        p.selected = False
                elif action:
                    choose_names(self.browser.snapshot, proposals, automatic=action == "automatic")
            conflicts = self._conflicts() if self.phase == "review" else {}
            imgui.spacing()
            imgui.text_disabled(_T("Original name → New name"))
            if self.phase == "setup":
                for row in self.browser.resolve(self.keys):
                    draw_name_row("naming:source:" + row.key,
                        NameRow(row.key, row.name, "", False, enabled=False), width, unit=unit, rects=rects)
            for key, proposal in self.proposals.items():
                source = self.frozen.get(key)
                status = conflicts.get(key, ("Applied" if proposal.selected else "Excluded") if self.phase == "applied" else
                    self._unselectable.get(key) or proposal.review_reason or ("Ready" if proposal.selected else "Excluded"))
                toggled, name, changed = draw_name_row("naming:row:" + key,
                    NameRow(key, proposal.before, proposal.name, proposal.selected, status,
                            source.paths[0] if source else "", self.phase == "review", bool(conflicts.get(key))),
                    width, unit=unit, rects=rects)
                if toggled:
                    proposal.selected = not proposal.selected and proposal.name.strip() != proposal.before
                if changed:
                    proposal.name = name
                    if name.strip() == proposal.before:
                        proposal.selected = False
                    if self.job:
                        options = next(job.options for job in reversed(self.jobs)
                                       if any(source.asset_id == key for source in job.sources))
                        update_review_flags(proposal, options)
            for key, message in self.errors.items():
                draw_name_row("naming:failed:" + key, NameRow(key, self.names.get(key, key), "", False,
                    "Skipped", enabled=False), width, unit=unit, rects=rects)
                imgui.text_wrapped(_T(message))

    def _footer(self, width: float) -> None:
        unit = self.browser.unit
        imgui.separator()
        imgui.spacing()
        start = imgui.get_cursor_screen_pos()
        cancel_width = max(70 * unit, imgui.calc_text_size(_T("Close"))[0] + 24 * unit)
        if self._button("dismiss", "Close" if self.phase == "applied" else "Cancel", cancel_width):
            self.close()
            imgui.close_current_popup()
            return
        def action(key: str, label: str, *, primary: bool = False) -> bool:
            button_width = min(width - cancel_width - 12 * unit,
                               max(148 * unit, imgui.calc_text_size(_T(label))[0] + 24 * unit))
            imgui.set_cursor_screen_pos((start[0] + width - button_width, start[1]))
            return self._button(key, label, button_width, primary=primary)
        if self.phase in {"running", "preparing"}:
            if action("cancel", "Cancel remaining"):
                if self.job:
                    self.job.cancel.set()
                else:
                    self.phase = "setup"
            imgui.text_wrapped(_T("Requests already sent may still incur charges."))
        elif self.phase == "approval":
            if action("approve", "Confirm and run", primary=True):
                self.approve()
        else:
            if self.phase == "review":
                selected = sum(p.selected for p in self.proposals.values())
                conflicts = self._conflicts()
                imgui.begin_disabled(not selected or bool(conflicts))
                label = _T("Apply {count} names").format(count=selected)
                if action("apply", label, primary=True):
                    self.apply()
                imgui.end_disabled()
                if self.errors:
                    imgui.set_cursor_screen_pos((start[0] + cancel_width + 8 * unit, start[1] + 42 * unit))
                    if self._button("retry", "Retry failed assets", min(width, 230 * unit)):
                        self.prepare(retry=True)
            if self.batch_id and self.phase in {"setup", "applied"}:
                if action("undo", "Undo last naming batch"):
                    self.undo()
