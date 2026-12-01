"""Inspector-owned visual tag setup, explicit approval and per-asset review."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from queue import Empty
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from ..agent import project_context
from ..agent.config import IMAGE_TRANSPORT_URL
from ..assets.tagging import TAG_LANGUAGE_NAMES, TagOptions, TagProposal, TagReceipt, append_tags, resolve_tag_language, undo_tags
from ..core.asset_list import MediaType
from ..gui.asset_browser_chrome import draw_browser_button, draw_browser_icon_button, draw_browser_fold
from ..gui.app.themes.asset_browser import asset_browser_colors
from ..gui.asset_filter_controls import FilterChip, TagSuggestion, draw_filter_strip, draw_tag_suggestion, draw_tag_switch, draw_tag_select
from ..gui.material_symbols import material_icon
from ..gui.paint import draw_ellipsized_text
from ..gui.texture import TexturePool
from ..model_services.asset_tags import FrozenTagSource, TagSource, VisualTagJob
from ..model_services.config import config_revision, get_shared_config, resolve_for_purpose
from ..model_services.ui import ModelPicker, billing_source
from ...i18n import _T
from ...i18n.locales import active_locale

if TYPE_CHECKING:
    from ..account.credential import Credential
    from .asset_browser import AssetBrowser


class AssetTagging:
    def __init__(self, browser: AssetBrowser) -> None:
        self.browser = browser
        self.phase = "idle"
        self.keys: tuple[str, ...] = ()
        self.options = TagOptions(language=browser.state.tag_language)
        self.model_key = ""
        self.picker = ModelPicker("AssetTagModel")
        self.job: VisualTagJob | None = None
        self.frozen: dict[str, FrozenTagSource] = {}
        self.proposals: dict[str, TagProposal] = {}
        self.errors: dict[str, str] = {}
        self.receipts: tuple[TagReceipt, ...] = ()
        self.current = ""
        self.error = ""
        self.project: tuple[int, str, str] | None = None
        self.root = ""
        self._poll_callback = self.poll
        self._jobs: list[VisualTagJob] = []
        self._previews_started = False
        self._retry = False
        self._uncertain_open = False

    @property
    def active(self) -> bool:
        return self.phase != "idle"

    def open(self, keys: tuple[str, ...] | list[str]) -> None:
        if self.phase in {"preparing", "running"}:
            return
        self.close()
        self.browser.inspector._save()
        self.keys = tuple(keys)
        self.options = replace(self.options, language=self.browser.state.tag_language)
        self.phase = "setup"
        self.browser.state.inspector = True
        self.browser.state.inspector_width = max(238, self.browser.state.inspector_width)
        self.error, self.errors, self.frozen, self.proposals, self.receipts = "", {}, {}, {}, ()
        self._uncertain_open = False

    def close(self) -> None:
        for job in self._jobs:
            job.close()
        self._jobs.clear()
        self.job = None
        self._retry = False
        self.phase = "idle"
        if bpy.app.timers.is_registered(self._poll_callback):
            bpy.app.timers.unregister(self._poll_callback)

    def suspend(self) -> None:
        if self.job and self.phase in {"preparing", "running"}:
            self.job.cancel.set()

    def _account(self) -> tuple[str, str, Credential]:
        app = self.browser.app
        return app.state.attachment_binding()

    def prepare(self) -> None:
        browser = self.browser
        rows = browser.resolve(self.keys)
        if not rows or browser.busy or browser.snapshot.read_only:
            return
        if not self.options.categories:
            self.error = "Choose at least one tag category"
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
        self.error = ""
        self.phase = "preparing"
        self.job = None
        self._previews_started = False
        if not self._retry:
            for old in self._jobs:
                old.close()
            self._jobs.clear()
            self.frozen, self.proposals, self.errors, self.receipts = {}, {}, {}, ()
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
                    if asset.hidden or options.skip_tagged and asset.tags:
                        continue
                    preview = browser.service.model_previews.request(asset, browser.app) if asset.media_type == MediaType.MODEL else ""
                    sources.append(TagSource(key, asset.display_name, asset.media_type.value,
                        str(browser.service.store.managed_path(asset)), preview))
                if not sources:
                    raise ValueError("No assets to tag")
                self.project, self.root = project, root
                vocabulary = tuple(dict.fromkeys(tag for asset in snapshot.assets.values() for tag in asset.tags))
                self.job = VisualTagJob(tuple(sources), model, options, account, revision, vocabulary)
                self._jobs.append(self.job)
                self._retry = False
                for source in sources:
                    self.errors.pop(source.asset_id, None)
                    self.frozen.pop(source.asset_id, None)
                    self.proposals.pop(source.asset_id, None)
                self._prepare_covers()
                if not bpy.app.timers.is_registered(self._poll_callback):
                    bpy.app.timers.register(self._poll_callback, first_interval=.1)
            except Exception as exc:
                self.phase, self.error = "setup", str(exc)
        browser._managed_action(rows, ready)
        # Import failures are reported by the shared importer; poll the owner until its callback arrives.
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

    def _binding_current(self) -> bool:
        job, browser = self.job, self.browser
        return bool(job and self.project == project_context.snapshot() and self.root == str(browser.service.store.root) and
                    self._account() == job.account and config_revision(get_shared_config()) == job.revision)

    def _source_current(self, source: FrozenTagSource) -> bool:
        asset = self.browser.service.snapshot().assets.get(source.source.asset_id)
        return bool(asset and not asset.hidden and str(self.browser.service.store.managed_path(asset)) == source.source.path and source.current())

    def approve(self) -> None:
        if self.phase != "approval" or not self.job:
            return
        try:
            pending = tuple(self.frozen[source.asset_id] for source in self.job.sources if source.asset_id in self.frozen)
            if not self._binding_current() or not pending or not all(self._source_current(value) for value in pending):
                raise ValueError("Asset previews or model changed; confirm again")
            self.job.run(pending)
            self.phase, self.error = "running", ""
        except (OSError, ValueError, RuntimeError) as exc:
            self.error, self.phase = str(exc), "setup"

    def poll(self) -> float | None:
        if self.phase == "idle":
            return None
        if self.job is None:
            if self.phase == "preparing" and not self.browser.busy:
                self.phase, self.error = "setup", "Unable to prepare asset preview"
            return .15
        job = self.job
        if self.browser.app.is_closed() or self.browser.app.should_exit():
            job.close()
            self.phase = "idle"
            return None
        if self.phase in {"preparing", "approval", "running"} and not self._binding_current():
            job.cancel.set()
            self.error = "Asset previews or model changed; confirm again"
        if self.phase == "preparing":
            if job.cancel.is_set() and not self._previews_started:
                self.errors.update((source.asset_id, "Canceled") for source in job.sources)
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
            elif event.kind == "running":
                self.current = event.asset_id
            elif event.kind == "result" and event.proposal:
                self.proposals[event.asset_id] = event.proposal
                self.errors.pop(event.asset_id, None)
            elif event.kind == "ready":
                self.phase = "approval" if any(source.asset_id in self.frozen for source in job.sources) and not job.cancel.is_set() else "review" if self.proposals else "setup"
            elif event.kind == "done":
                self.phase = "review"
                self.current = next(iter(self.proposals), "")
                language_review = any(tag.language_mismatch for proposal in self.proposals.values() for tag in proposal.candidates)
                if job.options.auto_apply and not job.cancel.is_set() and not language_review:
                    self.apply()
        return .15

    def apply(self) -> None:
        if self.phase != "review" or not self.job or not self.proposals or self.browser.snapshot.read_only:
            return
        try:
            if self.project != project_context.snapshot() or self.root != str(self.browser.service.store.root):
                raise ValueError("The asset changed; review tags again")
            valid = []
            for key, proposal in self.proposals.items():
                if key not in self.frozen or not self._source_current(self.frozen[key]):
                    self.errors[key] = "The asset changed; review tags again"
                elif proposal.selected:
                    valid.append(proposal)
            self.receipts = append_tags(self.browser.service.store, tuple(valid)) if valid else ()
            if not valid:
                raise ValueError("No tags selected")
            self.phase, self.error = "applied", ""
            self.browser.refresh(force=True)
            self.browser.inspector._selection = ()
        except (OSError, ValueError, RuntimeError) as exc:
            self.error = str(exc)

    def undo(self) -> None:
        try:
            if self.project != project_context.snapshot() or self.root != str(self.browser.service.store.root):
                raise ValueError("The asset changed; review tags again")
            skipped = undo_tags(self.browser.service.store, self.receipts)
            self.receipts = ()
            self.phase = "review"
            self.error = "Manually edited tags were kept" if skipped else ""
            self.browser.refresh(force=True)
            self.browser.inspector._selection = ()
        except (OSError, ValueError, RuntimeError) as exc:
            self.error = str(exc)

    def _button(self, key: str, label: str, width: float, *, tone: str = "", quiet: bool = False) -> bool:
        clicked = draw_browser_button("##AssetTags:" + key, _T(label, "AssetLibraryTags"), width,
                                      unit=self.browser.unit, tone=tone, height=30, quiet=quiet)
        self.browser._rect("ai:" + key)
        return clicked

    def _image(self, path: str, width: float, height: float) -> None:
        start = imgui.get_cursor_screen_pos()
        tex = TexturePool.get_tex_id_async(path, max_dimension=256)
        texture = TexturePool.get_tex(tex)
        if texture and texture.width and texture.height:
            scale = min(width / texture.width, height / texture.height)
            w, h = texture.width * scale, texture.height * scale
            lo = (start[0] + (width - w) / 2, start[1] + (height - h) / 2)
            imgui.get_window_draw_list().add_image(tex, lo, (lo[0] + w, lo[1] + h))
        imgui.dummy((width, height))

    def _thumbnails(self, width: float) -> None:
        unit = self.browser.unit
        sources = self._batch_previews()
        paths = [path for item in sources for path in item.paths]
        if not paths:
            paths = [row.path if row.kind == "image" else self.browser.service.model_previews.request(row.managed, self.browser.app)
                     for row in self.browser.resolve(self.keys) if row.kind == "image" or row.kind == "model" and row.managed]
            paths = [path for path in paths if path]
        count = max(1, int(width / (48 * unit)))
        for index, path in enumerate(paths[:count]):
            if index:
                imgui.same_line()
            self._image(path, 42 * unit, 42 * unit)

    def _batch_previews(self) -> tuple[FrozenTagSource, ...]:
        return tuple(self.frozen[source.asset_id] for source in self.job.sources if source.asset_id in self.frozen) if self.job else ()

    def _setup(self, width: float) -> None:
        unit = self.browser.unit
        imgui.text_disabled(_T("{count} selected assets").format(count=len(self.keys)))
        self._thumbnails(width)
        imgui.dummy((1, 12 * unit))
        row_start = imgui.get_cursor_screen_pos()
        imgui.text_disabled(_T("Vision model"))
        imgui.set_cursor_screen_pos((row_start[0] + 73 * unit, row_start[1] - 6 * unit))
        _, self.model_key = self.picker.draw(get_shared_config(), self.model_key, width=max(1, width - 73 * unit), height=28 * unit, vision=True)
        self.browser._rect("ai:model")
        imgui.set_cursor_screen_pos((row_start[0], row_start[1] + 29 * unit))
        resolved = resolve_tag_language(self.options.language, active_locale())
        value_label = (_T("Blender · {language}").format(language=_T(TAG_LANGUAGE_NAMES[resolved]))
                       if self.options.language == "auto" else "")
        language = draw_tag_select("##TagLanguage", "Tag language", self.options.language,
            (("auto", "Follow Blender"), *TAG_LANGUAGE_NAMES.items()), width, unit=unit, value_label=value_label)
        self.browser._rect("ai:language")
        if language != self.options.language:
            self.browser.state.tag_language = language
            self.browser.persist()
        limit = draw_tag_select("##TagLimit", "Tags per asset", str(self.options.limit),
            (("5", "5"), ("8", "8"), ("12", "12")), width, unit=unit)
        self.browser._rect("ai:limit")
        self.options = replace(self.options, language=language, limit=int(limit))
        imgui.spacing()
        imgui.text_disabled(_T("Recognize"))
        chips = tuple(FilterChip(key, _T(label, "AssetLibraryTags"), active=key in self.options.categories)
                      for key, label in (("subject", "Subject"), ("style", "Style"), ("usage", "Intended use")))
        result = draw_filter_strip("##TagCategory:", chips, width, unit=unit)
        if result.action:
            selected = list(self.options.categories)
            selected.remove(result.action) if result.action in selected else selected.append(result.action)
            self.options = replace(self.options, categories=tuple(selected))
        for name, label in (("prefer_existing", "Prefer existing tags"), ("skip_tagged", "Only untagged assets"),
                            ("auto_apply", "Append automatically")):
            value = draw_tag_switch("##TagSwitch:" + name, label, self.options.__dict__[name], width, unit=unit)
            self.browser._rect("ai:" + name)
            self.options = replace(self.options, **{name: value})
        imgui.separator()
        imgui.push_style_color(imgui.Col.TEXT, asset_browser_colors()["muted"])
        try:
            imgui.text_wrapped(_T("Previews will be sent to this provider."))
            imgui.text_wrapped(_T("Review usage billing before running."))
        finally:
            imgui.pop_style_color()

    def _review(self, width: float) -> None:
        unit = self.browser.unit
        ids = list(self.proposals)
        if not ids:
            imgui.text_wrapped(_T("No tags selected"))
            return
        if self.current not in ids:
            self.current = ids[0]
        start = imgui.get_cursor_screen_pos()
        imgui.text_disabled(_T("{count} completed", "AssetLibraryTags").format(count=len(ids)))
        nav_x = start[0] + width - 92 * unit
        imgui.set_cursor_screen_pos((nav_x, start[1] - 5 * unit))
        index = ids.index(self.current)
        if draw_browser_icon_button("##TagPrevious", material_icon("back"), "Previous", unit=unit):
            self.current = ids[(index - 1) % len(ids)]
        self.browser._rect("ai:previous")
        imgui.set_cursor_screen_pos((nav_x + 28 * unit, start[1] - 5 * unit))
        draw_ellipsized_text(imgui.get_window_draw_list(), imgui.get_cursor_screen_pos(),
                            (nav_x + 64 * unit, start[1] + 23 * unit),
                            f"{ids.index(self.current) + 1} / {len(ids)}", asset_browser_colors()["muted"], align=(.5, .5))
        imgui.set_cursor_screen_pos((nav_x + 64 * unit, start[1] - 5 * unit))
        if draw_browser_icon_button("##TagNext", material_icon("next"), "Next", unit=unit):
            self.current = ids[(ids.index(self.current) + 1) % len(ids)]
        self.browser._rect("ai:next_asset")
        source = self.frozen[self.current]
        imgui.set_cursor_screen_pos((start[0], start[1] + 33 * unit))
        self._image(source.paths[0], 48 * unit, 64 * unit)
        self.browser._rect("ai:review_thumbnail")
        name_lo = (start[0] + 60 * unit, start[1] + 43 * unit)
        draw_ellipsized_text(imgui.get_window_draw_list(), name_lo,
                            (start[0] + width, name_lo[1] + 24 * unit), source.source.name,
                            asset_browser_colors()["text"], align=(0, .5))
        imgui.set_cursor_screen_pos(name_lo)
        imgui.dummy((max(1, width - 60 * unit), 24 * unit))
        self.browser._rect("ai:review_name")
        imgui.set_cursor_screen_pos((start[0], start[1] + 110 * unit))
        proposal = self.proposals[self.current]
        for category, label in (("subject", "Subject"), ("style", "Style"), ("usage", "Intended use"), ("color", "Colors")):
            candidates = [(i, tag) for i, tag in enumerate(proposal.candidates)
                          if tag.category == category and not tag.uncertain]
            if not candidates:
                continue
            imgui.spacing()
            imgui.text_disabled(_T(label, "AssetLibraryTags"))
            self._suggestions(proposal, tuple(i for i, _ in candidates), width)
        asset = self.browser.snapshot.assets.get(self.current)
        if asset and asset.tags:
            imgui.separator()
            imgui.text_disabled(_T("Existing tags"))
            imgui.text_wrapped(" · ".join(asset.tags))
        uncertain = tuple(i for i, tag in enumerate(proposal.candidates) if tag.uncertain)
        if uncertain:
            imgui.spacing()
            if any(tag.language_mismatch for tag in proposal.candidates):
                imgui.text_wrapped(_T("Some tags need language review"))
            self._uncertain_open = draw_browser_fold("##TagUncertain", "Needs confirmation",
                self._uncertain_open, width, unit=unit)
            self.browser._rect("ai:uncertain")
            if self._uncertain_open:
                self._suggestions(proposal, uncertain, width)

    def _suggestions(self, proposal: TagProposal, indices: tuple[int, ...], width: float) -> None:
        unit, x = self.browser.unit, 0.0
        for i in indices:
            tag = proposal.candidates[i]
            size = min(width, imgui.calc_text_size(tag.label)[0] + 34 * unit)
            if x and x + size <= width:
                imgui.same_line(0, 5 * unit)
            else:
                x = 0
            if draw_tag_suggestion("##SuggestedTag:" + str(i), TagSuggestion(tag.label, i not in proposal.excluded, tag.uncertain), unit=unit, width=width):
                proposal.excluded.remove(i) if i in proposal.excluded else proposal.excluded.add(i)
            self.browser._rect("ai:tag:" + str(i))
            x += size + 5 * unit

    def draw(self, width: float, height: float) -> None:
        unit = self.browser.unit
        start = imgui.get_cursor_pos_y()
        if draw_browser_icon_button("##AITagBack", material_icon("back"), "Back", unit=unit):
            self.close()
            return
        self.browser._rect("ai:back")
        imgui.same_line()
        imgui.text(_T("AI tags"))
        imgui.spacing()
        if self.phase == "setup":
            self._setup(width)
        elif self.phase != "review":
            self._thumbnails(width)
            imgui.text_disabled(_T("{count} assets").format(count=len(self._batch_previews())))
        if self.phase == "approval" and self.job:
            imgui.text_wrapped(self.job.model.provider + " / " + self.job.model.label)
            imgui.text_wrapped(_T("Tag language") + ": " + _T(TAG_LANGUAGE_NAMES[self.job.options.language]))
            imgui.text_wrapped(_T("Previews will be sent to this provider."))
            imgui.text_wrapped(_T("Billed by usage: {source}. No fixed quote is available.").format(source=billing_source(self.job.model)))
            imgui.text_wrapped(_T("Videos use three sampled frames; models use their cover image."))
            imgui.text_disabled(_T("{count} images to upload").format(count=sum(len(item.paths) for item in self._batch_previews())))
        elif self.phase == "preparing":
            imgui.text_disabled(_T("Preparing previews…"))
        elif self.phase == "running":
            completed = sum(source.asset_id in self.proposals or source.asset_id in self.errors for source in self.job.sources)
            imgui.text_disabled(_T("Recognizing {done} / {total}").format(done=completed, total=len(self.job.sources)))
            if self.current in self.frozen:
                imgui.text_wrapped(self.frozen[self.current].source.name)
        elif self.phase == "review":
            self._review(width)
        elif self.phase == "applied":
            imgui.text_wrapped(_T("Added {tags} tags to {assets} assets").format(tags=sum(len(receipt.added) for receipt in self.receipts), assets=len(self.receipts)))
        if self.errors:
            imgui.spacing()
            for key, error in self.errors.items():
                source = next((item for item in self.job.sources if item.asset_id == key), None) if self.job else None
                imgui.text_wrapped((source.name + ": " if source else "") + _T(error))
        if self.error:
            imgui.text_wrapped(_T(self.error))
        imgui.set_cursor_pos_y(max(imgui.get_cursor_pos_y() + 16 * unit, start + height - 100 * unit))
        if self.phase == "setup":
            if self._button("next", "Next", width, tone="primary"):
                self.prepare()
        elif self.phase == "approval":
            if self._button("approve", "Confirm and run", width, tone="primary"):
                self.approve()
        elif self.phase == "review":
            assets = self.browser.snapshot.assets
            additions = 0
            for key, proposal in self.proposals.items():
                existing = {tag.casefold() for tag in assets[key].tags} if key in assets else set()
                additions += sum(tag.casefold() not in existing for tag in proposal.selected)
            imgui.text_disabled(_T("{tags} new tags · {assets} assets", "AssetLibraryTags").format(
                tags=additions, assets=len(self.proposals)))
            if self._button("apply", "Apply all", width, tone="primary"):
                self.apply()
            if self.errors and self._button("retry", "Retry failed assets", width):
                self.keys = tuple(row.key for row in self.browser.rows if row.managed and row.managed.id in self.errors)
                self.phase, self._retry = "setup", True
        elif self.phase == "applied":
            if self._button("undo", "Undo this addition", width):
                self.undo()
        if self.phase in {"running", "preparing"}:
            if self._button("cancel", "Cancel remaining", width):
                if self.job:
                    self.job.cancel.set()
                else:
                    self.phase = "setup"
                imgui.text_wrapped(_T("Requests already sent may still incur charges."))
        elif self._button("close", "Done" if self.phase == "applied" else "Discard suggestions" if self.phase == "review" else "Cancel", width, quiet=self.phase == "review"):
            self.close()
