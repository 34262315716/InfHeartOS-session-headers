"""Left theme producer; the existing asset browser remains an independent window."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import time
from typing import TYPE_CHECKING, Callable

import bpy
from slimgui import imgui

from .asset_picker import AssetPicker
from ..theme_collections.service import ThemeCollectionService
from ..theme_collections.plan import ThemePlan, ROUTES, RECIPES, KINDS
from ..theme_collections import blender_scene
from ..theme_collections.tool_scope import KIND
from ..generation import GenerationService, GenerationServiceError
from ..gui.app.style_scopes import push_text_input
from ..gui.asset_browser_chrome import draw_browser_button, draw_browser_fold, draw_browser_icon_button
from ..gui.components.theme_cards import ThemeCover, ThemeProductionRow, draw_theme_row, draw_theme_cover
from ..gui.display_scale import ui_unit
from ..gui.material_symbols import material_icon
from ..gui.panel_header import PanelHeaderState, draw_panel_header
from ..panels.types import AIStudioPanelType
from ...i18n import _T
from ...logger import logger

if TYPE_CHECKING:
    from ..panels.app import AIStudio

ROUTE_LABELS = {'reuse': 'Reuse', 'parametric': 'Parametric', 'generate': 'Generate', 'manual': 'Manual'}
CHOICE_LABELS = dict(ROUTE_LABELS, image='Image', model='Model', video='Video', material='Material',
    box='Box', cylinder='Cylinder', fence='Fence', workbench='Workbench', mechanical_arm='Mechanical arm')


class ThemeGenerationPanel:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.key = ''
        self.name = ''
        self.brief = ''
        self.references: list[str] = []
        self.raw: dict = {}
        self.revision = 0
        self.selected = ''
        self.expanded = False
        self.references_open = True
        self.settings_open = True
        self.advanced = False
        self.plan_text = ''
        self.picker: AssetPicker | None = None
        self.error = ''
        self.message = ''
        self.pending_scene: tuple[str, bool, list[dict], str] | None = None
        self._header = PanelHeaderState()
        self._token: tuple | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='theme-assets')
        self._future: Future[None] | None = None
        self._poll_at = 0.0
        self.controls: dict[str, tuple] = {}
        self._root = ''
        self.purpose = 'Still image'
        self.asset_scope = ['Architecture', 'Equipment', 'Props']
        self._bind_slot = ''
        self._picker_identity: tuple[str, str] | None = None
        self.scene_selected = ''
        self.instance_selected = ''
        self._loaded: dict = {}

    @property
    def service(self) -> ThemeCollectionService:
        return ThemeCollectionService(self.app.asset_library_ui.service.store)

    @property
    def unit(self) -> float:
        return ui_unit(self.app.screen_scale)

    def _action(self, callback: Callable[[], None]) -> None:
        identity = (str(self.service.store.root), self.key, self.revision)
        def perform(_context: bpy.types.Context) -> None:
            try:
                if identity != (str(self.service.store.root), self.key, self.revision):
                    raise ValueError('The theme changed; repeat the action in the current theme')
                callback()
                self.error = ''
            except Exception as exc:
                logger.exception('Theme operation failed')
                self.error = _T(str(exc), 'ThemeCollection')
        self.app.schedule_action(perform)

    def open_collection(self, key: str) -> None:
        collection = self.service.get(key)
        self.key, self.name = key, collection.name
        self._root = str(self.service.store.root)
        self.purpose = collection.theme.get('settings', {}).get('purpose', 'Still image')
        self.asset_scope = collection.theme.get('settings', {}).get('scope', ['Architecture', 'Equipment', 'Props'])
        theme = collection.theme
        self.brief, self.references = theme['brief'], list(theme['references'])
        self.raw, self.revision = deepcopy(theme['plan']), theme['revision']
        self.plan_text = json.dumps(self.raw, ensure_ascii=False, indent=2)
        self.selected = self.raw.get('slots', [{}])[0].get('id', '') if self.raw else ''
        self.expanded = bool(self.raw)
        self.references_open = not bool(self.raw)
        self.settings_open = not bool(self.raw)
        self.pending_scene = None
        self.error = ''
        self._token = self.service.store.snapshot_token()
        self._loaded = dict(name=self.name, brief=self.brief, references=list(self.references), purpose=self.purpose, scope=list(self.asset_scope), plan=deepcopy(self.raw))

    def new(self) -> None:
        self.key, self.name, self.brief, self.references, self.raw = '', '', '', [], {}
        self.revision = 0
        self._loaded = {}
        self.expanded = False
        self.references_open = self.settings_open = True
        self.error = self.message = ''
        self.selected = self.scene_selected = self.instance_selected = ''
        self.pending_scene = None
        self.plan_text = ''
        self.purpose = 'Still image'
        self.asset_scope = ['Architecture', 'Equipment', 'Props']
        if self.picker:
            self.picker.close()
            self.picker = None

    def brief_changed(self) -> bool:
        return any(self._loaded.get(k) != v for k, v in dict(name=self.name, brief=self.brief, references=self.references, purpose=self.purpose, scope=self.asset_scope).items())

    def dirty(self) -> bool:
        return self.brief_changed() or self.raw != self._loaded.get('plan', {})

    def save_brief(self) -> None:
        if self.key and self.brief_changed():
            self.service.update_brief(self.key, self.name, self.brief, self.references, self.revision, settings={'purpose': self.purpose, 'scope': self.asset_scope})
        elif not self.key:
            self.key = self.service.create(self.name, self.brief, self.references, settings={'purpose': self.purpose, 'scope': self.asset_scope}).id
        self.open_collection(self.key)

    def derive(self) -> None:
        self.save_brief()
        collection = self.service.get(self.key)
        session = self.app.agent_panel.service.create_session()
        session.title = self.name
        session.tool_scope = dict(schema=1, kind=KIND, phase='plan', root=str(self.service.store.root.resolve()),
                                  collection_id=self.key, revision=collection.theme['revision'])
        self.service.set_session(self.key, session.id)
        prompt = ('Develop an editable theme collection production plan from this brief. Use get_theme_collection first. '
            'Reuse supplied assets where appropriate. Include representative sample assets, a small reusable assembly and a scene. '
            'Model generation requires a concept image asset dependency or an existing image reference. Do not claim unsupported rigs or deliverables. '
            'Use parametric modules for repeatable architecture and one mechanical pivot sample if relevant. '
            'Keep the first batch bounded (8–12 assets). Use submit_theme_plan to save the complete plan and stop. '
            'Names, style and assumptions should use the language of the brief. Brief:\n' + self.brief + '\nPurpose: ' + self.purpose + '\nAsset scope: ' + ', '.join(self.asset_scope))
        snapshot = self.service.store.load()
        paths = [str(self.service.store.managed_path(snapshot.assets[k])) for k in self.references]
        self._send(session.id, prompt, attachment_paths=paths)
        self.message = _T('Planning…', 'ThemeCollection')

    def _send(self, session_id: str, prompt: str, *, attachment_paths: list[str] | None = None) -> None:
        service = self.app.agent_panel.service
        if service.send(session_id, prompt, attachment_paths=attachment_paths,
                        origin_label=_T('Theme generation', 'ThemeCollection')):
            return
        error = service.input_error(session_id)
        if error is not None:
            raise ValueError(error.format_reason(_T))
        raise ValueError('The Agent could not start; open its task conversation for details')

    def save_plan(self, raw: dict | None = None) -> None:
        proposal = deepcopy(raw if raw is not None else self.raw)
        if self.brief_changed():
            self.save_brief()
        self.service.propose(self.key, proposal, self.revision)
        selected = self.selected
        self.open_collection(self.key)
        self.selected = selected

    def confirm(self) -> None:
        self.save_plan()
        self.service.confirm(self.key, self.revision)
        self.message = _T('Plan confirmed', 'ThemeCollection')

    def produce(self, slot_id: str) -> None:
        if self.dirty():
            raise ValueError('Save and confirm the current plan first')
        collection = self.service.get(self.key)
        digest = collection.theme['confirmed']
        slot = self.service.validate_slot(self.key, slot_id, digest).slot(slot_id)
        if slot.route == 'reuse':
            self.service.bind_asset(self.key, slot.id, slot.asset_id, digest)
        elif slot.route == 'parametric':
            blender_scene.build_asset(self.service, self.key, slot.id, digest)
        elif slot.route == 'manual':
            self.pick_reference(bind_slot=slot.id)
        else:
            session = self.app.agent_panel.service.create_session()
            session.title = self.name + ' · ' + slot.name
            session.tool_scope = dict(schema=1, kind=KIND, phase='produce', root=str(self.service.store.root.resolve()),
                collection_id=self.key, revision=self.revision, digest=digest, slot_id=slot.id)
            self.service.set_session(self.key, session.id)
            prompt = ('Produce exactly the confirmed asset for this session. Read get_theme_collection and list_generation_models. '
                'Use the matching built-in generation tool once; its normal cost approval must remain. '
                'Use theme references or completed dependency images as inputs. If a required image is absent, explain the blocker and stop. '
                'Do not invent a result or submit an extra job. Asset: ' + slot.name + '\n' + slot.prompt + '\nStyle: ' + collection.theme['plan']['style'])
            self._send(session.id, prompt)
        self.message = _T('Production started', 'ThemeCollection')

    def pick_reference(self, *, bind_slot: str = '') -> None:
        if self.picker:
            self.picker.close()
        self._bind_slot = bind_slot
        self._picker_identity = (str(self.service.store.root), self.key)
        self.picker = AssetPicker(self.app)
        self.picker.accepted = (('model' if ThemePlan.parse(self.raw).slot(bind_slot).kind == 'material' else ThemePlan.parse(self.raw).slot(bind_slot).kind),) if bind_slot else ('image','model','video','group')

    def open_library(self) -> None:
        window = self.app.settings_panel._history_window
        window.browser.state.section = 'themes'
        window.browser.state.theme_key = self.key
        window.browser.state.theme_tab = 'overview'
        window.open()

    def continue_new(self) -> None:
        self.app.settings_panel._history_window.close()
        self.app.select_active_panel(AIStudioPanelType.THEME_GENERATION)

    def continue_theme(self, key: str) -> None:
        self.open_collection(key)
        self.app.settings_panel._history_window.close()
        self.app.select_active_panel(AIStudioPanelType.THEME_GENERATION)

    def view_chat(self) -> None:
        session_id = self.service.get(self.key).theme['session_id']
        if session_id:
            self.app.agent_panel._switch_session(session_id)
            self.app.select_active_panel(AIStudioPanelType.AI_AGENT)

    @staticmethod
    def _poll(owner: ThemeCollectionService, key: str) -> None:
        for task_id, job in owner.get(key).theme['jobs'].items():
            if job.get('collected'):
                continue
            try:
                snapshot = GenerationService.get_instance().get_existing_task(task_id)
                owner.collect_output(key, task_id, snapshot.to_dict())
            except (GenerationServiceError, ValueError, OSError) as exc:
                owner.job_error(key, task_id, str(exc))

    def tick(self) -> None:
        owner = self.service
        if str(owner.store.root) != self._root:
            self._root = str(owner.store.root)
            self.new()
            themes = [c for c in owner.store.load().collections.values() if c.theme]
            if themes:
                self.open_collection(max(themes, key=lambda c: c.theme.get('updated_at', 0)).id)
        if self.picker:
            payload = self.picker.draw()
            if payload and self._picker_identity != (str(owner.store.root), self.key):
                self.picker.close()
                self.picker = None
                self.error = _T('The theme changed; choose references again', 'ThemeCollection')
            elif payload:
                slot_id, key = self._bind_slot, self.key
                digest = owner.get(key).theme['confirmed'] if slot_id else ''
                importer = self.app.asset_library_ui.service.importer
                def receive() -> None:
                    assets = importer.import_dragged_assets(payload.items if payload.items else [payload])
                    if slot_id:
                        if len(assets) != 1:
                            raise ValueError('Select one asset')
                        owner.bind_asset(key, slot_id, assets[0].id, digest)
                    else:
                        self.references = list(dict.fromkeys(self.references + [a.id for a in assets]))
                self._action(receive)
                self.picker.close()
                self.picker = None
            elif self.picker.cancelled:
                self.picker.close()
                self.picker = None
        if self._future is not None and self._future.done():
            try:
                self._future.result()
            except Exception as exc:
                self.error = _T(str(exc), 'ThemeCollection')
                logger.warning('Theme output refresh: %s', exc)
            self._future = None
        if self._future is None and time.monotonic() > self._poll_at:
            self._poll_at = time.monotonic() + 2
            # Continue collecting every theme's submitted jobs after navigation/reopen.
            pending = [c.id for c in owner.store.load().collections.values() if c.theme and
                       any(not j.get('collected') for j in c.theme['jobs'].values())]
            if pending:
                self._future = self._executor.submit(self._poll_all, owner, pending)
            if self.key:
                try:
                    theme = owner.get(self.key).theme
                    if theme['revision'] != self.revision:
                        if self.dirty():
                            self.error = _T('The theme changed; reload the latest plan or save your draft elsewhere', 'ThemeCollection')
                        else:
                            self.open_collection(self.key)
                            self.message = ''
                except ValueError as exc:
                    self.new()
                    self.error = _T(str(exc), 'ThemeCollection')

    @classmethod
    def _poll_all(cls, owner: ThemeCollectionService, keys: list[str]) -> None:
        for key in keys:
            try:
                cls._poll(owner, key)
            except (ValueError, OSError) as exc:
                logger.warning('Theme collection refresh %s: %s', key, exc)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)
        if self.picker:
            self.picker.close()

    def button(self, ident: str, label: str, width: float, *, tone: str = '', icon: str = '') -> bool:
        clicked = draw_browser_button('##theme:' + ident, _T(label, 'ThemeCollection'), width, unit=self.unit, tone=tone, icon=icon)
        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        self.controls[ident] = (*lo,hi[0]-lo[0],hi[1]-lo[1])
        return clicked

    def _input(self, ident: str, value: str, width: float, *, multiline: bool = False) -> str:
        scope = push_text_input()
        try:
            imgui.set_next_item_width(width)
            if multiline:
                return imgui.input_text_multiline(ident, value, (width, (260 if ident == '##ThemePlanJSON' else 76)*self.unit))[1]
            return imgui.input_text(ident, value)[1]
        finally:
            scope.pop()

    def preview_scene(self, scene_id: str, graybox: bool) -> None:
        theme = self.service.get(self.key).theme
        plan = self.service.validate_execution(self.key, theme['confirmed'])
        scene = next(s for s in plan.scenes if s.id == scene_id)
        self.pending_scene = scene_id, graybox, blender_scene.scene_diff(self.service, self.key, scene, graybox=graybox), plan.digest

    def apply_scene(self) -> None:
        if not self.pending_scene:
            return
        scene_id, graybox, reviewed, reviewed_digest = self.pending_scene
        theme = self.service.get(self.key).theme
        plan = self.service.validate_execution(self.key, theme['confirmed'])
        scene = next(s for s in plan.scenes if s.id == scene_id)
        if plan.digest != reviewed_digest:
            raise ValueError('The plan changed; review the changes again')
        if reviewed != blender_scene.scene_diff(self.service, self.key, scene, graybox=graybox):
            raise ValueError('The scene changed; review the changes again')
        bpy.ops.ed.undo_push(message='Theme assembly')
        blender_scene.assemble(self.service, self.key, scene_id, theme['confirmed'], graybox=graybox)
        bpy.ops.ed.undo_push(message='Theme assembly applied')
        self.pending_scene = None

    def draw(self) -> None:
        if self.app.active_panel != AIStudioPanelType.THEME_GENERATION:
            return
        unit = self.unit
        width = imgui.get_content_region_avail()[0]
        result = draw_panel_header(self.app.font_manager, self._header, 'ThemeGenerator', _T('Theme generation', 'ThemeCollection'),
            material_icon('groups'), label='INFHEART', compact=True)
        if result.closed:
            self.app.select_active_panel(AIStudioPanelType.NONE)
            return
        imgui.spacing()
        self.draw_content(width)

    def draw_content(self, width: float) -> None:
        unit = self.unit
        half = max(50, (width-8*unit)/2)
        if self.button('library', 'Collections', half, icon=material_icon('cards')):
            self.open_library()
        imgui.same_line()
        if self.button('new', 'New theme', half, icon=material_icon('new')):
            self.new()
        imgui.spacing()
        imgui.text_disabled(_T('Collection name', 'ThemeCollection'))
        self.name = self._input('##ThemeName', self.name, width)
        imgui.text_disabled(_T('Brief', 'ThemeCollection'))
        self.brief = self._input('##ThemeBrief', self.brief, width, multiline=True)
        self.references_open = draw_browser_fold('##ThemeReferences', _T('References', 'ThemeCollection'), self.references_open, width, unit=unit)
        if self.references_open:
            snapshot = self.service.store.load()
            for index, key in enumerate(list(self.references)):
                asset = snapshot.assets.get(key)
                image = str(self.service.store.managed_path(asset)) if asset and asset.media_type.value == 'image' else ''
                if index % 2:
                    imgui.same_line()
                if draw_theme_cover(ThemeCover(key, asset.display_name if asset else _T('Missing asset', 'ThemeCollection'), _T('Remove reference', 'ThemeCollection'), image, compact=True), half, unit=unit):
                    self.references.remove(key)
            if self.button('pick', 'Choose from asset library', width, tone='reference_action', icon=material_icon('add_link')):
                self.pick_reference()
        self.settings_open = draw_browser_fold('##ThemeSettings', _T('Theme settings', 'ThemeCollection'), self.settings_open, width, unit=unit)
        if self.settings_open:
            self.purpose = self.choice('purpose', self.purpose, ('Still image', 'Animation', 'Real-time'), width)
            for index, label in enumerate(('Architecture', 'Equipment', 'Props', 'Characters', 'Materials')):
                if index % 2:
                    imgui.same_line()
                if draw_browser_button('##ThemeScope:'+label, _T(label, 'ThemeCollection'), half, unit=unit, active=label in self.asset_scope):
                    self.asset_scope.remove(label) if label in self.asset_scope else self.asset_scope.append(label)
        session_id = self.service.get(self.key).theme.get('session_id', '') if self.key else ''
        imgui.begin_disabled(bool(session_id and self.app.agent_panel.service.is_running(session_id)))
        if self.button('derive', 'Derive collection', width, tone='import_action', icon=material_icon('image_edit_ai')):
            self._action(self.derive)
        imgui.end_disabled()
        if self.key:
            theme = self.service.get(self.key).theme
            session_id = theme.get('session_id','')
            if session_id and self.app.agent_panel.service.is_running(session_id):
                imgui.text(_T('Working…', 'ThemeCollection'))
                if self.button('stop', 'Stop', half):
                    self.app.agent_panel.service.stop(session_id)
            for job in theme['jobs'].values():
                if job.get('poll_error'):
                    imgui.text_wrapped(_T('Task unavailable', 'ThemeCollection') + ': ' + str(job['poll_error']))
                elif job.get('binding_error'):
                    imgui.text_wrapped(_T(job['binding_error'], 'ThemeCollection'))
                elif job.get('snapshot', {}).get('status') in {'failed', 'cancelled'}:
                    imgui.text_wrapped(_T('Failed', 'ThemeCollection') + ': ' + str(job['snapshot'].get('error_message') or ''))
            if session_id and self.button('chat', 'View task conversation', width):
                self.view_chat()
            if self.raw:
                self.expanded = draw_browser_fold('##ThemePlan', _T('Production plan', 'ThemeCollection'), self.expanded, width, unit=unit)
                if self.expanded:
                    self.draw_plan(width, theme)
        if self.message:
            imgui.text_wrapped(self.message)
        if self.error:
            imgui.text_wrapped(_T(self.error, 'ThemeCollection'))
            if self.key and self.button('reload', 'Reload latest plan', width):
                self.open_collection(self.key)

    def draw_plan(self, width: float, theme: dict) -> None:
        unit = self.unit
        self.raw['style'] = self._input('##ThemeStyle', self.raw['style'], width, multiline=True)
        for slot in self.raw['slots']:
            jobs = [j for j in theme['jobs'].values() if j['slot_id'] == slot['id']]
            status = 'Ready' if slot['id'] in theme['results'] else ('Working…' if any(not j.get('collected') for j in jobs) else 'Pending')
            if draw_theme_row(ThemeProductionRow(slot['id'],slot['name'],_T(ROUTE_LABELS[slot['route']], 'ThemeCollection'),_T(status, 'ThemeCollection'),slot['sample']), width, unit=unit, selected=slot['id']==self.selected):
                self.selected = slot['id']
        slot = next((s for s in self.raw['slots'] if s['id']==self.selected), None)
        if slot:
            imgui.spacing()
            slot['name'] = self._input('##ThemeSlotName',slot['name'],width)
            slot['route'] = self.choice('route', slot['route'], ROUTES, width)
            slot['kind'] = self.choice('kind', slot['kind'], KINDS, width)
            if slot['route'] == 'parametric':
                slot['recipe'] = self.choice('recipe', slot['recipe'], RECIPES, width)
                slot['size'] = self.vector_input('size', slot['size'], width)
            if self.button('sample', 'Sample' if slot['sample'] else 'Add to samples', width):
                slot['sample'] = not slot['sample']
            slot['prompt'] = self._input('##ThemeSlotPrompt',slot['prompt'],width,multiline=True)
            if self.button('save-plan', 'Save plan', width):
                self._action(self.save_plan)
            if theme['confirmed'] and self.raw == theme['plan'] and not self.brief_changed():
                running = any(j['slot_id'] == slot['id'] and not j.get('collected') for j in theme['jobs'].values())
                imgui.begin_disabled(running)
                if self.button('produce', 'Produce selected asset', width,tone='reference_action'):
                    self._action(lambda key=slot['id']: self.produce(key))
                if self.button('bind', 'Bind existing asset', width):
                    self.pick_reference(bind_slot=slot['id'])
                imgui.end_disabled()
        if self.button('confirm', 'Confirm production plan', width,tone='import_action',icon=material_icon('tasks')):
            self._action(self.confirm)
        for assumption in self.raw['assumptions']:
            imgui.text_wrapped(assumption)
        executable = bool(theme['confirmed']) and self.raw == theme['plan'] and not self.brief_changed()
        if any(s['sample'] for s in self.raw['slots']):
            imgui.begin_disabled(not executable)
            if self.button('approve-samples', 'Approve samples', width, tone='reference_action'):
                self._action(lambda: self.service.approve_samples(self.key, theme['confirmed']))
            imgui.end_disabled()
        self.draw_scenes(width, executable=executable)
        self.advanced = draw_browser_fold('##ThemeAdvanced', _T('Edit complete plan', 'ThemeCollection'),self.advanced,width,unit=unit)
        if self.advanced:
            self.plan_text = self._input('##ThemePlanJSON',self.plan_text,width,multiline=True)
            if self.button('apply-json','Apply plan',width):
                self._action(lambda text=self.plan_text: self.save_plan(json.loads(text)))
        if self.pending_scene:
            for change in self.pending_scene[2]:
                imgui.text(change['id'] + ' · ' + _T(change['action'].capitalize(), 'ThemeCollection'))
            if self.button('apply-scene','Apply changes',width,tone='import_action'):
                self._action(self.apply_scene)
            if self.button('cancel-scene','Cancel',width):
                self.pending_scene = None

    def draw_scenes(self, width: float, *, executable: bool) -> None:
        for scene in self.raw.get('scenes',[]):
            opened = self.scene_selected == scene['id']
            if self.button('scene:' + scene['id'], scene['name'], width):
                self.scene_selected = '' if opened else scene['id']
                self.instance_selected = ''
            if not opened:
                continue
            for item in scene['instances']:
                if self.button('instance:'+scene['id']+':'+item['id'], item['id'], width):
                    self.instance_selected = '' if self.instance_selected == item['id'] else item['id']
                if self.instance_selected != item['id']:
                    continue
                if self.button('lock:'+scene['id']+':'+item['id'], 'Unlock instance' if item['locked'] else 'Lock instance', width):
                    item['locked'] = not item['locked']
                for field, label in (('location', 'Position'), ('rotation', 'Rotation'), ('scale', 'Scale')):
                    imgui.text_disabled(_T(label, 'ThemeCollection'))
                    item[field] = self.vector_input(scene['id']+':'+item['id']+':'+field, item[field], width)
            if not executable and self.button('save-scene-plan:'+scene['id'], 'Save plan', width):
                self._action(self.save_plan)
            imgui.begin_disabled(not executable)
            if self.button('gray:' + scene['id'],'Review graybox',width):
                self._action(lambda key=scene['id']: self.preview_scene(key,True))
            if self.button('assemble:' + scene['id'],'Review assembly',width):
                self._action(lambda key=scene['id']: self.preview_scene(key,False))
            if self.button('save-scene:' + scene['id'], 'Save scene to library', width):
                self._action(lambda key=scene['id']: blender_scene.save_scene_asset(self.service, self.key, key))
            imgui.end_disabled()

    def choice(self, key: str, value: str, options: tuple[str, ...], width: float) -> str:
        if self.button('choice:'+key, CHOICE_LABELS.get(value, value), width):
            imgui.open_popup('##ThemeChoice:'+key)
        if imgui.begin_popup('##ThemeChoice:'+key):
            try:
                for option in options:
                    if self.button('option:'+key+':'+option, CHOICE_LABELS.get(option, option), max(140*self.unit,width-20*self.unit)):
                        value=option
                        imgui.close_current_popup()
            finally:
                imgui.end_popup()
        return value

    def vector_input(self, key: str, values: list[float], width: float) -> list[float]:
        scope = push_text_input()
        try:
            imgui.set_next_item_width(width)
            return list(imgui.input_float3('##ThemeVector:'+key, tuple(values), format='%.2f')[1])
        finally:
            scope.pop()
