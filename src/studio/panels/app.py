import bpy
from slimgui import imgui
from bpy.app.translations import pgettext
from contextlib import contextmanager
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..component.online_history_window import OnlineHistoryWindow

from .bubble import BubbleLogger
from .dev_tools import test_webp_animation
from .generation_panel import GenerationPanel
from .history_panel import HistoryPanel
from .notifications import NotificationStack
from .settings_panel import SettingsPanel
from ..component.translation_workbench import TranslationWorkbench
from ..component.environment_generation import EnvironmentGenerationPanel
from ..component.material_generation_panel import MaterialGenerationPanel
from ..component.theme_generation import ThemeGenerationPanel
from ..component.asset_library_move_dialog import AssetLibraryMoveDialog
from .sidebar_panel import SidebarPanel
from .store import StorePanel
from .studio_shell import StudioShell
from .types import AIStudioPanelType
from .utils import _T, _exceptions_equal
from .widget_hooks import WidgetHooks
from ..account import Account
from ..agent.ui import AgentPanel, RoleCenterWindow
from ..assets.ui import AssetLibraryUI
from ..prompt_optimizer.ui import PromptOptimizerUI
from ..model_services import reverse as prompt_reverse
from ..model_services import reverse_selector
from ..audio.sound_manager import SoundManager
from ..clients.universal_client import UniversalClient
from ..clients.wrapper import StudioWrapper
from ..component import Component
from ..component.role_command_bar import RoleCommandBar
from ..component.hero_squad_rail import HeroSquadRail
from ..component.viewport_display import ViewportDisplay
from ..component.scene_action_ui import SceneActionUI
from ..component.master_move import MasterMoveUI
from ..component.activity_island import ActivityIsland
from ..component.generation_placeholder_view import GenerationPlaceholderView
from ..core.generation_placeholders import SWITCH
from ..component.agent_presence import AgentPresence
from ..component.asset_arrangement import AssetArrangementPanel
from ...align_object.arrangement_runtime import discard_settings
from ..component.forge_ui import ForgeUI
from ..component.asset_drop_zones import AssetDropZones
from ..component.generation_draft_ui import GenerationDraftUI
from ..component.refinement_ui import RefinementUI
from ..component.local_reference_ui import LocalReferenceUI
from ..component.focus_actions import FocusActions
from ..component.focus_detail import FocusDetailUI
from ..component.focus_discovery import FocusDiscoveryUI
from ..local_references.scene import is_clean_capture_active
from ..local_references.focus_service import FocusService
from ..local_references.focus_overlay import FocusOverlay
from ..local_references import lifecycle as focus_lifecycle
from ..image_edit.editor_ui import ImageEditModeUI
from ..image_edit.chroma_key_ui import ChromaKeyModeUI
from ..component.action_cards import ActionCardsUI
from ..cards.workspace import CardWorkspace
from ..cards.prompt_inputs import insert_fragment
from ..component.space_map import SpaceMapUI
from ..component.component_center import ComponentCenter
from ..component.user_status_bar import UserStatusBar
from ..component.wallet_companion import WalletCompanion
from ..component.wallet_watcher import WalletWatcher
from ..component.inbox_window import InboxWindow
from .window_focus import WindowFocusMode
from ..component.feedback_window import FeedbackWindow
from ..component.announcements_window import AnnouncementsWindow
from ..component.update_window import UpdateWindow
from ..component.welcome_hub import WelcomeHub
from ..component.customization_wizard import CustomizationWizard
from ..customization import first_run_state
from ..customization.presence import PRESENCE_PRESETS, apply_presence, apply_presence_surfaces, record_surfaces
from ..gui.feedback_policy import configure as configure_feedback, focus_enabled, quiet_session
from ..component.training_center import TrainingCenterUI
from ..gui.asset_drag_payload import bundle_asset_payloads
from ..config.model_registry import ModelConfig, ModelRegistry
from ..config.model_templates import ImageV2Template
from ..core.common import GenerationType
from ..core.generation_state import GenerationStateStore
from ..core.exception import TranslatableExceptionMixin
from ..core.pricing import PriceAmount, PricingService
from ..core.studio_session import StudioSession
from ..gui.app.app import AppHud
from ..gui.app.event import is_keyboard_event
from ..gui.app.themes import (
    get_theme,
    set_corner_radius_scale,
    set_corner_style,
    set_corner_smoothing,
    set_corner_smoothing_scope,
    set_theme,
)
from ..gui.host_context import (
    HostResolution,
    StudioHost,
    capture_studio_host,
    live_host_region,
    resolution_matches_context,
    resolve_studio_host,
)
from ..gui.generation_controls import GenerationCampaignPrice, generation_submit_label
from ..gui.scene_video_player import ScenePlaneVideoPlayer
from ..gui.welcome_media import WelcomeMediaResult
from ..gui.welcome_media_controller import WelcomeMediaController
from ..gui.scene_video_controls import SceneVideoControls
from ..gui.scene_tool_hud import SceneToolHud
from ..gui.scene_focus import SceneFocusController
from ..gui.app.themes.editor import ThemeEditorPanel
from ..gui.app.themes.gallery import ComponentStyleGalleryPanel
from ..gui.confirm_popover import ClearConfirm, add_skip_key, parse_skip_keys
from ..gui.window_bounds import get_viewport_safe_rect
from ..gui.overlay_manager import OverlayManager
from ..gui import effects_policy
from ..gui.panel_transition import PanelEntranceTransition
from ..gui.widgets import pop_pointer_suppression, push_pointer_suppression
from ..gui.asset_drag import AssetDragController, draw_scene_asset_handle
from ..gui.prompt_drag import get_prompt_drag
from ..gui.scene_drop_jobs import cancel_scene_drops
from ..gui.video_preview import VideoPlaybackPreview
from ..gui.viewport_regions import floating_region_at, hidden_region_toggle_at, sidebar_is_expanded
from ..gui.right_panel_yield import RightPanelYield
from ..gui.window_bounds import SharedPanelMargins, get_scene_content_rect
from ..profiler import Profiler, scope_begin, scope_end
from ..selection_tools import SelectionToolController
from ..spaces import CreativeSpaceService
from ...logger import logger
from ...utils import get_pref


_DEBUG_IMAGE_MODEL_ID = "bas-ui-debug-image"
_DEBUG_IMAGE_MODEL_NAME = "UI Debug Preview"
# 枚举 .value 会走 enum.property 描述符; 值不变, 模块级取一次。
_IMAGE_CATEGORY_VALUE = GenerationType.IMAGE.value


class AIStudio(AppHud, Component):
    CACHED_CLIENT: dict[int, "UniversalClient"] = {}
    # Public compatibility index.  An app may have more than one alias while
    # Blender temporarily replaces its Area during screen_full_area().
    CACHED_APP: dict[int, "AIStudio"] = {}

    @staticmethod
    def _area_key(area: bpy.types.Area | None) -> int:
        try:
            return area.as_pointer() if area is not None else 0
        except (ReferenceError, RuntimeError):
            return 0

    @classmethod
    def list_apps(cls) -> list["AIStudio"]:
        # CACHED_APP intentionally exposes every Area alias to legacy callers;
        # public listing must still describe each live Studio only once.
        return list(dict.fromkeys(cls.CACHED_APP.values()))

    @classmethod
    def get_instance(cls, context: bpy.types.Context | None = None) -> "AIStudio | None":
        return cls.resolve_for_context(context if context is not None else bpy.context)

    @classmethod
    def resolve_for_context(cls, context: bpy.types.Context | None) -> "AIStudio | None":
        """Return the Studio owning *context*, including its fullscreen Area.

        Area pointers are only aliases: Blender replaces the VIEW_3D Area while
        entering fullscreen and leaves a placeholder on the parent Screen.
        This resolver deliberately refuses ambiguous candidates so a Studio can
        never migrate to another viewport in the same Blender window.
        """
        if context is None:
            return None
        area = getattr(context, "area", None)
        area_key = cls._area_key(area)
        app = cls.CACHED_APP.get(area_key)
        if app is not None and app.is_owned_context(context):
            app.refresh_host_context(context)
            return app
        if app is not None and cls.CACHED_APP.get(area_key) is app:
            cls.CACHED_APP.pop(area_key, None)
            app._current_area_keys.discard(area_key)
        for candidate in cls.list_apps():
            if candidate is app:
                continue
            if candidate.is_owned_context(context):
                candidate.refresh_host_context(context)
                return candidate
        return None

    def __init__(self, *args, **kwargs):
        host = kwargs.pop("host", None)
        if host is None:
            host = capture_studio_host(bpy.context)
        if host is None:
            raise RuntimeError(
                "InfHeartOS could not resolve the active View3D host"
            )
        super().__init__(*args, **kwargs)
        self._cache_key = host.origin_area_pointer
        self._origin_area_key = self._cache_key
        self._current_area_keys: set[int] = set()
        self._host: StudioHost | None = host
        # Maximized floating windows share one Blender Focus Mode transition.
        self.window_focus = WindowFocusMode(lambda: self.context.window, self.host_area)
        self._host_resolution: HostResolution | None = None
        set_theme(get_pref().ui_theme)
        set_corner_style(get_pref().ui_corner_style)
        configure_feedback(get_pref())
        set_corner_smoothing(getattr(get_pref(), "corner_smoothing", 0.0))
        set_corner_radius_scale(getattr(get_pref(), "corner_radius_scale", 1.0))
        set_corner_smoothing_scope(
            getattr(get_pref(), "corner_smoothing_scope", "CONTROLS")
        )
        self.generation_state_store = GenerationStateStore.get_instance()
        self.generation_state_store.load()
        self.session = StudioSession(AIStudioPanelType.AI_AGENT, StudioWrapper())
        self.scene_mode = False
        self.interface_visible = True
        self._interface_hide_pending = False
        self.right_panel_yield = RightPanelYield()
        self._navigation_revision = 0
        self._local_reference_composer_only = False
        self._local_reference_layout: tuple[AIStudioPanelType, int, bool] | None = None
        # The object rail publishes these each frame; the sampling hint follows them.
        self._scene_asset_handle_rect: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._scene_asset_source_button_rect: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._scene_local_recognition_anchor: tuple[tuple[tuple[float, float], tuple[float, float]], str] | None = None
        self._scene_master_move_anchor: tuple[tuple[tuple[float, float], tuple[float, float]], str] | None = None
        self._scene_master_move_button_rect: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._scene_action_rail_popup = False
        # A grip drag moves the rail from its start corner by the pointer's travel; the result
        # is a pinned viewport fraction, kept here until the scheduled config write lands.
        self._scene_rail_move: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._scene_rail_live_position: tuple[float, float] | None = None
        self._scene_rail_pin_pending = False
        self._scene_rail_pin: tuple[float, float] | None = None
        self.state = Account.get_instance()
        self.state.fetch_model_list_if_needed()
        self.session.mark_model_list_ready(self.state.is_model_list_ready)
        self.client = self.create_client_with_cache()
        self.cache_app_instance()
        self.overlay_manager = OverlayManager(self)
        self.asset_drag = AssetDragController(self)
        self.prompt_drag = get_prompt_drag(self)
        self.selection_tools = SelectionToolController(self)
        self.scene_focus = SceneFocusController(self)
        self.scene_actions = SceneActionUI(self)
        self.master_move = MasterMoveUI(self, self.scene_actions)
        self.forge = ForgeUI(self)
        self.generation_drafts = GenerationDraftUI(self)
        self.refinement = RefinementUI(self)
        self.generation_panel = GenerationPanel(self)
        # Shared by both image-edit modes; logical units preserve the width
        # across mode switches and DPI changes.
        self.image_edit_inspector_width: float | None = None
        # Both image-edit modes use one opt-in policy so switching modes does
        # not silently change whether the source image is overwritten.
        self.image_edit_modify_original = False
        self.image_edit = ImageEditModeUI(self)
        self.chroma_key = ChromaKeyModeUI(self)
        self.asset_focus = FocusService(self)
        self.asset_focus_overlay = FocusOverlay(self.asset_focus)
        focus_lifecycle.attach(self.asset_focus)
        self.asset_drop_zones = AssetDropZones(self)
        self.activity_island = ActivityIsland(self)
        self.agent_presence = AgentPresence(self)
        # Boxes in the scene where generating models will land (the chat's "Generation placeholder" switch).
        self.generation_placeholders = GenerationPlaceholderView(self)
        self.asset_arrangement = AssetArrangementPanel(self)
        self.video_preview = VideoPlaybackPreview()
        self.scene_video_player = ScenePlaneVideoPlayer.acquire()
        self.scene_video_controls = SceneVideoControls(self)
        self.scene_tool_hud = SceneToolHud(self)
        self.spaces = CreativeSpaceService(
            self, on_switch=self._on_space_switched, busy_check=self._space_switch_busy,
        )
        self.space_map = SpaceMapUI(self)
        self.panel_margins = SharedPanelMargins()
        self.asset_library_ui = AssetLibraryUI(f"app_{self._cache_key:x}_{id(self):x}")
        self.prompt_optimizer_ui = PromptOptimizerUI(f"app_{self._cache_key:x}_{id(self):x}")
        self.store_panel = StorePanel(self)
        self.welcome_media = WelcomeMediaController(self._on_welcome_media_result)
        self.settings_panel = SettingsPanel(self)
        self.translation_workbench = TranslationWorkbench(self)
        self._online_history_owned_keys: set[str] = set()
        self._reference_library_window: "OnlineHistoryWindow | None" = None
        self._asset_bench_owned_keys: set[str] = set()
        def invalidate_assets(*args):
            self._invalidate_asset_sources(*args)
        self._asset_load_handler = bpy.app.handlers.persistent(invalidate_assets)
        bpy.app.handlers.load_pre.append(self._asset_load_handler)
        self.history_panel = HistoryPanel(self)
        self.inbox_window = InboxWindow(self)
        self.feedback_window = FeedbackWindow(self)
        self.announcements_window = AnnouncementsWindow(self)
        self.update_window = UpdateWindow(self)
        self.asset_library_move_dialog = AssetLibraryMoveDialog(self)
        # One wallet view per frame for the account center, the HUD battery and Aurora.
        self.wallet = WalletWatcher(self)
        self.wallet_companion = WalletCompanion(self)
        self.user_status_bar = UserStatusBar(self)
        self.sidebar_panel = SidebarPanel(self)
        self.agent_panel = AgentPanel(self)
        self.theme_panel = ThemeGenerationPanel(self)
        self.environment_panel = EnvironmentGenerationPanel(self)
        self.material_panel = MaterialGenerationPanel(self)
        def save_agent_drafts(*args):
            self.agent_panel.flush_local_reference_drafts()
        self._agent_save_handler = bpy.app.handlers.persistent(save_agent_drafts)
        bpy.app.handlers.save_pre.append(self._agent_save_handler)
        self.local_references = LocalReferenceUI(self)
        self.focus_actions = FocusActions(self)
        self.focus_discovery = FocusDiscoveryUI(self)
        self.focus_detail = FocusDetailUI(self)
        self.action_cards = ActionCardsUI(self)
        self.card_workspace = CardWorkspace(self)
        self.hero_squad_rail = HeroSquadRail(self)
        self.component_center = ComponentCenter(self)
        self.role_window = RoleCenterWindow(f"app_{self._cache_key:x}_{id(self):x}")
        self.role_command_bar = RoleCommandBar()
        self.viewport_display = ViewportDisplay(self)
        self._apply_pending_presence_surfaces()
        self.widget_hooks = WidgetHooks(self)
        self.studio_shell = StudioShell(self)
        self.welcome_hub = WelcomeHub()
        self.customization_wizard = CustomizationWizard()
        self._customization_quiet_owner = f"customization:{id(self)}"
        self._customization_escape_owned = False
        self._customization_nav_added = False
        self._customization_first_run = False
        self._customization_open_owned = False
        self._customization_return_settings = False
        self._customization_handoff_active = False
        self._customization_handoff_deadline = 0.0
        self._customization_handoff_disabled = False
        self._customization_shutting_down = False
        self.training_center = TrainingCenterUI(self)
        self.panel_entrance_transition = PanelEntranceTransition(
            self.animation_system
        )
        self.theme_editor = ThemeEditorPanel(self)
        self.component_style_gallery = ComponentStyleGalleryPanel(self)
        self.bubble_logger = BubbleLogger(self)
        self.clear_confirm = ClearConfirm(
            skipped=lambda key: key in parse_skip_keys(get_pref().skipped_clear_confirmations),
            remember=self._remember_skipped_clear_confirmation,
            safe_rect=lambda: get_viewport_safe_rect(self.screen_width, self.screen_height, self.screen_scale),
            fonts=self.font_manager,
        )
        self.notification_stack = NotificationStack(self)
        self.urls = {
            "Disclaimers": "https://shimo.im/docs/1d3aMnalmBf5ep3g/",
            "Feedback": "https://shimo.im/docs/vVqRM5DejgiPwd3y/",
            "Community": "https://shimo.im/docs/8Nk6ed5w6xsEzRqL/",
            "CustomerService": "https://i82j3a0s7f.feishu.cn/docx/OzaTd4A41oCwTSxXxrQcHqddnrf?from=from_copylink",
        }
        self.model_registry = ModelRegistry.get_instance()
        self._pricing_service = PricingService.get_instance()
        self.generation_button_label = "  " + _T("Start")
        self.generation_button_price: PriceAmount | None = None
        self.generation_button_campaign: GenerationCampaignPrice | None = None

        self._last_exception: Exception = None

        state = first_run_state(get_pref())
        namespace = bpy.app.driver_namespace
        if state in {"first_run", "resume"} and not namespace.get("_infheart_customization_claimed", False):
            namespace["_infheart_customization_claimed"] = True
            self.open_customization(first_run=True, resume=True)
        SoundManager.get_instance().play_ui_sound("button", "click", sound_key="panelopen")

    def open_customization(self, *, first_run: bool = False, resume: bool = False, simulation: bool = False,
                           return_to_settings: bool = False) -> bool:
        """Open a local draft without replacing live presentation preferences."""
        if self._customization_handoff_active or self._customization_shutting_down:
            return False
        if simulation and not get_pref().use_debug_mode:
            return False
        view_scale = max(.1, bpy.context.preferences.view.ui_scale)
        system_scale = bpy.context.preferences.system.ui_scale or view_scale
        if not self.customization_wizard.open(get_pref(), first_run=first_run, resume=resume, simulation=simulation,
                                              on_complete=self._customization_closed,
                                              automatic_scale_percent=100.0 * system_scale / view_scale,
                                              view_ui_scale=view_scale):
            return False
        self._customization_open_owned = True
        self._customization_first_run = first_run and not simulation
        self._customization_return_settings = return_to_settings
        self._presence_before_customization = get_pref().assistant_presence
        if self._customization_first_run:
            self.training_center.suspend_customization_invitation()
        self.welcome_hub.dismiss()
        self.welcome_hub.set_toggle_button_rect(None)
        self.release_keyboard_focus(keep_pinned=False)
        self.restore_keyboard_focus()
        self._customization_nav_added = not bool(self.io.config_flags & imgui.ConfigFlags.NAV_ENABLE_KEYBOARD)
        self.io.config_flags |= imgui.ConfigFlags.NAV_ENABLE_KEYBOARD
        quiet_session(self._customization_quiet_owner, True)
        return True

    def _customization_closed(self, status: str) -> None:
        if not self._customization_open_owned:
            return
        self._customization_open_owned = False
        level = get_pref().assistant_presence
        if status == "applied" and level != getattr(self, "_presence_before_customization", level):
            # The wizard writes preference values only; a new companion level
            # also shows or hides the hero bar and cards it names.
            self.choose_presence(level, surfaces_only=True)
        if self._customization_first_run and not self._customization_shutting_down:
            self.training_center.offer_after_customization()
        if status in {"applied", "simulated"} and not self._customization_shutting_down:
            self._customization_handoff_active = True
            values = self.customization_wizard._live_values()
            reduced = effects_policy.reduced_motion() or (
                values.get("ui_reduce_motion", False) or values.get("ui_effects_profile") == "LOW")
            self._customization_handoff_deadline = monotonic() + (0.0 if reduced else 0.30)
            if not reduced:
                self.panel_entrance_transition.restart(opaque=True, duration=0.30, stagger=False)
            self._tick_customization_handoff()
            return
        self._finish_customization_handoff()

    def _tick_customization_handoff(self) -> None:
        if self._customization_handoff_active and (
                monotonic() >= self._customization_handoff_deadline or effects_policy.reduced_motion()):
            self._finish_customization_handoff()

    def _finish_customization_handoff(self) -> None:
        if self._customization_handoff_active:
            self.panel_entrance_transition.settle()
        self._customization_handoff_active = False
        self._customization_handoff_deadline = 0.0
        self.backend.ensure_ctx()
        if self._customization_nav_added:
            self.io.config_flags &= ~imgui.ConfigFlags.NAV_ENABLE_KEYBOARD
        self._customization_nav_added = False
        quiet_session(self._customization_quiet_owner, False)
        self.release_keyboard_focus(keep_pinned=False)
        if self._customization_return_settings and not self._customization_shutting_down:
            self.settings_panel.restore_after_customization()
        self._customization_return_settings = False
        self._customization_first_run = False

    def _begin_customization_handoff_input(self) -> None:
        if self._customization_handoff_active and not self._customization_handoff_disabled:
            # Keep surfaces opaque while native controls reject a repeated click.
            imgui.push_style_var(imgui.StyleVar.DISABLED_ALPHA, 1.0)
            imgui.begin_disabled()
            push_pointer_suppression()
            self._customization_handoff_disabled = True

    def _end_customization_handoff_input(self) -> None:
        if self._customization_handoff_disabled:
            self._customization_handoff_disabled = False
            try:
                imgui.end_disabled()
                imgui.pop_style_var()
            finally:
                pop_pointer_suppression()

    def _draw_customization_approval_overlay(self) -> None:
        """Approval controls remain authoritative during the brief reveal."""
        self._end_customization_handoff_input()
        try:
            selector_module = globals().get("reverse_selector")
            if selector_module is not None:
                selector_module.draw(self)
            self.agent_panel.draw_approval_overlay()
        finally:
            self._begin_customization_handoff_input()


    def _invalidate_asset_sources(self, *_args) -> None:
        self.hero_squad_rail.close()
        training = self.__dict__.get("training_center")
        if training is not None:
            training.invalidate_file()
        prompt_reverse.cancel_app(self)
        self.prompt_optimizer_ui.shutdown()
        self.prompt_drag.cancel("File changed")
        self.agent_panel._composer_workflow.before_file_change()
        self.local_references.invalidate_file()
        self.focus_discovery.invalidate()
        self.focus_detail.close()
        self.master_move.invalidate()
        discard_settings()
        cancel_scene_drops()
        self.asset_drag.invalidate_sources()
        self.settings_panel._online_history.invalidate_file()

    def cancel_pending_asset_transfers(self) -> None:
        discard_settings()
        from ...utils.asset_video_preview import cancel_video_previews

        cancel_scene_drops()
        drag = getattr(self, "asset_drag", None)
        try:
            if drag is not None:
                drag.invalidate_sources()
        finally:
            cancel_video_previews(self)

    def _suggestion_message_payload(self, message, session_id=""):
        """Build a safe payload from durable media blocks in an assistant message.

        Suggestions never receive an arbitrary path from the model.  Only paths
        already persisted on ImageBlock/FileBlock records are considered, and
        the normal scene-action service performs the final existence and type
        validation before any transfer.
        """
        if message is None:
            return None
        from ..agent.attachment_inputs import transcript_attachment_payload
        blocks = self.agent_panel._view._message_assets(self, session_id, message)
        values = []
        for block in blocks:
            value = transcript_attachment_payload(block)
            if value is None:
                continue
            if not Path(value.path).is_file():
                raise ValueError("The source asset of this suggestion is unavailable")
            values.append(value)
        return bundle_asset_payloads(values)

    def execute_suggestion(self, action_id, *, message=None, index=None, target="", session_id=""):
        from ..agent.ui.suggestion_execution import execute_message_suggestion
        return execute_message_suggestion(self, action_id, message=message, index=index,
                                          target=target, session_id=session_id)

    def _execute_asset_suggestion(self, action_id, *, message, session_id, on_done):
        """Called only by the deferred click dispatcher with an allowlisted id."""
        actions = getattr(self, "scene_actions", None)
        if actions is None or getattr(actions, "_closed", False):
            self.push_error_message(_T("Master Move is unavailable"))
            return False

        # Suggestions may refer to a result shown in chat.  Reuse that durable
        # media block when present; otherwise freeze the current Blender
        # selection through the same capture path as Master Move.
        payload = self._suggestion_message_payload(message, session_id)
        if payload is None:
            self.push_error_message(_T("The source asset of this suggestion is unavailable"))
            return False
        try:
            snapshot = actions.service.capture(self.context, payload=payload)
        except Exception as exc:
            logger.exception("Cannot capture suggestion input")
            self.push_error_message(_T(str(exc) or "Select an asset before using this suggestion"))
            return False

        # Writing an idea and thinking about it continue in the conversation's composer.
        to_chat = action_id in {"send_genesis", "write_intent", "think"}
        if action_id == "send_reference":
            self.select_active_panel(AIStudioPanelType.IMAGE_GENERATION)
        elif to_chat:
            self.select_active_panel(AIStudioPanelType.AI_AGENT)

        kwargs = {"on_done": on_done}
        if to_chat:
            kwargs["agent_session_id"] = session_id
        try:
            accepted = actions.start_dropped_snapshot(snapshot, action_id, **kwargs)
            if accepted and action_id in {"prepare_model", "prepare_video"}:
                error = self.generation_drafts.service.error or self.generation_drafts._notice
                if error:
                    self.push_error_message(_T(error))
                    return False
        except Exception as exc:
            logger.exception("Suggestion action failed to start")
            self.push_error_message(_T(str(exc) or "Could not start this suggestion"))
            return False
        finally:
            # The target draft/service adopts its own retained snapshot.  The
            # capture made for this click belongs to the dispatcher and must
            # always be released, including a rejected or failed handoff.
            actions._release(snapshot)
        if not accepted:
            self.push_error_message(_T("This suggestion cannot run right now"))
        return bool(accepted)

    def _on_close_requested(self) -> None:
        """Run once when the user asks the Studio to go away."""
        self.window_focus.release_all()
        welcome = self.__dict__.get("welcome_hub")
        if welcome is not None:
            welcome.dismiss()
        squad = self.__dict__.get("hero_squad_rail")
        if squad is not None:
            squad.close()
        handler = getattr(self, "_asset_load_handler", None)
        if handler is not None and handler in bpy.app.handlers.load_pre:
            bpy.app.handlers.load_pre.remove(handler)
        self._asset_load_handler = None
        if self._agent_save_handler in bpy.app.handlers.save_pre:
            bpy.app.handlers.save_pre.remove(self._agent_save_handler)
        cards = getattr(self, "action_cards", None)
        if cards is not None:
            cards.close()
        for component_name in ("card_workspace", "component_center", "inbox_window", "feedback_window", "announcements_window", "update_window", "space_map", "spaces"):
            component = getattr(self, component_name, None)
            if component is not None:
                component.close()
        selection_tools = getattr(self, "selection_tools", None)
        if selection_tools is not None:
            selection_tools.close()
        scene_focus = getattr(self, "scene_focus", None)
        if scene_focus is not None:
            scene_focus.close()
        zones = getattr(self, "asset_drop_zones", None)
        if zones is not None:
            zones.close()
        forge = getattr(self, "forge", None)
        if forge is not None:
            forge.close()
        drafts = getattr(self, "generation_drafts", None)
        if drafts is not None:
            drafts.close()
        refinement = getattr(self, "refinement", None)
        if refinement is not None:
            refinement.close()
        island = getattr(self, "activity_island", None)
        if island is not None:
            island.close()
        scene_actions = getattr(self, "scene_actions", None)
        if scene_actions is not None:
            scene_actions.close()
        image_edit = getattr(self, "image_edit", None)
        if image_edit is not None:
            image_edit.close()
        chroma_key = getattr(self, "chroma_key", None)
        if chroma_key is not None:
            chroma_key.close()
        self.cancel_pending_asset_transfers()
        self.local_references.shutdown()
        self.focus_discovery.shutdown()
        self.focus_detail.shutdown()
        self.master_move.shutdown()
        # Aurora stops speaking and the usage history is written; both are idempotent.
        companion = self.__dict__.get("wallet_companion")
        if companion is not None:
            companion.shutdown()
        wallet = self.__dict__.get("wallet")
        if wallet is not None:
            wallet.shutdown()
        self.asset_focus.shutdown()
        self.asset_focus_overlay.shutdown()
        tool_hud = self.__dict__.get("scene_tool_hud")
        if tool_hud is not None:
            tool_hud.close()
        focus_lifecycle.detach(self.asset_focus)
        self.asset_drag.preparations.close()
        entrance_transition = getattr(self, "panel_entrance_transition", None)
        if entrance_transition is not None:
            entrance_transition.stop()
        self.cancel_board_pan()
        controls = getattr(self, "scene_video_controls", None)
        if controls is not None:
            controls.shutdown()
        sm = SoundManager.get_instance()
        sound_path = sm.resolve_ui_sound("button", "click", "panelclose")
        if sound_path:
            sm.play(sound_path)

    def request_close(self, *, detach_handler: bool = False) -> None:
        if self.is_closed():
            self._remove_app_aliases()
            return
        if not self.should_exit():
            training = self.__dict__.get("training_center")
            if training is not None and training.running:
                self.schedule_action(
                    lambda _context: self._close_studio_with_training(detach_handler)
                )
                return
            if training is not None and not training.shutdown(
                on_ready=lambda: self.request_close(detach_handler=detach_handler)
            ):
                return
            self._on_close_requested()
        super().request_close(detach_handler=detach_handler)

    def _close_studio_with_training(self, detach_handler: bool) -> None:
        """Finish a close request on the modal TIMER, outside any draw callback."""
        if self.is_closed() or self.should_exit():
            return
        training = self.__dict__.get("training_center")
        if training is not None and not training.shutdown(
            on_ready=lambda: self.request_close(detach_handler=detach_handler)
        ):
            return
        self._on_close_requested()
        super().request_close(detach_handler=detach_handler)

    def shutdown(self):
        # 幂等保护: 避免重复调用导致 ScenePlaneVideoPlayer 引用计数多扣
        if self.is_closed():
            self._remove_app_aliases()
            return
        if not self.should_exit():
            training = self.__dict__.get("training_center")
            if training is not None and not training.shutdown(on_ready=self.shutdown):
                return
            self._on_close_requested()
        else:
            self.cancel_pending_asset_transfers()
        self._customization_shutting_down = True
        self._customization_handoff_active = False
        self.customization_wizard.close(defer=True)
        quiet_session(self._customization_quiet_owner, False)
        self.video_preview.shutdown()
        self.scene_focus.close()
        self.master_move.shutdown()
        self.scene_actions.close()
        self.forge.close()
        self.generation_drafts.close()
        self.refinement.close()
        self.image_edit.close(immediate=True)
        self.image_edit.shutdown_local_ai()
        self.chroma_key.close(immediate=True)
        self.action_cards.close()
        self.hero_squad_rail.close()
        self.activity_island.close()
        presence = self.__dict__.get("agent_presence")
        if presence is not None:
            presence.close()
        # Aurora stops speaking and the usage history is written; both are idempotent.
        companion = self.__dict__.get("wallet_companion")
        if companion is not None:
            companion.shutdown()
        wallet = self.__dict__.get("wallet")
        if wallet is not None:
            wallet.shutdown()
        self.bubble_logger.clear()
        prompt_reverse.cancel_app(self)
        self.theme_panel.shutdown()
        self.environment_panel.shutdown()
        self.material_panel.shutdown()
        self.agent_panel.shutdown()
        self.settings_panel.shutdown()
        self.translation_workbench.shutdown()
        self.welcome_media.shutdown()
        self.inbox_window.shutdown()
        self.feedback_window.shutdown()
        self.announcements_window.shutdown()
        self.update_window.shutdown()
        self.asset_library_ui.close_manager()
        self.role_window.close()
        self.prompt_optimizer_ui.shutdown()
        self.prompt_drag.cancel("Studio closed")
        self.generation_state_store.flush(force=True)
        self.overlay_manager.clear()
        self.scene_video_controls.shutdown()
        ScenePlaneVideoPlayer.release()
        res = super().shutdown()
        self._remove_app_aliases()
        # CACHED_CLIENT 特意保留: 同一 area 重新打开面板时恢复用户参数(模型/提示词等)
        return res

    def choose_presence(self, level: str, *, surfaces_only: bool = False) -> None:
        """Apply an explicit companion level on the next TIMER, outside drawing."""
        def apply(_context: bpy.types.Context | None) -> None:
            try:
                if surfaces_only:
                    apply_presence_surfaces(self.agent_panel.service.config, level)
                else:
                    apply_presence(get_pref(), self.agent_panel.service.config, level)
            except (OSError, ValueError) as exc:
                self.push_error_message(str(exc))
                return
            self.action_cards.show_tray_tab(PRESENCE_PRESETS[level].tray_tab)
            self._tag_host_redraw()

        self.schedule_action(apply)

    def _apply_pending_presence_surfaces(self) -> None:
        """A new install, or an upgrade moved to Efficient, hides the hero bar and cards once, before drawing."""
        pref = get_pref()
        if not pref.presence_surfaces_pending:
            return
        config = self.agent_panel.service.config
        try:
            # An upgrade keeps what it showed, to restore on request.
            record_surfaces(pref, hero_bar=bool(config.role_bar_floating()["visible"]),
                            cards=bool(config.action_card_settings()["enabled"]))
            apply_presence_surfaces(config, pref.assistant_presence)
        except (OSError, ValueError):
            logger.exception("Cannot apply the starting companion level")
            return
        pref.presence_surfaces_pending = False

    def set_scene_mode(self, enabled: bool) -> None:
        """Hide business windows without ending the viewport or its tasks."""
        enabled = bool(enabled)
        if enabled == getattr(self, "scene_mode", False):
            return
        if self.should_exit() or self.is_closed():
            return
        self.release_keyboard_focus(keep_pinned=False)
        self._navigation_revision += 1
        self._local_reference_composer_only = False
        self.scene_mode = enabled
        if enabled:
            self.welcome_hub.dismiss()
            self.welcome_hub.set_toggle_button_rect(None)
            self._clear_workbench_geometry()
            self.role_window.focus_requested = False

    def toggle_scene_mode(self) -> None:
        self.set_scene_mode(not self.scene_mode)

    def begin_local_reference_layout(self) -> None:
        """Reveal the original session composer without opening the right dock."""
        if self._local_reference_layout is not None:
            return
        self._local_reference_layout = (self.active_panel, self._navigation_revision,
                                        self._local_reference_composer_only)
        self._local_reference_composer_only = self.scene_mode
        self.release_keyboard_focus(keep_pinned=False)
        self.session.select_panel(AIStudioPanelType.AI_AGENT)
        self._tag_host_redraw()

    def end_local_reference_layout(self) -> None:
        """Restore the panel and composer state from before sampling, unless the user navigated."""
        previous = self._local_reference_layout
        self._local_reference_layout = None
        unchanged = previous is not None and previous[1] == self._navigation_revision
        self._local_reference_composer_only = bool(unchanged and previous[2])
        if unchanged:
            self.session.select_panel(previous[0])
        self._tag_host_redraw()

    def keep_local_reference_layout(self) -> None:
        """Sampling added references: stay on the conversation draft instead of restoring.

        In scene mode the composer stays open; Escape in the viewport, the
        header's layout controls or opening a panel close it.
        """
        self._local_reference_layout = None
        self._tag_host_redraw()

    def toggle_local_recognition(self) -> None:
        """Queue toolbar changes; pointer picks freeze on the main thread."""
        def toggle(_context: bpy.types.Context) -> None:
            if self.local_references.scene_picking:
                self.local_references.finish()
                return
            session = self.agent_panel._current_session()
            self.local_references.open_scene(session.id)
        self.schedule_action(toggle)

    def _clear_workbench_geometry(self) -> None:
        """Withdraw geometry that would otherwise block an invisible window."""
        squad = self.__dict__.get("hero_squad_rail")
        if squad is not None:
            squad.suspend()
        self.studio_shell.win_rect = (0.0, 0.0, 0.0, 0.0)
        self.sidebar_panel.win_rect = (0.0, 0.0, 0.0, 0.0)
        self.history_panel._window_rect = None
        self.history_panel._compact_handle_rect = None
        self.history_panel._compact_hover_started = None
        self.user_status_bar._window_rect = None
        self.user_status_bar.suspend()
        self.inbox_window.suspend()
        self.feedback_window.suspend()
        announcements = self.__dict__.get("announcements_window")
        if announcements is not None:
            announcements.suspend()
        update = self.__dict__.get("update_window")
        if update is not None:
            update.suspend()

    def _update_right_panel_yield(self, area: bpy.types.Area) -> None:
        """Observe the native sidebar on this host without owning its N key."""
        first_hidden = self.right_panel_yield.update(
            host_key=self._area_key(area), sidebar_open=sidebar_is_expanded(area),
            enabled=get_pref().studio_yield_to_sidebar,
            gesture_active=(self.asset_drag.payload is not None
                            or imgui.is_mouse_down(imgui.MouseButton.LEFT)
                            or imgui.is_mouse_down(imgui.MouseButton.RIGHT)),
        )
        if not self.right_panel_yield.hidden:
            return
        if first_hidden:
            self.history_panel.suspend_for_sidebar()
            self.user_status_bar.suspend()
            # Native popups are ID-scoped to the account window. Close that
            # scope once without painting or stealing input from the viewport.
            # Keep BeginPopup executable; zero alpha skips native popup content.
            imgui.push_style_var(imgui.StyleVar.ALPHA, 1e-6)
            try:
                imgui.begin("##UserStatusBar", False,
                            imgui.WindowFlags.NO_DECORATION | imgui.WindowFlags.NO_INPUTS)
                try:
                    self.user_status_bar.menu.draw()
                finally:
                    imgui.end()
            finally:
                imgui.pop_style_var()
            self.viewport_display._request = False
            self.overlay_manager.invalidate_owner("scene:viewport-display")
        self.history_panel._window_rect = None
        self.history_panel.owns_select_all_shortcut = False
        self.sidebar_panel.win_rect = (0.0, 0.0, 0.0, 0.0)
        self.sidebar_panel.display_rect = None
        self.user_status_bar.suspend()

    def draw(self) -> None:
        if self.interface_visible:
            super().draw()

    def tick_hidden_interface(self) -> None:
        """Keep draw-driven task polling alive while no UI is rendered."""
        polls = (
            self.handler_update,
            self.forge.service.poll,
            self.scene_actions.service.tick,
            self.master_move.advisor.poll,
            self.refinement._poll,
            *(service.poll for service in self.generation_drafts.services.values()),
        )
        for poll in polls:
            try:
                poll()
            except Exception:
                logger.exception("Studio background task poll failed")

    def toggle_interface(self) -> None:
        """Toggle the whole interface without changing modes or stopping work."""
        if self.should_exit() or self.is_closed():
            return
        if self.interface_visible and not self.panel_entrance_transition.is_exiting:
            self.close_panel()
        else:
            # Settle a hide whose teardown has not run yet before showing again.
            self.finish_pending_interface_hide()
            self.interface_visible = True
            self.panel_entrance_transition.restart(from_current=True)
            self._tag_host_redraw()

    def close_panel(self) -> None:
        """Withdraw Studio UI; its owning modal and task services stay alive."""
        if not self.interface_visible or self.should_exit() or self.is_closed():
            return
        self.panel_entrance_transition.start_exit(self._mark_interface_hidden)
        self._tag_host_redraw()

    def _mark_interface_hidden(self) -> None:
        """Stop drawing after the final exit frame; defer resource teardown.

        The exit transition completes inside the viewport draw callback, in the
        middle of an ImGui frame. Freeing GPU textures, closing media decoders
        or resetting ImGui IO there can crash Blender natively (notably on
        Vulkan and hybrid-GPU systems), so only flip visibility here and let
        the owning modal run ``finish_pending_interface_hide`` on its next event.
        """
        self.interface_visible = False
        self._interface_hide_pending = True
        self._tag_host_redraw()

    def finish_pending_interface_hide(self) -> None:
        """Run deferred hide teardown outside the draw callback."""
        if not self.__dict__.get("_interface_hide_pending", False):
            return
        self._interface_hide_pending = False
        if self.interface_visible or self.should_exit() or self.is_closed():
            return
        self._finish_interface_hide()

    def _finish_interface_hide(self) -> None:
        """Release UI ownership after the final exit frame without teardown."""
        self.interface_visible = False
        steps = (
            lambda: self.window_focus.release_all(),
            lambda: self.release_keyboard_focus(keep_pinned=False),
            lambda: self.cancel_board_pan(),
            lambda: self._pointer_router.clear(),
            lambda: self.reset_pointer_input(),
            lambda: self.asset_drag.cancel(),
            lambda: self.action_cards.cancel_drag(animate=False),
            lambda: self.prompt_drag.cancel("Studio hidden"),
            lambda: self.local_references.cancel_pointer_gesture(),
            lambda: self.local_references.clear_sampling_cursor(),
            lambda: self.selection_tools.suspend(),
            lambda: self.scene_focus.cancel(),
            lambda: self.agent_panel.pause_media(),
            lambda: self._clear_workbench_geometry(),
            lambda: self._hide_tool_bar(preserve_placement=True),
            lambda: self.role_command_bar.suspend_viewport(),
            lambda: self.generation_state_store.flush_async(),
        )
        # One failing component must not leave the rest of the UI half hidden.
        for step in steps:
            try:
                step()
            except Exception:
                logger.exception("Studio interface hide step failed")
        self._tag_host_redraw()

    def open_component_settings(self, component_id: str, action: str = "configure") -> None:
        """Reuse existing configuration without replacing the current draft."""
        if component_id == "computer":
            self.component_center.open()
            self.component_center.expanded.add("computer")
            return
        self.component_center.close()
        self.set_scene_mode(False)
        if component_id in {"model_service", "history_path"}:
            self.settings_panel.open_unified(
                "media" if component_id == "history_path" else "agent"
            )
        else:
            self.select_active_panel(AIStudioPanelType.AI_AGENT)
            # The Agent popup owns its ImGui ID in its next header draw.
            self.agent_panel._config_tab = "mcp" if component_id != "blender" else "general"
            self.agent_panel.request_configuration_popup()

    def exit_studio(self):
        """Explicit exit retains the existing animation and teardown path."""
        if self.should_exit() or self.is_closed():
            return
        cards = getattr(self, "action_cards", None)
        if cards is not None:
            cards.close()
        for component_name in ("component_center", "space_map", "spaces", "scene_focus"):
            component = getattr(self, component_name, None)
            if component is not None:
                component.close()
        selection_tools = getattr(self, "selection_tools", None)
        if selection_tools is not None:
            selection_tools.close()
        zones = getattr(self, "asset_drop_zones", None)
        if zones is not None:
            zones.close()
        forge = getattr(self, "forge", None)
        if forge is not None:
            forge.close()
        drafts = getattr(self, "generation_drafts", None)
        if drafts is not None:
            drafts.close()
        refinement = getattr(self, "refinement", None)
        if refinement is not None:
            refinement.close()
        master = self.__dict__.get("master_move")
        if master is not None:
            master.shutdown()
        scene_actions = getattr(self, "scene_actions", None)
        if scene_actions is not None:
            scene_actions.close()
        transition = getattr(self, "panel_entrance_transition", None)
        start_exit = getattr(transition, "start_exit", None)
        if callable(start_exit):
            transition.stop()
            start_exit(self._finish_panel_close)
            return
        self._finish_panel_close()

    def _finish_panel_close(self):
        if self.is_closed():
            return
        self.select_active_panel(AIStudioPanelType.NONE)
        self.request_close(detach_handler=False)

    # 移动事件同时更新 ImGui/Blender hover；左键点击由 Studio modal 确认。
    _POINTER_EVENT_TYPES = frozenset(
        {
            "MOUSEMOVE",
            "INBETWEEN_MOUSEMOVE",
            "LEFTMOUSE",
        }
    )

    def native_region_toggle_target(
        self,
        context: bpy.types.Context,
        event: bpy.types.Event,
    ) -> tuple[str, tuple[float, float, float, float]] | None:
        """Return the native collapsed-region tab under this pointer event."""
        if self.asset_library_ui.quick_preview_modal:
            return None
        if event.type not in self._POINTER_EVENT_TYPES:
            return None
        area = getattr(context, "area", None)
        if area is None:
            return None
        return hidden_region_toggle_at(
            float(event.mouse_x),
            float(event.mouse_y),
            area=area,
            preferences=getattr(context, "preferences", None),
            screen=getattr(context, "screen", None),
            user_hidden_only=True,
        )

    def is_native_region_toggle_event(
        self,
        context: bpy.types.Context,
        event: bpy.types.Event,
    ) -> bool:
        """Whether this pointer event is over a native collapsed-region tab."""
        if self.asset_library_ui.quick_preview_modal:
            return False
        if event.type not in self._POINTER_EVENT_TYPES:
            return False
        area = getattr(context, "area", None)
        if area is None:
            return False
        return hidden_region_toggle_at(
            float(event.mouse_x),
            float(event.mouse_y),
            area=area,
            preferences=getattr(context, "preferences", None),
            screen=getattr(context, "screen", None),
        ) is not None

    def native_overlay_at(self, event: bpy.types.Event) -> bool:
        """Whether the pointer is over a native region Blender floats above this canvas, such as the redo panel."""
        resolution = self._host_resolution
        if resolution is None or not self._is_pointer_event(event):
            return False
        return floating_region_at(resolution.area, resolution.region, float(event.mouse_x), float(event.mouse_y))

    def holds_pointer_gesture(self) -> bool:
        """Whether a Studio gesture, including an asset or card drag, still owns the pointer."""
        cards = self.__dict__.get("action_cards")
        return (super().holds_pointer_gesture() or self.asset_drag.payload is not None
                or cards is not None and cards.owns_pointer)

    def poll_event(self, event):
        proofreading = self.__dict__.get("translation_workbench")
        if proofreading is not None and proofreading.handle_event(event):
            return
        self.focus_discovery.observe_event(event)
        cards = getattr(self, "action_cards", None)
        if cards is None or not cards.owns_pointer:
            self.asset_drag.observe_event(event)
        self.scene_video_player.observe_event(event)
        super().poll_event(event)

    def handle_viewport_event(
        self,
        context: bpy.types.Context,
        event: bpy.types.Event,
        *,
        ui_blocked: bool | None = None,
    ) -> bool:
        """modal 转发的视口事件入口: HUD 之外的场景交互 (视频平面 hover 等)"""
        proofreading = self.__dict__.get("translation_workbench")
        if proofreading is not None and proofreading.owns_event(event):
            return True
        if ui_blocked is None:
            ui_blocked = self.event_ui_blocked(event)
        training = self.__dict__.get("training_center")
        if training is not None and training.legacy_running:
            self.scene_focus.observe_event(context, event, ui_blocked=ui_blocked)
            return False
        # Explicit asset placement owns its click even when sampling remains enabled.
        if self.asset_drag.handle_reposition_event(event, ui_blocked=ui_blocked):
            return True
        if self.asset_focus_overlay.handle_delete_event(context, event, ui_blocked=ui_blocked):
            return True
        placeholders = self.__dict__.get("generation_placeholders")
        if placeholders is not None and placeholders.handle_event(event, ui_blocked=ui_blocked):
            return True
        if self.local_references.handle_event(context, event, ui_blocked=ui_blocked):
            return True
        if self.asset_focus_overlay.handle_event(context, event, ui_blocked=ui_blocked):
            return True
        scene_focus = getattr(self, "scene_focus", None)
        if scene_focus is not None:
            scene_focus.observe_event(context, event, ui_blocked=ui_blocked)
        if self.handle_board_pan_event(context, event, ui_blocked=ui_blocked):
            return True
        tool_hud = self.__dict__.get("scene_tool_hud")
        if tool_hud is not None:
            # Names the locked object under the pointer, which clicks pass through.
            tool_hud.lock_hover.observe(context, event, ui_blocked)
        self.scene_video_controls.update_event(context, event)
        self.scene_video_player.update_hover(context, event, ui_blocked)
        return False

    def create_client_with_cache(self) -> "UniversalClient":
        client = self.CACHED_CLIENT.get(self._cache_key)
        if client is None:
            client = UniversalClient()
            self.CACHED_CLIENT[self._cache_key] = client
        return client

    def cache_app_instance(self) -> None:
        self._bind_area_alias(self._cache_key)

    def _bind_area_alias(self, area_key: int) -> None:
        if not area_key:
            return
        existing = self.CACHED_APP.get(area_key)
        if existing is not None and existing is not self:
            # A live Area can only belong to one Studio.  Preserve the existing
            # owner rather than silently stealing events from another viewport.
            if not existing.is_closed():
                return
            self.CACHED_APP.pop(area_key, None)
            existing._current_area_keys.discard(area_key)
        self.CACHED_APP[area_key] = self
        self._current_area_keys.add(area_key)

    def _remove_app_aliases(self) -> None:
        for area_key in tuple(getattr(self, "_current_area_keys", ())):
            if self.CACHED_APP.get(area_key) is self:
                self.CACHED_APP.pop(area_key, None)
        self._current_area_keys.clear()

    def _prune_app_aliases(self, current_area_key: int) -> None:
        """Keep only the stable origin and the Area currently hosting ImGui."""
        keep = {self._origin_area_key, current_area_key}
        for area_key in tuple(self._current_area_keys):
            if area_key not in keep and self.CACHED_APP.get(area_key) is self:
                self.CACHED_APP.pop(area_key, None)
                self._current_area_keys.discard(area_key)

    def is_owned_context(self, context: bpy.types.Context | None) -> bool:
        """Non-mutating ownership check shared by draw and modal routing."""
        host = getattr(self, "_host", None)
        if context is None or host is None:
            return False
        # A regionless modal context needs event-position arbitration in
        # AIStudioEntry.  Treating it as ordinary ownership here would make
        # resolve_for_context() pick the first app on a multi-View3D Screen.
        if getattr(context, "area", None) is None:
            return False
        return resolve_studio_host(host, context) is not None

    def host_area(self, window: bpy.types.Window) -> bpy.types.Area | None:
        """Resolve this Studio's live View3D Area in ``window`` from a timer.

        The first View3D of a shared layout is not necessarily this Studio;
        fullscreen transitions must target the host Area itself.
        """
        host = self._host
        if host is None:
            return None
        try:
            with bpy.context.temp_override(window=window):
                resolution = resolve_studio_host(host, bpy.context, match_event_area=False)
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            return None
        return resolution.area if resolution is not None else None

    def refresh_host_context(self, context: bpy.types.Context | None) -> bool:
        """Resolve and bind the current normal or fullscreen View3D host."""
        host = getattr(self, "_host", None)
        if context is None or host is None:
            return False

        cached = self._host_resolution
        if resolution_matches_context(cached, context):
            # Keep delegated Context lookups current for modal operators
            # without repeating global Screen discovery or
            # rebinding the stable Area/Region aliases.
            self._set_fake_context_source(context)
            return True

        try:
            window_pointer = context.window.as_pointer()
        except (AttributeError, ReferenceError, RuntimeError):
            window_pointer = None
        if window_pointer != host.window_pointer:
            # The global View3D draw handler also fires for every viewport of
            # other Blender windows. Those draws are not ours; dropping the
            # cached host here would force a full re-resolve (and redraw) on
            # every frame of both windows.
            return False

        # Event ownership and host lifetime are separate: TIMER events may
        # arrive from another editor while this View3D is still alive.
        resolution = resolve_studio_host(host, context, match_event_area=False)
        if resolution is None:
            self._host_resolution = None
            fake = self.context
            if fake is not None:
                fake.area = None
                fake.region = None
                fake.space_data = None
                fake.region_data = None
            return False
        self._host_resolution = resolution
        self._bind_area_alias(resolution.area_pointer)
        self._prune_app_aliases(resolution.area_pointer)
        self._rebind_fake_context(context, resolution)
        return resolution_matches_context(resolution, context)

    def _tag_host_redraw(self) -> None:
        """Redraw only a region still owned by a live Blender window."""
        resolution = self._host_resolution
        if resolution is None:
            return
        for window in bpy.context.window_manager.windows:
            region = live_host_region(resolution, window)
            if region is not None:
                region.tag_redraw()
                return

    def _refresh_fake_context_rna(self, context: bpy.types.Context) -> None:
        """Refresh scene/view-layer pointers without rebinding the host."""
        fake = self.context
        if fake is None:
            return
        try:
            fake.refresh_rna_pointers(context)
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            return

    def _set_fake_context_source(self, context: bpy.types.Context) -> None:
        """Point delegated attribute lookups at the current Blender Context."""
        fake = self.context
        if fake is None:
            return
        try:
            fake._context = context
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            return

    def _rebind_fake_context(
        self,
        context: bpy.types.Context,
        resolution: HostResolution,
    ) -> None:
        """Refresh UI RNA proxies after Blender replaces the owning Area."""
        fake = self.context
        if fake is None:
            return
        try:
            space = resolution.area.spaces.active
            fake._context = context
            fake.window = resolution.window
            fake.window_manager = context.window_manager
            fake.screen = resolution.screen
            fake.area = resolution.area
            fake.region = resolution.region
            fake.space_data = space
            fake.region_data = getattr(space, "region_3d", None)
            fake.refresh_rna_pointers(context)
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            return

    def resolve_draw_area(self, context: bpy.types.Context) -> bpy.types.Area | None:
        if not self.refresh_host_context(context):
            return None
        resolution = self._host_resolution
        return resolution.area if resolution is not None else None

    def _refresh_context_before_draw(self, context: bpy.types.Context) -> None:
        """Refresh RNA data once per owned draw, after host resolution."""
        self._refresh_fake_context_rna(context)

    def _space_switch_busy(self) -> str:
        """Keep in-flight local sampling bound to its original Scene."""
        host = getattr(self, "_host_resolution", None)
        for app in self.list_apps():
            other_host = getattr(app, "_host_resolution", None)
            if host is None or other_host is None or other_host.window != host.window:
                continue
            if getattr(getattr(app, "asset_drag", None), "payload", None) is not None:
                return "Finish dragging before switching spaces"
            cards = getattr(app, "action_cards", None)
            if cards is not None and cards.owns_pointer:
                return "Finish dragging before switching spaces"
            card_refinement = getattr(getattr(cards, "service", None), "refinement", None)
            if any(getattr(getattr(card_refinement, name, None), "phase", "") == "materializing" for name in ("image", "model", "video")):
                return "Preparing scene references; space switch is waiting"
            actions = getattr(app, "scene_actions", None)
            master = app.__dict__.get("master_move")
            if (getattr(getattr(actions, "service", None), "busy", False)
                    or (master is not None and master.advisor.preparing)):
                return "Preparing scene references; space switch is waiting"
            forge = getattr(getattr(app, "forge", None), "service", None)
            drafts = getattr(getattr(app, "generation_drafts", None), "services", {})
            if (getattr(forge, "phase", "") == "materializing"
                    or any(getattr(value, "phase", "") == "materializing" for value in drafts.values())):
                return "Preparing scene references; space switch is waiting"
            refinement = getattr(getattr(app, "refinement", None), "service", None)
            if any(getattr(getattr(refinement, name, None), "phase", "") == "materializing" for name in ("image", "model")):
                return "Preparing scene references; space switch is waiting"
        return ""

    def _on_space_switched(self, _previous_id: str, _current_id: str) -> None:
        """A Scene belongs to the window; refresh every Studio in that window."""
        host = getattr(self, "_host_resolution", None)
        if host is None:
            return
        for app in self.list_apps():
            other_host = getattr(app, "_host_resolution", None)
            if other_host is None or other_host.window != host.window:
                continue
            with bpy.context.temp_override(
                window=other_host.window, area=other_host.area, region=other_host.region,
            ):
                app._refresh_fake_context_rna(bpy.context)
            app._board_nav_canvas_key = None
            app._board_nav_mode_ptr = 0
            squad = app.__dict__.get("hero_squad_rail")
            if squad is not None:
                squad.close()
            scene_focus = getattr(app, "scene_focus", None)
            if scene_focus is not None:
                scene_focus.cancel()
            app.cancel_board_pan()
            app._tag_host_redraw()

    @property
    def active_panel(self) -> AIStudioPanelType:
        return self.session.active_panel

    @active_panel.setter
    def active_panel(self, panel: AIStudioPanelType) -> None:
        self.select_active_panel(panel)

    @property
    def active_client(self) -> str:
        return self.session.active_client

    @active_client.setter
    def active_client(self, model_name: str) -> None:
        self.select_active_client(model_name)

    @property
    def active_category(self) -> str:
        return self.session.active_category

    @active_category.setter
    def active_category(self, category: str) -> None:
        self.session.select_category(category)

    @property
    def client_wrapper(self):
        return self.session.client_wrapper

    def select_active_panel(self, panel: AIStudioPanelType) -> None:
        self._navigation_revision += 1
        squad = self.__dict__.get("hero_squad_rail")
        if panel != AIStudioPanelType.AI_AGENT and squad is not None:
            squad.suspend()
        self._local_reference_composer_only = False
        if panel is not AIStudioPanelType.NONE and getattr(self, "scene_mode", False):
            self.set_scene_mode(False)
        if panel != self.session.active_panel:
            self.release_keyboard_focus(keep_pinned=False)
        self.session.select_panel(panel)
        if panel is not AIStudioPanelType.NONE:
            history = getattr(self, "history_panel", None)
            if history is not None:
                # Explicit navigation must reveal its destination on narrow
                # hosts, even when the asset drawer is currently open.
                history._compact_open = False
                history._compact_hover_started = None
            self.generation_state_store.save_navigation(panel=panel.value)
            self.generation_state_store.flush()

    def preview_drag_panel(self, panel: AIStudioPanelType) -> None:
        # Switching references must not send a focus-loss event to the active drag.
        self.session.select_panel(panel)

    def commit_drag_panel(self) -> None:
        self.generation_state_store.save_navigation(panel=self.active_panel.value)
        self.generation_state_store.flush()

    def cancel_text_input_session(self, *, keep_pinned: bool = True) -> None:
        self.client_wrapper.cancel_prompt_input_session(keep_pinned=keep_pinned)

    def text_input_session_hit_test(self, event: bpy.types.Event) -> bool:
        if getattr(self, "scene_mode", False):
            return False
        position = self.event_imgui_mouse_position(event)
        if position is None:
            return False
        generation_panel = getattr(self, "generation_panel", None)
        model_popup_hit_test = getattr(generation_panel, "model_popup_hit_test", None)
        if callable(model_popup_hit_test) and model_popup_hit_test(position):
            return False
        return self.client_wrapper.prompt_input_session_hit_test(position)

    def event_ui_blocked(self, event: bpy.types.Event, *, text_session_hit=None) -> bool:
        proofreading = self.__dict__.get("translation_workbench")
        if proofreading is not None and proofreading.owns_event(event):
            return True
        if (self._is_pointer_event(event) and self.settings_panel._history_window.visible
                and self.settings_panel._online_history.pointer_owned):
            # A marquee may leave the list while scrolling its edge. It still
            # owns the pointer until release, including viewport hover tools.
            return True
        blocked = super().event_ui_blocked(event, text_session_hit=text_session_hit)
        if not blocked:
            return False
        controls = getattr(self, "scene_video_controls", None)
        position = self.event_imgui_mouse_position(event)
        library = self.settings_panel._history_window
        reference = self.__dict__.get("_reference_library_window")
        stale_library = (library.stale_hover_at(position)
                         or reference is not None and reference.stale_hover_at(position))
        if stale_library or controls is not None and controls.stale_hover_at(position):
            # Do not swallow the first native hover after leaving a library
            # or transport. Blender buttons need that motion before the click.
            if text_session_hit is None:
                text_session_hit = self.text_input_session_hit_test(event)
            if (not text_session_hit and not self.overlay_manager.native_popup_open
                    and not self.ui_surface_hit_test(event)):
                return False
        return blocked

    def scene_handle_surface_hit_test(self, event: bpy.types.Event) -> bool:
        # The portal, top space entry, activity island and video transport yield
        # to this toolbar. Their old locations must not repel its next placement.
        return self.ui_surface_hit_test(event, for_scene_handle_layout=True)

    def ui_surface_hit_test(
        self, event: bpy.types.Event, *, for_scene_handle_layout: bool = False,
        ignore_welcome: bool = False,
    ) -> bool:
        position = self.event_imgui_mouse_position(event)
        if position is None:
            return False
        proofreading = self.__dict__.get("translation_workbench")
        if proofreading is not None and proofreading.hit_test(position):
            return True
        wizard = self.__dict__.get("customization_wizard")
        if self._customization_handoff_active or wizard is not None and wizard.visible:
            return True
        training = self.__dict__.get("training_center")
        if training is not None and training.hit_test(position):
            return True
        chroma_key = getattr(self, "chroma_key", None)
        if (
            self.image_edit.visible and not self.image_edit.drag_hidden
            or (chroma_key is not None and chroma_key.visible)
        ):
            return True
        if self.local_references.visible and self.local_references.hit_test(position):
            return True
        if self.focus_discovery.hit_test(position, include_panel=not for_scene_handle_layout):
            return True
        if self.focus_detail.hit_test(position):
            return True
        # Master Move opens beside the rail, so like discovery it never repels the rail.
        master = self.__dict__.get("master_move")
        if not for_scene_handle_layout and master is not None and master.hit_test(position):
            return True
        companion = self.__dict__.get("wallet_companion")
        if companion is not None and companion.hit_test(position):
            return True
        squad = self.__dict__.get("hero_squad_rail")
        if squad is not None and squad.hit_test(position):
            return True
        component_center = getattr(self, "component_center", None)
        if component_center is not None and component_center.hit_test(position):
            return True
        workspace = getattr(self, "card_workspace", None)
        if workspace is not None and workspace.hit_test(position):
            return True
        cards = getattr(self, "action_cards", None)
        if cards is not None and cards.hit_test(position):
            return True
        space_map = getattr(self, "space_map", None)
        if space_map is not None:
            map_hit = (space_map.hit_test(position, include_portal=False, include_entry=False) if for_scene_handle_layout
                       else space_map.hit_test(position))
            if map_hit:
                return True
        controls = getattr(self, "scene_video_controls", None)
        if not for_scene_handle_layout and controls is not None and controls.hit_test(position):
            return True
        tool_hud = self.__dict__.get("scene_tool_hud")
        if tool_hud is not None and tool_hud.hit_test(position):
            return True
        overlay_manager = getattr(self, "overlay_manager", None)
        overlay_hit_test = getattr(overlay_manager, "hit_test", None)
        if callable(overlay_hit_test):
            # The discovery and Master Move panels are placed beside the toolbar after it, so they never repel it.
            excluded = (("scene:spaces:portal", "scene:spaces:entry", "scene:activity", "local:discovery",
                         "scene:master-move") if for_scene_handle_layout else ())
            drag = getattr(self, "asset_drag", None)
            if drag is not None and drag.history_source_hidden("history:online"):
                excluded += ("history:online",)
            if drag is not None and drag.history_source_hidden("assets:quick-look"):
                excluded += ("assets:quick-look",)
            overlay_hit = overlay_hit_test(position, exclude_owners=excluded) if excluded else overlay_hit_test(position)
            if overlay_hit:
                return True
        island = getattr(self, "activity_island", None)
        if not for_scene_handle_layout and island is not None and island.hit_test(position):
            return True
        forge = getattr(self, "forge", None)
        if forge is not None and forge.hit_test(position):
            return True
        drafts = getattr(self, "generation_drafts", None)
        if drafts is not None and drafts.hit_test(position):
            return True
        refinement = getattr(self, "refinement", None)
        if refinement is not None and refinement.hit_test(position):
            return True
        zones = getattr(self, "asset_drop_zones", None)
        if zones is not None and zones.hit_test(position):
            return True
        for rect in (
            getattr(self, "_studio_mode_bar_rect", None),
            getattr(self, "_tool_bar_window_rect", None),
            getattr(getattr(self, "role_command_bar", None), "window_rect", None),
        ):
            if rect is not None:
                x, y, width, height = rect
                if width > 0.0 and height > 0.0 and x <= position[0] <= x + width and y <= position[1] <= y + height:
                    return True
        if getattr(self, "scene_mode", False):
            if self._local_reference_composer_only:
                x, y, width, height = self.studio_shell.win_rect
                return bool(width > 0 and height > 0 and x <= position[0] < x + width
                            and y <= position[1] < y + height)
            return False
        welcome_hub = getattr(self, "welcome_hub", None)
        welcome_hit_test = getattr(welcome_hub, "hit_test", None)
        if not ignore_welcome and callable(welcome_hit_test) and welcome_hit_test(position):
            return True
        if (
            not ignore_welcome and bool(getattr(welcome_hub, "visible", False))
            and getattr(event, "type", None) == "LEFTMOUSE"
        ):
            # Capture one complete left-button gesture across the viewport so
            # the welcome hub can dismiss without also selecting scene data.
            return True
        generation_panel = getattr(self, "generation_panel", None)
        model_popup_hit_test = getattr(generation_panel, "model_popup_hit_test", None)
        if callable(model_popup_hit_test) and model_popup_hit_test(position):
            return True
        status_bar = getattr(self, "user_status_bar", None)
        status_hit_test = getattr(status_bar, "hit_test", None)
        if callable(status_hit_test) and status_hit_test(position):
            return True
        history_panel = getattr(self, "history_panel", None)
        history_hit_test = getattr(history_panel, "hit_test", None)
        if callable(history_hit_test) and history_hit_test(position):
            return True
        try:
            x, y, width, height = self.sidebar_panel.win_rect
            if (
                width > 0.0
                and height > 0.0
                and x <= position[0] <= x + width
                and y <= position[1] <= y + height
            ):
                return True
        except (AttributeError, TypeError, ValueError):
            pass
        try:
            x, y, width, height = self.studio_shell.win_rect
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            width > 0.0
            and height > 0.0
            and x <= position[0] <= x + width
            and y <= position[1] <= y + height
        )

    def select_video_panel(self) -> None:
        self.select_active_panel(AIStudioPanelType.VIDEO_GENERATION)

    def select_active_client(self, model_name: str, *, inherit: bool | None = None) -> None:
        if model_name != self.session.active_client:
            self.release_keyboard_focus(keep_pinned=False)
        self.session.select_model(model_name)
        if inherit is None:
            self.client.switch_model_state(model_name)
        else:
            self.client.switch_model_state(model_name, inherit=inherit)
        self.ensure_client_descriptors()

    def clear_active_category(self) -> None:
        self.session.clear_active_category()

    def ensure_client_descriptors(self):
        return self.session.ensure_descriptors_loaded(self.client)

    def get_widgets_by_category(self, category: str):
        return self.session.get_widgets_by_category(category)

    def get_resolution(self) -> str:
        return self.client_wrapper.get_resolution()

    def get_image_list(self):
        return self.client_wrapper.get_image_list()

    def get_tool_state(self, tool):
        return tool.get_state(self.client_wrapper)

    @contextmanager
    def temporary_client_model(self, model_name: str):
        with self.client._temporary_current_model(model_name):
            yield

    def refresh_client(self):
        category = self.active_panel.value
        available_models = self.get_available_models(category)
        stored_model = self.generation_state_store.last_model(category).get("model_name", "")
        if stored_model in available_models and stored_model != self.session.active_client:
            self.session.select_model(stored_model)
        previous_model = self.session.active_client
        model_will_change = bool(
            previous_model
            and (
                not available_models
                or previous_model not in available_models
            )
        )
        if model_will_change and self.asset_drag.payload is None:
            self.release_keyboard_focus(keep_pinned=False)
        selected_model = self.session.refresh_active_model(
            category,
            available_models,
            self.generation_interface_ready,
        )
        target_model = selected_model or self.session.active_client
        if target_model:
            # The bootstrap client may already point at the same default model
            # as the stored selection.  Restore explicitly in that case;
            # comparing names alone would skip Prompt/provider restoration.
            self.client.restore_model_state(target_model)

    def get_available_models(self, category: str = GenerationType.IMAGE) -> list[str]:
        """获取当前认证模式下可用的模型列表"""
        category_value = getattr(category, "value", category)
        if category_value == _IMAGE_CATEGORY_VALUE:
            self._sync_debug_image_model()
        models = self.model_registry.list_models(category=category_value)
        return [model.model_name for model in models]

    @property
    def generation_interface_ready(self) -> bool:
        return bool(
            self.state.is_model_list_ready
            or get_pref().force_show_generation_interface
        )

    def _sync_debug_image_model(self) -> None:
        debug_model = None
        if self.model_registry.has_model(_DEBUG_IMAGE_MODEL_NAME):
            debug_model = self.model_registry.get_model(_DEBUG_IMAGE_MODEL_NAME)
        owns_debug_model = bool(
            debug_model is not None
            and debug_model.model_id == _DEBUG_IMAGE_MODEL_ID
        )
        force_interface = get_pref().force_show_generation_interface
        if not force_interface:
            if owns_debug_model:
                self.model_registry.remove_model(_DEBUG_IMAGE_MODEL_NAME)
            return
        real_image_models = [
            model
            for model in self.model_registry.list_models(
                category=_IMAGE_CATEGORY_VALUE,
            )
            if not (
                model.model_name == _DEBUG_IMAGE_MODEL_NAME
                and model.model_id == _DEBUG_IMAGE_MODEL_ID
            )
        ]

        if real_image_models:
            if owns_debug_model:
                self.model_registry.remove_model(_DEBUG_IMAGE_MODEL_NAME)
            return
        if debug_model is None:
            model_data = ImageV2Template.to_model_data()
            model_data.update(
                modelId=_DEBUG_IMAGE_MODEL_ID,
                modelName=_DEBUG_IMAGE_MODEL_NAME,
                provider="debug",
            )
            self.model_registry.add_model(ModelConfig(model_data))

    def get_video_available_models(self):
        return self.get_available_models(GenerationType.VIDEO)

    def calc_model_price(self, model_name: str, resolution: str) -> int | None:
        return self._pricing_service.resolve_model_price(
            model_name,
            {
                "resolution": resolution,
                "batch_count": 1,
            },
        )

    def push_error_message(self, message):
        if isinstance(message, TranslatableExceptionMixin):
            self.bubble_logger.push_error_message(message.format_message(_T))
            return
        self.bubble_logger.push_error_message(_T(str(message)))

    def report_draw_error(self, message: str) -> None:
        self.push_error_message(f"Draw error: {message}")

    def push_info_message(self, message: str):
        self.bubble_logger.push_info_message(
            message.format_message(_T) if isinstance(message, TranslatableExceptionMixin)
            else _T(str(message)))

    def push_success_message(self, message: str):
        self.bubble_logger.push_success_message(
            message.format_message(_T) if isinstance(message, TranslatableExceptionMixin)
            else _T(str(message)))

    def _on_welcome_media_result(self, result: WelcomeMediaResult) -> None:
        """Apply an asynchronous welcome-media result on Blender's main thread."""

        def apply(_context) -> None:
            if self.is_closed() or self.should_exit():
                return
            pref = get_pref()
            if result.media_kind == "image" and result.media_path is not None:
                pref.welcome_page_media_source = "IMAGE"
                pref.welcome_page_image_path = str(result.media_path)
            elif result.media_kind == "video":
                if result.media_path is not None:
                    pref.welcome_page_video_path = str(result.media_path)
                if result.thumbnail_path is not None:
                    pref.welcome_page_thumbnail_path = str(result.thumbnail_path)
                pref.welcome_page_media_source = "VIDEO"
            if not result.success:
                self.push_error_message(result.error or "Could not prepare the welcome page media")
            elif result.media_kind == "video" and result.thumbnail_path is not None:
                self.push_info_message("Welcome page thumbnail updated")

        self.schedule_action(apply)

    @staticmethod
    def _remember_skipped_clear_confirmation(key: str) -> None:
        pref = get_pref()
        pref.skipped_clear_confirmations = add_skip_key(pref.skipped_clear_confirmations, key)

    def push_warning_message(self, message: str):
        self.bubble_logger.push_warning_message(
            message.format_message(_T) if isinstance(message, TranslatableExceptionMixin)
            else _T(str(message)))

    def _push_notification(self, status: str, message) -> None:
        if isinstance(message, TranslatableExceptionMixin):
            message = message.format_message(_T)
        push = getattr(self, f"push_{status}_message", self.push_info_message)
        push(message)

    def refresh_task_all(self):
        self.state.refresh_pending_task_status_now()

    def refresh_task(self, task_id: str):
        self.state.add_task_ids_to_fetch_status_now([task_id])

    def refresh_generation_button_label(self) -> None:
        display_price = self.client.calc_display_price()
        config = self.client.model_config
        campaign_price = None
        if config is not None and config.category in (GenerationType.MODEL, GenerationType.SPLAT):
            campaign_price = self.state.estimate_tripo_campaign(config, display_price, batch_count=self.client.batch_count)
        self.generation_button_campaign = (GenerationCampaignPrice(campaign_price, display_price)
                                           if campaign_price is not None and display_price is not None else None)
        self.generation_button_price = campaign_price if campaign_price is not None else display_price
        self.generation_button_label = generation_submit_label(
            self.generation_button_price,
            estimated=campaign_price is not None or (config is not None and config.category == GenerationType.VIDEO),
        )

    def _register_prompt_drag_targets(self) -> None:
        """Expose this frame's editable prompt fields to prompt drags."""
        controller = self.prompt_drag
        workspace = self.card_workspace
        # ``CardWorkspace`` keeps targets briefly so keyboard focus can move
        # between cards. Only geometry seen in the current draw window is a
        # valid native drop target; otherwise a drag over a hidden panel could
        # mutate an old prompt that happens to share the same app state.
        now = workspace._clock()
        targets = tuple(
            target for target in workspace._prompt_targets.values()
            if now - target.seen_at < 0.6
        )
        for target in targets:
            try:
                live = bool(target.valid())
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                live = False
            if target.read_only or not live:
                continue

            def accepts(payload, bound_target=target):
                if not bound_target.valid():
                    return _T("The prompt target changed; drag again")
                if not str(getattr(payload, "prompt_fragment", "") or "").strip():
                    return _T("This prompt bundle is empty")
                return True

            def on_drop(payload, bound_target=target):
                return self._insert_prompt_drag_payload(payload, bound_target)

            label = target.label or _T("Prompt input")
            controller.register_target(
                "prompt:" + str(target.key),
                target.rect,
                accepts,
                on_drop,
                label,
                priority=30,
                revision=str(target.key),
            )

    def _finish_prompt_drag_frame(self) -> None:
        """Close a drag frame on draw paths that intentionally return early."""
        controller = self.prompt_drag
        controller.end_target_frame()
        controller.end_source_frame()
        controller.tick()
        theme = get_theme()
        controller.draw_feedback(_T, accepted_color=theme.palette.accent if theme.name == "neon" else None)

    def _insert_prompt_drag_payload(self, payload, target) -> bool:
        """Insert one frozen prompt bundle and retain one undo boundary."""
        if not target.valid():
            self.push_error_message(_T("The prompt target changed; drag again"))
            return False
        fragment = str(getattr(payload, "prompt_fragment", "") or "").strip()
        if not fragment:
            return False
        insertion = insert_fragment(
            target.read(),
            fragment,
            target.cursor(),
            token_spans=target.token_spans(),
        )
        target.write(insertion.after, insertion.cursor)
        self.card_workspace._last_insertion = (target, insertion)
        count = len(tuple(getattr(payload, "items", ()) or ())) or 1
        self.push_success_message(_T("Added {count} prompt cards").format(count=count))
        return True

    def set_generation_placeholder(self, enabled: bool) -> None:
        """The "Generation placeholder" switch, from a generate button: the preference (kept across sessions),
        the generate buttons and the current Agent chat all follow it. RNA writes wait for the TIMER."""
        SWITCH.enabled = bool(enabled)
        panel = self.__dict__.get("agent_panel")

        def apply(_context) -> None:
            get_pref().generation_placeholder = bool(enabled)
            if panel is not None:
                panel.follow_generation_placeholder(bool(enabled))

        self.schedule_action(apply)

    def submit_prompt_drag_generation(self, payload, mode: str) -> bool:
        """Insert a prompt bundle, then queue the existing generation submit."""
        expected_category = "IMAGE_GENERATION" if mode == "image" else "VIDEO_GENERATION"
        if str(self.active_panel.value) != expected_category:
            self.push_warning_message(_T("Switch to the matching generation panel first"))
            return False
        target = next((item for item in self.card_workspace._prompt_targets.values()
                       if not item.read_only and item.valid()
                       and str(item.key[0]) == "generation"), None)
        if target is None:
            self.push_warning_message(_T("Open the generation prompt before dropping"))
            return False
        if not self._insert_prompt_drag_payload(payload, target):
            return False
        client = self.client
        state = self.state
        panel = self.active_panel

        def submit(_context) -> None:
            if self.is_closed() or self.should_exit() or self.client is not client:
                return
            if self.active_panel != panel or not target.valid():
                self.push_warning_message(_T("The generation target changed; review the prompt again"))
                return
            if client.add_task(state):
                self.push_success_message(_T("Task submitted. Please wait for the result."))

        self.schedule_action(submit)
        return True

    def should_refresh_client(self) -> bool:
        return self.session.should_refresh_client(self.generation_interface_ready)

    def _asset_preview_keyboard_owned(self) -> bool:
        assets = self.__dict__.get("asset_library_ui")
        if assets is not None and assets.quick_preview_active:
            return True
        settings = self.__dict__.get("settings_panel")
        return bool(settings is not None and settings._history_window.visible
                    and settings._history_window.browser.state.preview)

    def owns_keyboard_event(self, event: bpy.types.Event) -> bool:
        """Keep drag cancellation reachable from Blender's regionless modal."""
        presence = self.__dict__.get("agent_presence")
        if event.type == "ESC" and presence is not None and presence.controlling():
            # Esc always stops the Agent's computer control first.
            return True
        if (event.type in {"RET", "NUMPAD_ENTER"} and presence is not None and presence.awaiting_go()
                and not imgui.get_io().want_text_input):
            # Step by step: Enter lets the waiting demo step go, unless the user is typing.
            return True
        if event.type == "Z" and (event.ctrl or event.oskey) and presence is not None and presence.replay.active:
            # Undo during a replay would take back the user's own last change: it only closes the replay.
            return True
        if event.type == "ESC" and self._asset_preview_keyboard_owned():
            return True
        reference_window = self.__dict__.get("_reference_library_window")
        if reference_window is not None and reference_window.visible and is_keyboard_event(event):
            return True
        wizard = self.__dict__.get("customization_wizard")
        if (self._customization_handoff_active or wizard is not None and wizard.visible) and is_keyboard_event(event):
            return True
        drag = self.__dict__.get("asset_drag")
        if event.type == "ESC" and drag is not None and drag.payload is not None:
            return True
        prompt_drag = self.__dict__.get("prompt_drag")
        if event.type == "ESC" and prompt_drag is not None and prompt_drag.dragging:
            return True
        welcome = self.__dict__.get("welcome_hub")
        if event.type == "ESC" and welcome is not None and welcome.keyboard_owned:
            return True
        squad = self.__dict__.get("hero_squad_rail")
        if event.type == "ESC" and squad is not None and squad.keyboard_owned:
            return True
        detail = self.__dict__.get("focus_detail")
        if event.type == "ESC" and detail is not None and detail.keyboard_owned:
            return True
        return super().owns_keyboard_event(event)

    def _conversation_copy_owned(self, event: bpy.types.Event) -> bool:
        """Ctrl/Cmd+C over the Studio panel while conversation text is selected copies that text.

        Without this the key went to Blender (no text field owns it), so the
        selection could only be copied from its right-click menu.
        """
        if event.type != "C" or not (event.ctrl or event.oskey) or self.io.want_text_input:
            return False
        panel = self.__dict__.get("agent_panel")
        view = getattr(panel, "_view", None)
        selection = getattr(view, "_text_selection", None)
        if selection is None or not selection.state.selected_text:
            return False
        point = self.event_imgui_mouse_position(event)
        x, y, width, height = self.studio_shell.win_rect
        return point is not None and width > 0 and x <= point[0] <= x + width and y <= point[1] <= y + height

    def route_text_keyboard_event(self, event: bpy.types.Event) -> bool:
        """Route owned gestures and editor shortcuts without text-field focus."""
        if self._keyboard_router.owns(event.type):
            return self._keyboard_router.route(event.type, event.value, capture=True)
        if event.type == "C" and event.value == "PRESS" and self._conversation_copy_owned(event):
            # Copy here: after a click outside a text field keyboard capture is
            # suspended and the key never reaches ImGui. Keep key-up with this owner.
            self.agent_panel._view._text_selection.copy_from_host()
            return self._keyboard_router.route(event.type, event.value, capture=True)
        presence = self.__dict__.get("agent_presence")
        if event.type == "ESC" and event.value == "PRESS" and presence is not None and presence.stop_control():
            # Retain key-up after control stops, like other owned Escape gestures.
            return self._keyboard_router.route(event.type, event.value, capture=True)
        if (event.type in {"RET", "NUMPAD_ENTER"} and event.value == "PRESS" and presence is not None
                and not imgui.get_io().want_text_input and presence.approve_waiting()):
            return self._keyboard_router.route(event.type, event.value, capture=True)
        if event.type == "Z" and (event.ctrl or event.oskey) and presence is not None and presence.replay.active:
            if event.value == "PRESS":
                presence.replay.close()
            return self._keyboard_router.route(event.type, event.value, capture=True)
        if event.type == "ESC" and self._asset_preview_keyboard_owned():
            if event.value == "PRESS":
                self.restore_keyboard_focus()
            return self._keyboard_router.route(event.type, event.value, capture=True)
        reference_window = self.__dict__.get("_reference_library_window")
        if reference_window is not None and reference_window.visible and is_keyboard_event(event):
            # Reference selection is one owned keyboard interaction, including
            # preview navigation. Retain key-up after its window closes.
            if event.value == "PRESS":
                self.restore_keyboard_focus()
            return self._keyboard_router.route(event.type, event.value, capture=True)
        welcome = self.__dict__.get("welcome_hub")
        if event.type == "ESC" and welcome is not None and welcome.keyboard_owned:
            # Retain both key edges even after the page closes on key-down.
            return self._keyboard_router.route(event.type, event.value, capture=True)
        if self._customization_handoff_active and is_keyboard_event(event):
            return self._keyboard_router.route(event.type, event.value, capture=True)
        wizard = self.__dict__.get("customization_wizard")
        if wizard is not None and wizard.visible and is_keyboard_event(event):
            if event.type == "ESC" and event.value == "PRESS" and not self.overlay_manager.native_popup_open:
                self.schedule_action(lambda _context: wizard.close(defer=wizard._first_run))
            return self._keyboard_router.route(event.type, event.value, capture=True)
        drag = self.__dict__.get("asset_drag")
        if event.type == "ESC" and drag is not None and drag.payload is not None:
            # Scene drags suspend text capture, but their cancellation must
            # still reach poll_event. Keep key-up after the payload is cleared.
            return self._keyboard_router.route(event.type, event.value, capture=True)
        prompt_drag = self.__dict__.get("prompt_drag")
        if event.type == "ESC" and prompt_drag is not None and prompt_drag.dragging:
            # The drag controller consumes Escape in its frame tick. Retain
            # both edges without also dismissing a pinned hero profile.
            return self._keyboard_router.route(event.type, event.value, capture=True)
        squad = self.__dict__.get("hero_squad_rail")
        if event.type == "ESC" and event.value == "PRESS" and squad is not None and squad.escape():
            # A pinned namecard remains dismissible after the pointer leaves
            # ImGui. The router retains key-up after closing the card.
            return self._keyboard_router.route(event.type, event.value, capture=True)
        # The exclusive image editor owns every key, with or without modifiers:
        # any key Blender sees would run its keymap (X delete, N sidebar,
        # Space playback, Ctrl+Space maximize ...) on the scene behind it.
        image_edit = self.__dict__.get("image_edit")
        if (
            image_edit is not None
            and image_edit.visible
            and is_keyboard_event(event)
            and not (self.owns_text_keyboard() or self.owns_modal_keyboard())
        ):
            if event.value == "PRESS":
                # Entering edit mode swaps in a fullscreen Area, which
                # releases area-bound keyboard capture. The exclusive
                # editor reclaims it on its next key, otherwise
                # poll_key_event drops keys until a pointer press.
                self.restore_keyboard_focus()
            return self._keyboard_router.route(event.type, event.value, capture=True)
        companion = self.__dict__.get("wallet_companion")
        if event.type == "ESC" and event.value == "PRESS" and companion is not None and companion.escape():
            # Her menu is a native popup without keyboard navigation: Escape reaches it here. Keep key-up.
            return self._keyboard_router.route(event.type, event.value, capture=True)
        detail = self.__dict__.get("focus_detail")
        if event.type == "ESC" and event.value == "PRESS" and detail is not None and detail.escape():
            # The zoom viewer, then a marker's details, close wherever the pointer is. Keep key-up.
            return self._keyboard_router.route(event.type, event.value, capture=True)
        return super().route_text_keyboard_event(event)

    def handler_update(self):
        if self.should_refresh_client():
            self.refresh_client()
        if self.generation_interface_ready:
            self.ensure_client_descriptors()
            self.refresh_generation_button_label()
        self.generation_state_store.flush_async()

    def _online_history_shortcut_owned(self, event: bpy.types.Event | None) -> bool:
        """Keep a browser shortcut and its key-up out of Blender's keymap."""
        if event is None:
            return False
        if self._keyboard_capture_suspended:
            self._online_history_owned_keys.clear()
            return False
        if event.type in self._online_history_owned_keys:
            if event.value == "RELEASE":
                self._online_history_owned_keys.discard(event.type)
            return True
        if not self.settings_panel._history_window.visible and not self.asset_library_ui.quick_preview_active:
            return False
        history = self.settings_panel._online_history
        if not (history.keyboard_owned or history.pointer_owned):
            return False
        if event.type in {"ESC", "A", "SPACE", "LEFT_ARROW", "RIGHT_ARROW"}:
            if event.value == "PRESS":
                self._online_history_owned_keys.add(event.type)
            return True
        return False

    def _asset_bench_shortcut_owned(self, event: bpy.types.Event | None) -> bool:
        """Keep explicit list select-all and its release out of the scene."""
        if event is None:
            return False
        if self._keyboard_capture_suspended:
            self._asset_bench_owned_keys.clear()
            return False
        if event.type in self._asset_bench_owned_keys:
            if event.value == "RELEASE":
                self._asset_bench_owned_keys.discard(event.type)
            return True
        if event.type != "A" or event.value != "PRESS":
            return False
        panel = self.history_panel
        if (self.scene_mode or panel.window_rect is None
                or not panel.owns_select_all_shortcut):
            return False
        if not (event.ctrl or event.oskey) or event.alt or event.shift:
            return False
        self._asset_bench_owned_keys.add(event.type)
        return True

    def should_pass_event(
        self,
        event: bpy.types.Event | None = None,
        *,
        ui_blocked: bool | None = None,
        text_session_hit: bool | None = None,
    ):
        proofreading = self.__dict__.get("translation_workbench")
        if proofreading is not None and proofreading.owns_event(event):
            return False
        if self._customization_handoff_active:
            return super().should_pass_event(event, ui_blocked=True, text_session_hit=text_session_hit)
        wizard = self.__dict__.get("customization_wizard")
        if event is not None and event.type == "ESC" and (
                wizard is not None and wizard.visible or self.__dict__.get("_customization_escape_owned", False)):
            self._customization_escape_owned = event.value != "RELEASE"
            if event.value == "PRESS" and wizard is not None:
                self.schedule_action(lambda _context: wizard.close(defer=wizard._first_run))
            return False
        squad = self.__dict__.get("hero_squad_rail")
        if (event is not None and event.type == "LEFTMOUSE" and event.value == "PRESS"
                and squad is not None):
            # Viewport presses are intentionally not forwarded to ImGui, but
            # still dismiss a pinned card without taking the scene gesture.
            squad.pointer_press(self.event_imgui_mouse_position(event))
        drag = self.__dict__.get("asset_drag")
        if (event is not None and event.type == "RIGHTMOUSE"
                and drag is not None and drag.payload is not None):
            # Capture both edges through the ordinary pointer router. Merely
            # returning False here would lose release once cancellation clears
            # the payload, leaving ImGui's right button held down.
            return super().should_pass_event(event, ui_blocked=True, text_session_hit=False)
        prompt_drag = self.__dict__.get("prompt_drag")
        if (event is not None and event.type in {"RIGHTMOUSE", "ESC"}
                and prompt_drag is not None and prompt_drag.dragging):
            return super().should_pass_event(event, ui_blocked=True, text_session_hit=False)
        chroma_key = getattr(self, "chroma_key", None)
        if (
            (self.image_edit.visible or (chroma_key is not None and chroma_key.visible))
            and event is not None
            and event.type == "ESC"
        ):
            if event.value == "PRESS":
                if self.image_edit.visible:
                    self.image_edit.close()
                elif chroma_key is not None:
                    chroma_key.close()
            return False
        if self._online_history_shortcut_owned(event):
            return False
        if self._asset_bench_shortcut_owned(event):
            return False
        master = self.__dict__.get("master_move")
        if master is not None and master.handle_key(event):
            return False
        inbox = self.__dict__.get("inbox_window")
        feedback = self.__dict__.get("feedback_window")
        announcements = self.__dict__.get("announcements_window")
        update = self.__dict__.get("update_window")
        account_bar = self.__dict__.get("user_status_bar")
        account_menu = account_bar.__dict__.get("menu") if account_bar is not None else None
        bench = self.__dict__.get("history_panel")
        bench_menu = bench.__dict__.get("_bench_controls_menu") if bench is not None else None
        if event is not None and event.type == "ESC" and (
            getattr(getattr(self, "space_map", None), "popup_rect", None)
            or getattr(getattr(self, "component_center", None), "keyboard_owned", False)
            or (inbox is not None and inbox.keyboard_owned)
            or (feedback is not None and feedback.keyboard_owned)
            or (announcements is not None and announcements.keyboard_owned)
            or (update is not None and update.keyboard_owned)
            or (account_menu is not None and account_menu.open)
            or (bench_menu is not None and bench_menu.is_active())
            or getattr(getattr(self, "activity_island", None), "expanded", False)
            or getattr(self, "_scene_action_rail_popup", False)
            or getattr(self, "_tool_bar_placement_rect", None) is not None
            or getattr(self, "_os_header_more_open", False)
            or getattr(getattr(self, "viewport_display", None), "open", False)
            or getattr(getattr(self, "role_command_bar", None), "_editing_slots", False)
            or getattr(self, "_scene_action_escape_owned", False)
        ):
            # The action popup keeps Escape even after the pointer leaves it.
            # The popup stack handles dismissal; higher dialogs retain their
            # normal Escape ownership.
            # Retain key-up after dismissal too, or ImGui keeps Escape down
            # and a subsequently opened popup cannot receive a new press.
            self._scene_action_escape_owned = event.value != "RELEASE"
            self.restore_keyboard_focus()
            return False
        if (event is not None and event.type == "ESC" and event.value == "PRESS"
                and self._local_reference_composer_only and self._local_reference_layout is None
                and not self.local_references.visible and not self.owns_text_keyboard()):
            # The composer kept open after scene sampling closes like the sampler did.
            self.end_local_reference_layout()
            return False
        if self._board_nav_consume_wheel(event):
            return False
        controls = getattr(self, "scene_video_controls", None)
        if controls is not None and controls.viewport_passthrough(event):
            if not self._is_pointer_event(event):
                return True
            # Route navigation button edges through the normal gesture owner;
            # only this mouse-only transport's hover blocker is discounted.
            ui_blocked = False
        return super().should_pass_event(
            event,
            ui_blocked=ui_blocked,
            text_session_hit=text_session_hit,
        )

    def handler_draw(self, _area: bpy.types.Area):
        proofreading = self.__dict__.get("translation_workbench")
        # Animation completion runs earlier in this same ImGui frame.
        if not self.interface_visible:
            return
        squad = self.__dict__.get("hero_squad_rail")
        if squad is not None:
            squad.begin_frame()
        if is_clean_capture_active():
            if self.prompt_drag.dragging:
                self.prompt_drag.cancel("Capture")
            return
        self.prompt_drag.begin_target_frame()
        self.prompt_drag.begin_source_frame()
        pref = get_pref()
        self._enable_profiler_overlay = pref.enable_profiler_overlay
        try:
            scope_begin("handler_update")
            try:
                self.handler_update()
            finally:
                scope_end()
        except Exception:
            pass

        try:
            self._tick_customization_handoff()
            self.training_center.begin_frame()
            if self.customization_wizard.visible:
                self.inbox_window.suspend()
                self.feedback_window.suspend()
                announcements = self.__dict__.get("announcements_window")
                if announcements is not None:
                    announcements.suspend()
                self.update_window.suspend()
                self.user_status_bar.suspend()
                self._hide_tool_bar(preserve_placement=True)
                self.role_command_bar.suspend_viewport()
                self.customization_wizard.draw(self)
                self.notification_stack.draw_and_update()
                self.agent_panel.draw_approval_overlay()
                return
            self._begin_customization_handoff_input()
            self.card_workspace.begin_asset_targets_frame()
            self.asset_drag.draw_source_bridge()
            self.asset_library_ui.sync_quick_preview_drag()
            if self.asset_library_ui.quick_preview_modal:
                # Quick look owns this viewport, like the image editor. Normal
                # business windows must not retain z-order or input above it.
                self._clear_workbench_geometry()
                self._hide_tool_bar(preserve_placement=True)
                self.role_command_bar.suspend_viewport()
                self.asset_library_ui.draw_manager(self)
                self.asset_library_ui.draw_lifecycle_overlays(self)
                self._draw_customization_approval_overlay()
                self.asset_drag.tick()
                if proofreading is not None:
                    proofreading.draw()
                return
            if self.image_edit.visible:
                self.inbox_window.suspend()
                self.feedback_window.suspend()
                announcements = self.__dict__.get("announcements_window")
                if announcements is not None:
                    announcements.suspend()
                self.update_window.suspend()
                self.user_status_bar.suspend()
                editor_recovery = imgui.error_recovery_store_state()
                try:
                    self.image_edit.draw()
                except Exception as error:
                    if not self.training_center.legacy_running:
                        raise
                    imgui.error_recovery_try_to_recover_state(editor_recovery, free_handle=False)
                    logger.exception("Training image editor could not draw")
                    self.training_center.report_editor_error(str(error))
                finally:
                    imgui.error_recovery_free_state(editor_recovery)
                # The fullscreen editor covers the viewport: its own targets
                # (extra references) take drops, the hidden scene never does.
                # Dragging an open image out hides the editor, and the scene takes the drop.
                self.asset_drag.tick(scene_targets=self.image_edit.drag_hidden)
                self.training_center.draw()
                self._draw_customization_approval_overlay()
                if proofreading is not None:
                    proofreading.draw()
                return
            if self.training_center.visible and not self.training_center.legacy_running:
                # The commission desk is a dedicated learning surface. Newly
                # appearing business windows must not cover its native controls.
                self._clear_workbench_geometry()
                self._hide_tool_bar(preserve_placement=True)
                self._draw_studio_mode_bar()
                self.training_center.draw()
                self.draw_and_update_error_log()
                self._draw_customization_approval_overlay()
                return
            if self.training_center.legacy_running:
                self._clear_workbench_geometry()
                self._hide_tool_bar(preserve_placement=True)
                self.training_center.draw()
                self._draw_customization_approval_overlay()
                return
            chroma_key = getattr(self, "chroma_key", None)
            if chroma_key is not None and chroma_key.visible:
                self.inbox_window.suspend()
                self.feedback_window.suspend()
                announcements = self.__dict__.get("announcements_window")
                if announcements is not None:
                    announcements.suspend()
                self.update_window.suspend()
                self.user_status_bar.suspend()
                chroma_key.draw()
                return
            if self.scene_mode and self.role_window.focus_requested:
                self.set_scene_mode(False)
            self._update_right_panel_yield(_area)
            if self.scene_mode:
                self._clear_workbench_geometry()
            # Publish the selection toolbar first so adjacent handles avoid its
            # current geometry instead of chasing the previous frame's position.
            scope_begin("draw_tool_bar")
            if self.welcome_hub.visible:
                self._hide_tool_bar(preserve_placement=True)
            else:
                self.draw_tool_bar()
            scope_end()
            scope_begin("draw_scene_handles")
            draw_scene_asset_handle(self)
            self.scene_actions.draw()
            self.asset_arrangement.draw()
            scope_end()

            if not self.scene_mode or self._local_reference_composer_only:
                scope_begin("draw_studio_panel")
                self.studio_shell.draw()
                scope_end()
            if not self.scene_mode:
                scope_begin("draw_asset_library_manager")
                self.asset_library_ui.draw_manager(self)
                scope_end()

                scope_begin("draw_prompt_optimizer")
                self.prompt_optimizer_ui.draw_window(self)
                scope_end()

                scope_begin("draw_role_window")
                self.role_window.draw(self)
                scope_end()
            else:
                self.draw_and_update_error_log()

            if not self.scene_mode:
                scope_begin("draw_subagent_windows")
                self.agent_panel.draw_subagent_windows()
                scope_end()

            scope_begin("draw_board_navigation")
            self.draw_board_navigation()
            scope_end()
            if not self.scene_mode:
                scope_begin("draw_world_env_panel")
                self.draw_world_env_panel()
                scope_end()

                scope_begin("draw_user_status_bar")
                if not self.right_panel_yield.hidden:
                    self.user_status_bar.draw(self)
                scope_end()

                scope_begin("draw_right_panel")
                self.history_panel.draw()
                scope_end()

                scope_begin("draw_right_sidebar")
                if not self.right_panel_yield.hidden:
                    self.sidebar_panel.draw()
                scope_end()

            self._register_prompt_drag_targets()
            self.prompt_drag.end_target_frame()
            self.prompt_drag.end_source_frame()

            # Recovery controls must be submitted after newly restored business
            # windows, whose first appearance otherwise covers the mode bar.
            scope_begin("draw_studio_mode_bar")
            self._draw_studio_mode_bar()
            scope_end()
            # Clear confirmations float above whichever panel asked for them.
            self.clear_confirm.draw()
            # A minimized image editor docks beside this frame's mode bar in both modes.
            self.image_edit.draw_minimized()
            # Dependents read this frame's mode controls, including on restore
            # and resize; stale rectangles would briefly overlap top navigation.
            space_map = getattr(self, "space_map", None)
            if space_map is not None:
                scope_begin("draw_space_map")
                space_map.draw()
                scope_end()
            # Portraits and their speech need this frame's top navigation
            # geometry to keep their spacing stable during UI scale changes.
            scope_begin("draw_role_command_bar")
            if squad is not None:
                squad.draw()
            # The hero bar's own switch decides; a mode writes it once when chosen.
            if self.welcome_hub.visible or focus_enabled() or (squad is not None and squad.visible):
                self.role_command_bar.suspend_viewport()
            else:
                self.role_command_bar.draw(self)
            scope_end()
            scope_begin("draw_activity")
            self.forge.draw()
            self.activity_island.draw()
            # Where the Agent looks, reads, edits, operates and points, drawn after its island.
            presence = self.__dict__.get("agent_presence")
            if presence is not None:
                presence.draw()
            scope_end()
            scope_begin("draw_utility_windows")
            drafts = getattr(self, "generation_drafts", None)
            if drafts is not None:
                drafts.draw()
            refinement = getattr(self, "refinement", None)
            if refinement is not None:
                refinement.draw()
            self.theme_panel.tick()
            self.environment_panel.tick()
            self.material_panel.tick()
            self.settings_panel._history_window.draw()
            self.asset_library_ui.draw_lifecycle_overlays(self)
            if not self.scene_mode:
                self.inbox_window.draw()
                self.feedback_window.draw()
                self.announcements_window.draw()
            else:
                self.inbox_window.suspend()
                self.feedback_window.suspend()
                announcements = self.__dict__.get("announcements_window")
                if announcements is not None:
                    announcements.suspend()
            self.local_references.draw()
            self.focus_discovery.draw()
            self.focus_detail.draw()
            self.master_move.draw()
            scope_end()
            cards = getattr(self, "action_cards", None)
            if cards is not None:
                scope_begin("draw_action_cards")
                cards.draw()
                scope_end()
            scope_begin("draw_scene_overlays")
            workspace = getattr(self, "card_workspace", None)
            if workspace is not None:
                workspace.draw()
            # Transport placement needs this frame's expanded card geometry,
            # including immediately after a viewport or display-scale change.
            self.scene_video_controls.draw()
            placeholders = self.__dict__.get("generation_placeholders")
            if placeholders is not None:
                placeholders.draw()
            # Labels stay on the background draw list, but their placement
            # must avoid this frame's full card windows and transparent gaps.
            self.asset_focus_overlay.draw()
            # Guidance published by the active viewport tool (keys, sources, caption).
            tool_hud = self.__dict__.get("scene_tool_hud")
            if tool_hud is not None:
                tool_hud.draw()
            scope_end()
            # Aurora stands over the scene's cards and labels, like a pet on the desk.
            companion = self.__dict__.get("wallet_companion")
            if companion is not None:
                scope_begin("draw_wallet_companion")
                companion.draw()
                scope_end()
            scope_begin("draw_component_center")
            self.component_center.draw()
            scope_end()
            self.viewport_display.draw()

            # New ImGui windows append to display order even when a modal
            # blocks their input. Create the hub before opening update modals.
            if not self.scene_mode:
                scope_begin("draw_welcome_hub")
                self.welcome_hub.draw(self)
                scope_end()

            # Drawn after every window so its modal blocks the whole Studio while assets move.
            scope_begin("draw_asset_library_move")
            self.asset_library_move_dialog.draw()
            scope_end()

            scope_begin("draw_update_window")
            self.update_window.tick()
            self.update_window.draw()
            scope_end()

            journey = self.training_center.journey
            if journey.running:
                history_rect = self.history_panel.window_rect
                if history_rect is not None:
                    journey.observe_anchor("studio.regions.results", history_rect)
                    journey.observe_anchor("generation.results", history_rect)
                scene_rect = get_scene_content_rect(self)
                journey.observe_anchor("studio.regions.scene", (scene_rect.x_min, scene_rect.y_min,
                    scene_rect.width, scene_rect.height))
            self.training_center.draw()
            # Efficient mode offers training as one line under the activity island instead.
            if not self._customization_handoff_active and get_pref().assistant_presence != "FOCUS":
                self.training_center.draw_invitation_hint()

            # 右上角常驻通知栈 (agent 完成 / 定时任务报告), 手动点击才消失。
            scope_begin("draw_notification_stack")
            self.notification_stack.draw_and_update()
            scope_end()

            # 权限审批弹层: 与激活面板无关, 保证任何面板下
            # (含外部 MCP 触发的请求)都能弹出并处理。
            scope_begin("draw_approval_overlay")
            self._draw_customization_approval_overlay()
            scope_end()

            if not self.scene_mode and pref.debug_show_vfx_gallery:
                from ..gui.app.vfx.vfx_gallery import draw_vfx_gallery

                scope_begin("draw_vfx_gallery")
                pref.debug_show_vfx_gallery = draw_vfx_gallery()
                scope_end()

            if not self.scene_mode and pref.show_theme_editor:
                scope_begin("draw_theme_editor")
                if not self.theme_editor.draw():
                    pref.show_theme_editor = False
                scope_end()

            if proofreading is not None:
                proofreading.draw()

            if not self.scene_mode and pref.show_component_style_gallery:
                scope_begin("draw_component_style_gallery")
                if not self.component_style_gallery.draw():
                    pref.show_component_style_gallery = False
                scope_end()

        except Exception as e:
            if not _exceptions_equal(self._last_exception, e):
                self._last_exception = e
                logger.error(e)
            raise e
        finally:
            try:
                self._end_customization_handoff_input()
            finally:
                # The main draw body has several deliberate early returns for
                # modal surfaces. Closing the source/target frame here keeps
                # the native drag state coherent on those paths and on
                # exceptions from the handoff cleanup itself.
                self._finish_prompt_drag_frame()

        p = Profiler.get()
        self._profiler_overlay.visible = self._enable_profiler_overlay
        if self._enable_profiler_overlay:
            self._profiler_overlay.update(self._last_profile_session, profiler=p)
            self._profiler_overlay.draw()
        if self._enable_profiler_overlay and not self._profiler_overlay.visible:
            if p.cprofile_active:
                p.stop_cprofile()
            pref.enable_profiler_overlay = False
            self._enable_profiler_overlay = False

        self.asset_drag.tick()

    def draw_and_update_error_log(self):
        for error in self.client.take_errors():
            self.push_error_message(error)
        for status, message in self.client.take_notifications():
            self._push_notification(status, message)
        for error in self.state.take_errors():
            self.push_error_message(error)
        for status, message in self.state.take_notifications():
            self._push_notification(status, message)
        self.bubble_logger.draw_and_update()

    def test_webp_animation(self):
        test_webp_animation(self)
