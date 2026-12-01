from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable
from dataclasses import replace

from slimgui import imgui

from .....i18n import _T
from .....i18n.translations.agent_guide import CONTEXT as GUIDE_TCTX
from .....utils.assets import STUDIO_ICONS_ROOT
from .base import Theme
from .guidance import guidance_colors
from .manager import get_theme, theme_manager
from ...controls import (
    Box, Button, Drag, Dropdown, EnumTile, Frame, IconButton, ImageCell,
    SegmentedControl, Toggle, configure_expanded_enum_tile, control_height, drag_style, dropdown_style, enum_tile_style,
    icon_button_style, segmented_control_style, text_button_style,
)
from ...paint import (
    BoxStyle, draw_centered_icon, draw_ellipsized_text, draw_smooth_rect_filled, stroke_layers,
)
from ...settings_choices import draw_compact_swatch_chips, draw_settings_choices, settings_choice_height
from ...settings_surfaces import draw_settings_selection, draw_settings_surface
from ...settings_account_preview import account_preview_height, draw_account_preview
from ...texture import TexturePool
from ...media_viewport import MediaViewportState, draw_media_viewport
from ...confirm_popover import (
    POPUP_WIDTH as CONFIRM_POPOVER_WIDTH,
    confirm_popover_height,
    draw_confirm_popover_body,
)
from ...media_transport import TransportState, draw_media_transport
from ...model_view_controls import PreviewChromeState, draw_model_preview_overlay, draw_preview_backdrop, draw_model_cover_menu
from ...model_view_layout import cover_menu_rect
from ...model_quality_controls import QualityRailState, draw_quality_overlay
from ...preview_performance import QUALITY_LEVELS, PreviewFrameStats
from ...model_view_state import ModelViewState
from ...asset_filter_controls import (FilterChip, ChoiceRow, TagSuggestion, draw_filter_strip,
                                      draw_choice_row, draw_filter_field, draw_tag_switch, draw_tag_suggestion, draw_tag_select)
from ...asset_transfer_controls import TransferCard, draw_transfer_card, draw_storage_modes
from ...asset_color_controls import ColorPickerState, draw_color_picker, draw_palette
from ...asset_browser_chrome import (BrowserProperty, draw_asset_browser_chrome, draw_browser_toolbar, draw_browser_footer,
                                     draw_thumbnail_size_bar,
                                   draw_browser_icon_button, draw_browser_navigation, draw_browser_properties,
                                   draw_browser_button, draw_browser_chip, draw_browser_stars, draw_browser_fold,
                                   draw_browser_sort, draw_browser_marquee, draw_splat_asset_button)
from ...panel_header import PanelHeaderState
from ...dialog import DialogAction, ModalDialog
from ...components.material_comparison import (MaterialComparison, VersionChoice, draw_material_comparison,
                                              draw_material_reference, draw_version_choices)
from ...header_close import HEADER_CLOSE_DISMISS_ICON, draw_header_close_button
from ...generation_controls import GenerationCampaignPrice, GenerationSubmitButton, generation_submit_label
from ...widgets import CustomWidgets, with_child
from ...components.analytics.common import ComponentCanvas, Rect
from ...components.analytics.gallery import AnalyticsGallery
from ...components.analytics import demo
from ...components.analytics.table import DataTable, TableState
from ...components.loading_spinner import draw_loading_spinner
from ...components.token_usage import (FooterLabel, TokenMetric, TokenUsageFonts, TokenUsageState, TokenUsageView,
                                       TokenContextView,
                                       draw_usage_row, draw_usage_footer)
from ...components.demo_bar import (DemoBarFonts, DemoBarLabels, DemoBarSpec, DemoBarState, demo_bar_size,
                                    draw_demo_bar)
from ...scene_box_fx import EffectFrame, SceneBoxStyle, draw_effect, draw_outline, draw_scene_box
from ...components.stage_bar import (StageBarLabels, StageBarSpec, StageMark, StageRow, StageRowTone,
                                     draw_stage_bar, stage_bar_size)
from ...components.demo_marks import draw_drag_line, draw_key_caps, draw_value_chip, key_caps_size
from ...components.menu_trigger import draw_menu_trigger, trigger_width
from ...components.mode_menu import ModeControl, ModeMenuItem, menu_size, segments_width
from ...components.mail_conversation import MailAttachment, MailConversation, MailThreadMessage, MailThreadSpec
from ...components.mail_controls import MailAttach, MailChoice, MailControls, MailToggle
from ...components.attachment_draft import AttachmentDraftItem, AttachmentDraftView
from ...components.reference_views import ReferenceViewQueue, ReferenceViewSlot
from ...components.theme_cards import ThemeCover, ThemeProductionRow, draw_theme_cover, draw_theme_row
from ...components.translation_rows import TranslationRow, draw_translation_row
from ...components.asset_naming import FolderForm, NameRow, draw_folder_form, draw_name_row, draw_name_selection
from ...components.filmstrip import FilmstripCell, draw_filmstrip
from ...components.hover_slider_popover import HoverSliderPopover, HoverSliderSpec
from ...filmstrip_state import FilmstripState
from ....descriptors.asset_list import (
    ASSET_CARD_BADGE_SIZE,
    PreparedAssetTypeBadge,
    _calc_asset_grid,
    asset_cell_rounding,
    asset_label_rounding,
    draw_asset_card_caption,
    draw_asset_count_badge,
    draw_asset_type_badge,
    prepare_asset_type_badge,
    reference_bar_colors,
)
from ....descriptors.media_tool_ui import tool_tile_style
from ...hover_media import draw_media_hover, media_from_path
from ...tooltip import HoverRect
from ...components.update_presentation import (
    ChangelogView, NoteTone, ProgressSpec, RevealSpec, ResultSpec, StepState, UpdateChip, UpdateFonts, UpdateStep,
    VersionCardSpec, draw_changelog, draw_progress, draw_result, draw_reveal, draw_version_card, layout_changelog,
    progress_height, result_height, reveal_height, version_card_height,
)
from ...components.download_progress import (
    DownloadProgressSpec, DownloadTone, download_progress_height, draw_download_progress, format_transfer,
)
from ...components.balance_gauge import GaugeSpec, draw_balance_gauge
from ...components.server_cards import ServerCard, ServerCardsState, draw_server_cards, server_cards_height
from ...components.usage_plan_card import (PlanBar, PlanCardSpec, PlanMeter, PlanReminder, PlanTile, draw_plan_card,
                                           plan_card_height)
from ...components.wallet_companion_view import (CompanionMenuSpec, DialogueButton, DialoguePlace, DialogueSpec,
                                                 FigureSpec, MenuRow, MenuSlider, dialogue_layout,
                                                 draw_companion_menu, draw_dialogue, draw_emote, draw_figure,
                                                 figure_layout, plate_gauge_width)
from ...role_text import role_fonts
from ...typography import STRONG_NOTE, font_px
from ...wallet_companion_lines import CATCHPHRASES, Voice
from ....agent.roles import active_locale
from ...components.layer_list import LayerAction, LayerList, LayerRow
from ...components.slice_grid import SliceGridControls, SliceGridValues
from ...components.scene_drop_indicator import (
    SceneDropIndicatorSpec, SceneDropIndicatorState, SceneLandingSpec, draw_scene_drop_indicator, draw_scene_landing,
)
from ...components.shortcut_strip import ShortcutItem, draw_shortcut_strip
from ...components.sampling_hint import (
    SamplingHintSpec, SamplingHintState, SamplingPointerKind, SamplingPointerSpec,
    draw_sampling_hint, draw_sampling_pointer,
)
from ...components.discovery_panel import (
    DiscoveryChoice, DiscoveryPanelSpec, DiscoveryPanelState, DiscoveryPhase, DiscoveryRow, DiscoveryRowState,
    discovery_panel_height, draw_discovery_panel,
)
from ...components.floating_panel import (PANEL_WIDTH as FLOATING_PANEL_WIDTH, FloatingHeader, HeaderButton,
                                          PanelMenuItem, PanelThumb, draw_menu_separator, draw_menu_slider_row,
                                          menu_slider_row_size)
from ...components.setting_rows import SettingRows, row_button, row_button_width, row_toggle, toggle_width
from ...components.master_move_panel import (AdviceState, MasterMovePanelSpec, MasterMovePanelState, MoveGroup,
                                             MoveResult, MoveSuggestion, MoveTile, draw_master_move_panel,
                                             master_move_panel_height)
from ....scene_actions import master_moves
from ...components.focus_detail_panel import (
    PANEL_WIDTH as FOCUS_DETAIL_WIDTH, FocusDetailPhase, FocusDetailRange, FocusDetailSpec, FocusDetailState,
    draw_focus_detail_panel, focus_detail_panel_height,
)
from ...focus_visuals import draw_focus_card, draw_focus_dot, draw_leader, draw_overflow_card
from ...scene_surfaces import (draw_framed_surface, draw_corner_grip, scene_button, scene_button_width,
                               control_icon_button)
from ....local_references.focus_cards_layout import card_layout, leader_path, object_box
from ...components.banner import BannerSpec, BannerTone, draw_banner
from ...components.coachmark import CoachmarkFonts, CoachmarkSpec, coachmark_height, draw_coachmark
from ...components.focus_frame import draw_focus_frame, draw_guide_frame, focus_frame_extent, guide_frame_extent
from ...components.guide_card import (GuideCardFonts, GuideCardLabels, GuideCardSpec, GuideCardTone, draw_guide_card,
                                       guide_card_height)
from ...components.guide_marks import (GuideChipSpec, GuidePointerSpec, draw_guide_chip, draw_guide_pointer,
                                       guide_chip_size)
from ...agent_marks import action_color
from ....component.feedback_preflight import FeedbackPreflightResult, preflight_feedback
from ...display_scale import ui_unit
from ...panel_resize import draw_splitter_grip, splitter_grip
from ...material_symbols import material_icon
from .update_presentation import update_presentation_colors
from .....update_changelog import ChangelogEntry

if TYPE_CHECKING:
    from ....panels.app import AIStudio


_PREFLIGHT_FIELD_LABELS: dict[str, str] = {
    "observed": "Actual result",
    "expected": "Expected result",
    "reproduction": "Reproduction steps",
    "frequency": "Frequency",
}


def _mail_preflight_status(result: FeedbackPreflightResult, *, completed: bool = False) -> str:
    if result.kind != "ISSUE":
        return _T("AI rewrite complete; you can keep editing") if completed else ""
    if result.has_missing_fields:
        fields = ", ".join(_T(_PREFLIGHT_FIELD_LABELS[field]) for field in result.missing_fields)
        message = "AI rewrite complete; missing details: {fields}" if completed else "Missing details: {fields}"
        return _T(message).format(fields=fields)
    return _T("AI rewrite complete; you can keep editing" if completed else "Feedback details look complete")


class _GalleryAppPreview:
    """Delegate visual dependencies while making the header close action inert."""

    def __init__(self, app: "AIStudio") -> None:
        self._app = app

    def close_panel(self) -> None:
        pass

    def __getattr__(self, name: str):
        return getattr(self._app, name)


class _GenerationHeaderPreview:
    """Draw the production header against an isolated, non-mutating owner."""

    def __init__(self, app: "AIStudio") -> None:
        self.app = _GalleryAppPreview(app)
        self._panel_header = PanelHeaderState()
        self.header_uv_scroll = 0.0
        self._header_title_size_cache = {}

    def draw(self, panel_config: dict) -> None:
        from ....panels.generation_panel import GenerationPanel

        GenerationPanel._draw_header(self, panel_config)

    def _draw_pad_gradient(self, *args, **kwargs) -> None:
        from ....panels.generation_panel import GenerationPanel

        GenerationPanel._draw_pad_gradient(self, *args, **kwargs)

    def _draw_pad_stroke(self, *args, **kwargs) -> None:
        from ....panels.generation_panel import GenerationPanel

        GenerationPanel._draw_pad_stroke(self, *args, **kwargs)

    def _emit_seamless_pattern(self, *args, **kwargs) -> None:
        from ....panels.generation_panel import GenerationPanel

        GenerationPanel._emit_seamless_pattern(self, *args, **kwargs)

    def _draw_header_close_button(self, *args, **kwargs) -> None:
        from ....panels.generation_panel import GenerationPanel

        GenerationPanel._draw_header_close_button(self, *args, **kwargs)


class ComponentStyleGalleryPanel:
    """Gallery of every project-owned ImGui component used by Studio UI."""

    def __init__(self, app: "AIStudio") -> None:
        self._material_gallery_version = "a"
        self._material_gallery_reference = str(STUDIO_ICONS_ROOT / "media/render_previews/concrete_cat_statue_render.webp")
        # Gallery-local server choice: a click arms the confirmation strip, Switch moves the current server.
        self._gallery_server = "cn"
        self._gallery_server_pending: str | None = None
        self._gallery_plan = ("month", 6000, "remind")
        self._gallery_looks = {"scale": 80, "opacity": 90, "brightness": 90}
        self._gallery_menu_at = (0.0, 0.0)
        self._asset_color = ColorPickerState()
        self._asset_folder_form = FolderForm("Industrial equipment")
        self._asset_name_row = NameRow("gallery", "model_001", "Industrial robot_001", True, "Ready")
        self.app = app
        self._asset_viewport = MediaViewportState()
        self._bench_thumbnail = 100.0
        self._asset_filmstrip = FilmstripState()
        self._asset_filmstrip_selected = "8"
        self._asset_filmstrip_keys = tuple(str(index) for index in range(40))
        self._asset_model_state = ModelViewState()
        self._asset_model_chrome = PreviewChromeState()
        self._asset_quality_chrome = QualityRailState()
        self._asset_dynamic_resolution = True
        self._asset_frame_stats = PreviewFrameStats()
        # Waiting cards at library, narrow and compact canvas sizes, then the slow-preview advice.
        self._notice_specimens = tuple(
            (f"GalleryNotice{index}", width, height, preparing, ModelViewState(quality="high"),
             PreviewChromeState(), QualityRailState(), PreviewFrameStats())
            for index, (width, height, preparing) in enumerate(((433, 382, True), (360, 420, True), (300, 330, True),
                                                               (433, 382, False))))
        self._slice_grid = SliceGridControls("GallerySlice")
        self._slice_grid_values = SliceGridValues(offset_x=16, offset_y=24, gap_x=8, gap_y=12)
        self._reference_view_queue = ReferenceViewQueue("GalleryReferenceViews")
        self._reference_view_cell = ImageCell("##GalleryReferenceCell")
        self._count_badge_cache: tuple[Theme, PreparedAssetTypeBadge | None] | None = None
        self._type_badge_cache: tuple[Theme, float, dict[str, PreparedAssetTypeBadge | None],
                                      dict[str, PreparedAssetTypeBadge | None]] | None = None
        self._reference_view_filled = {"reference_images": True, "left_view": False,
                                       "back_view": True, "right_view": False}
        self._layer_list = LayerList("GalleryLayers")
        self._layer_visible = {"text": True, "stroke": False, "photo": True}
        self._layer_selected = "photo"
        self._layer_collapsed = False
        self._layer_locked = {"text": False, "stroke": True, "photo": False, "__background__": True}
        self._layer_order = ["text", "stroke", "photo"]
        self._enum_value = "render"
        self._segment_value = "place"
        self._dropdown_value = "preview"
        self._theme_chips_value = get_theme().name
        self._drag_value = 42.0
        self._hover_slider_value = 80.0
        self._hover_slider = HoverSliderPopover("##gallery_hover_slider")
        self._clear_confirm_skip = False
        self._clear_confirm_choice = ""
        self._toggle_value = True
        self._legacy_toggle_value = True
        self._sample_dialog = ModalDialog("##GallerySampleDialog", "##GallerySampleDialogHeader")
        self._sample_dialog_choice = ""
        self._legacy_slider_value = 55.0
        self._legacy_slider_int = 6
        self._color_value = (0.18, 0.62, 0.92, 1.0)
        # Changelog layout caches on view identity, so the sample views are built once.
        self._update_sample_views: tuple[ChangelogView, ...] = ()
        # The settings sample is deliberately local to the gallery.  It is a
        # visual/interaction fixture and must never write the real preference
        # RNA properties while designers compare states in the viewport.
        self._settings_demo_primary = "account"
        self._settings_demo_secondary = "profile"
        self._settings_demo_login = "signed_in"
        self._settings_demo_security = "STANDARD"
        self._settings_demo_default_model = "gpt-5.4"
        self._settings_demo_theme = "MIDNIGHT"
        self._settings_demo_density = "STANDARD"
        self._settings_demo_corners = "SOFT"
        self._settings_demo_reason_style = "LED"
        self._settings_demo_presence = "STANDARD"
        self._settings_demo_narration = "DIALOG"
        self._settings_demo_model = "gpt-5.4"
        self._settings_demo_thinking = {
            "gpt-5.4": "HIGH",
            "gpt-5.6": "BALANCED",
            "local": "STANDARD",
        }
        self._settings_demo_detail_mode = True
        self._settings_demo_muted = False
        self._settings_demo_advanced_expanded = False
        self._settings_demo_search = ""
        self._settings_demo_last_choice_height = 0.0
        self._settings_demo_values = {
            "ui_scale_mode": "AUTO",
            "show_board_navigation": True,
            "corner_smoothing": 45.0,
            "ui_scale_percent": 100.0,
            "ui_effects_profile": "BALANCED",
            "text_model": "sample-a",
            "genesis_default_reasoning": "medium",
            "vision_model": "shared",
            "agent_append_behavior": "followup",
            "focus_engine": "shared",
            "assistant_presence": "STANDARD",
            "card_presentation": "CARDS",
            "activity_narration_mode": "DIALOG",
            "security_profile": "balanced",
            "reference_thumbnail_display_mode": "FIT",
            "webhook_provider": "feishu",
        }
        self._generation_header_preview = _GenerationHeaderPreview(app)
        self._generation_submit_preview = GenerationSubmitButton()
        self._campaign_submit_preview = GenerationSubmitButton()
        self._generation_submit_preview_clicks = 0
        self._tripo_input_mode = "Text"
        self._tripo_input_tile = EnumTile(enum_tile_style(), "##gallery_tripo_input")
        self._discovery_panel_states = tuple(DiscoveryPanelState() for _index in range(7))
        self._focus_detail_states = tuple(FocusDetailState() for _index in range(3))
        self._master_move_panel_states = tuple(MasterMovePanelState() for _index in range(7))
        # Demo values for the rail and toolbar menu specimens.
        self._menu_slider_values = {"rail": 64.0, "toolbar": 48.0}
        # Demo state for the setting rows specimen.
        self._setting_rows = SettingRows("##GallerySettingRows")
        self._setting_rows_state = {"follow": True, "open": True, "installs": 0}
        self._analytics = AnalyticsGallery()
        self._external_table_canvas = ComponentCanvas()
        self._external_table_state = TableState()
        self._mail_conversation_preview = MailConversation()
        self._mail_draft_preview = AttachmentDraftView()
        self._mail_draft_examples = (
            AttachmentDraftItem("gallery-image", "viewport-example.png", "240 KiB",
                                media_from_path(str(STUDIO_ICONS_ROOT / "generation/image.png"))),
            AttachmentDraftItem("gallery-draft", "reproduction-steps.txt", "2 KiB",
                                media_from_path("reproduction-steps.txt")),
        )
        self._mail_draft_items = self._mail_draft_examples
        self._mail_controls_preview = MailControls()
        self._mail_demo_source = "feedback"
        self._mail_demo_filters = {"regular": "all", "feedback": "all"}
        self._mail_demo_category = "ISSUE"
        self._mail_demo_composing = True
        self._mail_demo_polish_state = ""
        self._mail_demo_diagnostics_state = ""
        self._mail_demo_error_report = True
        self._mail_demo_content = {
            "ISSUE": "打开设置后点击保存，界面没有反应。期望保存成功。复现步骤：打开设置，点击保存。每次都发生。",
            "SUGGESTION": "希望邮件中心可以更快看到新回复。",
            "OTHER": "我最近用节点组整理了一套常用的图像工作流。",
        }
        self._mail_demo_clicks = 0
        self._mail_demo_attached = True
        self._view = "analytics"
        self._token_usage_state = TokenUsageState()

    # ------------------------------------------------------------------
    # Settings redesign sample
    # ------------------------------------------------------------------

    # This is the complete information architecture from the approved
    # settings preview.  Pages intentionally stay as gallery fixtures: they
    # exercise the same native surfaces without writing Blender preferences.
    _SETTINGS_DEMO_NAV = (
        ("account", "账户", "settings/categories/account", (
            ("profile", "账户中心"), ("security", "安全策略"), ("devices", "已授权设备"),
        )),
        ("home", "常用", "material_symbols/dashboard_customize", (
            ("home", "启动与定制"),
        )),
        ("interface", "界面与声音", "settings/categories/appearance", (
            # ``layout`` is the stable gallery hit key used by the Blender
            # validation flow.  The visible label remains the approved
            # "外观与布局" wording from the design preview.
            ("layout", "外观与布局"), ("interaction", "交互与提醒"),
            ("audio", "声音与播报"), ("welcome", "欢迎页"),
            ("effects", "动效与资源"), ("preferences", "使用偏好"),
        )),
        ("creation", "模型与创作", "settings/categories/generation", (
            ("generation", "模型与服务"), ("agent", "Agent"),
            ("recognition", "智能识别"), ("tools", "放置与散布"),
        )),
        ("network", "网络与连接", "material_symbols/link", (
            ("network", "网络与连接"),
        )),
        ("safety", "安全与隐私", "material_symbols/warning", (
            ("safety", "安全与隐私"),
        )),
        ("storage", "文件与存储", "material_symbols/folder", (
            ("media", "文件与存储"),
        )),
        ("developer", "开发者", "material_symbols/tune", (
            ("advanced", "开发者选项"),
        )),
    )

    _SETTINGS_DEMO_SECONDARY_HEADINGS = {
        "profile": ("账户中心", "账户资料、授权与余额。"),
        "security": ("安全策略", "查看助手执行敏感操作前的授权边界。"),
        "devices": ("已授权设备", "查看当前可以访问此工作区的设备。"),
        "home": ("启动与定制", "让启动方式和个人习惯保持一致。"),
        "appearance": ("外观与布局", "通过小型预览比较主题、留白与控件形态。"),
        "interaction": ("交互与提醒", "选择助手的出现方式和任务提醒。"),
        "audio": ("声音与播报", "分别管理界面音效、任务提示和角色声音。"),
        "welcome": ("欢迎页", "为进入 Studio 选择一张欢迎画面。"),
        "effects": ("动效与资源", "控制界面动画和预览资源，不影响生成质量。"),
        "preferences": ("使用偏好", "让启动方式和个人习惯保持一致。"),
        "generation": ("模型与服务", "统一管理模型选择、服务来源与默认路由。"),
        "agent": ("Agent", "调整对话行为、工具使用和网页访问。"),
        "recognition": ("智能识别", "管理识别模型与主动发现，不混入生成参数。"),
        "tools": ("放置与散布", "设置精确吸附与画笔轮廓。"),
        "network": ("网络与连接", "代理、消息通知和本地工具连接。"),
        "safety": ("安全与隐私", "明确助手的权限、生成预算和数据分享范围。"),
        "media": ("文件与存储", "管理输出位置和参考素材显示。"),
        "advanced": ("开发者选项", "按界面、诊断和服务环境分组的低频选项。"),
        # Legacy aliases remain so old gallery screenshots and static checks
        # continue to open the same focused component examples.
        "theme": ("主题", "选择一种视觉语言而不离开设置界面。"),
        "layout": ("外观与布局", "通过小型预览比较主题、留白与控件形态。"),
        "models": ("内置模型", "选择内置模型及其独立的思考等级默认值。"),
        "defaults": ("生成默认值", "设置新请求的起始模型与响应深度。"),
        "conversation": ("对话行为", "控制 Agent 的陪伴感和播报方式。"),
        "reasoning": ("思考等级", "设置 AGENT模式默认使用的思考等级。"),
    }

    _SETTINGS_DEMO_CHOICES = {
        "security": (
            ("STANDARD", "标准", "使用常规确认流程保护账户操作。"),
            ("STRICT", "严格", "每次敏感操作前都请求确认。"),
            ("CUSTOM", "自定义", "在完整设置页面中选择单独的授权规则。"),
        ),
        "theme": (
            ("MIDNIGHT", "深夜", "深石墨表面与冷色蓝色强调。"),
            ("CHILI", "赤焰", "更有表现力的暖色对比。"),
            ("MIST", "雾灰", "适合长时间工作的安静中性色。"),
        ),
        "density": (
            ("COMPACT", "紧凑", "一次显示更多控件。"),
            ("STANDARD", "标准", "扫描效率与留白的平衡。"),
            ("COMFORTABLE", "舒适", "更大的行高和呼吸空间。"),
        ),
        "corners": (
            ("SQUARE", "直角", "清晰利落的技术工作区轮廓。"),
            ("SOFT", "柔和", "各层表面使用细腻的连续圆角。"),
            ("ROUND", "圆润", "更友好、可见的圆角处理。"),
        ),
        "reason_style": (
            ("ENERGY", "能量条", "用连续能量条表达思考进度。"),
            ("LED", "LED 模块", "用离散灯格表达当前思考状态。"),
        ),
        "presence": (
            ("QUIET", "安静", "需要时再显示助手，不打扰当前工作。"),
            ("STANDARD", "标准", "提供有用上下文，但不抢占注意力。"),
            ("EXPRESSIVE", "鲜明", "让助手的存在感更加明显。"),
        ),
        "narration": (
            ("OFF", "关闭", "不播报状态更新。"),
            ("STATUS", 'Status', "只播报关键进度变化。"),
            ("DIALOG", "对话", "需要时播报对话式更新。"),
            ("IMMERSIVE", "沉浸", "更完整的语音播报体验。"),
        ),
        "thinking": (
            ("STANDARD", "标准", "平衡响应速度与思考深度。"),
            ("BALANCED", "平衡", "为复杂任务保留更多思考时间。"),
            ("HIGH", "高", "使用此模型可用的最高思考深度。"),
        ),
    }

    _SETTINGS_DEMO_PAGE_ROWS = {
        "home": (
            ("启动时显示欢迎页", "本次 Blender 会话首次打开 Studio 时显示。", "toggle", "studio_show_start_page_on_startup"),
            ("个性化定制", "一起调整主题、声音和舒适度。", "action", "open_customization"),
        ),
        "appearance": (
            ("界面大小", "文字与控件同步缩放。", "dropdown", "ui_scale_mode", (("AUTO", "自动适配"), ("CUSTOM", "自定义"))),
            ("画板导航", "在工作区中显示快速导航。", "toggle", "show_board_navigation"),
            ("圆角平滑度", "调整控件轮廓的连续程度。", "range", "corner_smoothing"),
        ),
        "effects": (
            ("动效等级", "比较静态、短过渡和丰富效果的呈现。", "choice", "ui_effects_profile", "effects"),
            ("减少动效", "用清晰静态状态替代装饰性动画。", "toggle", "ui_reduce_motion"),
            ("减少活动提示动效", "保持任务状态清晰而安静。", "toggle", "activity_island_reduce_motion"),
        ),
        "interaction": (
            ("助手出现方式", "调整可见程度，不改变助手能力。", "choice", "assistant_presence", "presence"),
            ("操作呈现", "两种布局提供相同的操作。", "choice", "card_presentation", "cards"),
            ("新邮件提醒", "关闭后仍保留未读标记。", "toggle", "inbox_notifications"),
        ),
        "audio": (
            ("静音自动反馈", "手动播放媒体有独立控制。", "toggle", "feedback_muted"),
            ("界面音效", "控制按钮和状态反馈声音。", "toggle", "sound_enabled"),
            ("音效音量", "调整界面与任务提示的音量。", "range", "sound_volume"),
        ),
        "welcome": (
            ("画面来源", "自定义媒体保存在当前 Blender 配置中。", "choice", "welcome_page_media_source", "segments"),
            ("选择欢迎图片", "替换登录前的欢迎页画面。", "action", "welcome_page_choose_image"),
        ),
        "preferences": (
            ("启动时显示欢迎页", "本次会话首次打开 Studio 时显示。", "toggle", "studio_show_start_page_on_startup"),
            ("外观与布局", "打开外观页面继续调整。", "link", "preferences_appearance"),
            ("声音与播报", "打开声音页面继续调整。", "link", "preferences_audio"),
        ),
        "generation": (
            ("默认对话模型", "供新对话、提示词优化和训练辅助使用。", "model", "text_model", (("sample-a", "示例对话模型 A"), ("sample-b", "示例对话模型 B"))),
            ("AGENT 对话默认思考", "先选模型，再为该模型保存初始档位。", "choice", "genesis_default_reasoning", "thinking_lower"),
            ("默认视觉模型", "供识别、OCR 和图像分析使用。", "model", "vision_model", (("shared", "跟随共享视觉模型"), ("sample-vision", "示例视觉模型 A"))),
        ),
        "agent": (
            ("任务中的新消息", "选择等待本轮完成，或在下个工具边界引导。", "dropdown", "agent_append_behavior", (("followup", "完成后跟进"), ("steer", "下个边界引导"))),
            ("启用网页工具", "允许 Agent 使用网页搜索与读取。", "toggle", "web_enabled"),
            ("最大工具轮数", "控制一次任务最多运行的工具回合。", "range", "max_tool_rounds"),
        ),
        "recognition": (
            ("识别模型", "选择共享视觉模型或已有自定义模型。", "model", "focus_engine", (("shared", "跟随共享视觉模型"), ("custom", "选择已有视觉模型"))),
            ("识别深度", "在快速识别和高质量识别之间取舍。", "choice", "focus_reasoning", "thinking_lower"),
            ("识别结果自动加入对话", "手动取样和自动发现共用；关闭后只标在物体上。", "toggle", "focus_auto_insert"),
        ),
        "tools": (
            ("操纵器不透明度", "调整放置操纵器的可见程度。", "range", "bas_place_tool_gizmo_alpha"),
            ("常规吸附角度", "旋转吸附的角度间隔。", "range", "bas_pt_event_normal_adsorption_angle"),
            ("接管全部放置事件", "允许放置操纵器处理相关的指针事件。", "toggle", "bas_place_tool_use_event_handle_all"),
        ),
        "network": (
            ("使用代理", "为 InfHeartOS 的网络请求使用代理。", "toggle", "proxy_enabled"),
            ("代理地址", "HTTP 或 HTTPS 地址，例如 http://127.0.0.1:7890。", "text", "proxy_url"),
            ("通知服务", "选择接收通知的平台。", "dropdown", "webhook_provider", (("feishu", "飞书"), ("wecom", "企业微信"), ("dingtalk", "钉钉"))),
        ),
        "safety": (
            ("权限策略", "选择助手执行操作前需要的授权范围。", "dropdown", "security_profile", (("guarded", "谨慎"), ("balanced", "平衡"), ("trusted_project", "可信项目"))),
            ("自动批准预算内生成", "仅当所有配置的预算检查通过时允许请求。", "toggle", "auto_approve_generation"),
            ("允许自动上传参考图", "允许符合预算规则的生成上传本地参考图片。", "toggle", "allow_reference_uploads"),
        ),
        "media": (
            ("缩略图适配", "比较完整显示、裁切填充和拉伸的区别。", "choice", "reference_thumbnail_display_mode", "segments"),
            ("缩略图大小", "图像、视频与模型参考素材的缩略图尺寸。", "range", "reference_asset_cell_size"),
            ("显示素材名称", "在参考缩略图下方显示名称。", "toggle", "show_reference_asset_names"),
        ),
        "advanced": (
            ("主题编辑器", "在视口中编辑当前主题。", "toggle", "show_theme_editor"),
            ("组件样式画廊", "在视口中查看主题和组件样式。", "toggle", "show_component_style_gallery"),
            ("实验性功能", "启用可能不稳定的功能；正式插件启用后需重启。", "toggle", "enable_experimental_features"),
        ),
    }

    @staticmethod
    def _settings_demo_text(
        dl: imgui.DrawList,
        position: tuple[float, float],
        text: str,
        color: tuple[float, float, float, float],
        *,
        size: float | None = None,
    ) -> None:
        """Draw a label without changing the gallery's global font scope."""
        if size is None:
            # Gallery content is deliberately denser than the surrounding
            # component catalogue.  The sample itself pushes an 11px base
            # font, but keeping this fallback bounded also protects callers
            # that reuse the helper outside that scope.
            size = min(14.0, max(10.0, float(imgui.get_font_size())))
        if size is not None and abs(float(size) - float(imgui.get_font_size())) > 0.25:
            dl.add_text(
                imgui.get_font(), float(size), position,
                imgui.get_color_u32(color), text,
            )
            return
        dl.add_text(position, imgui.get_color_u32(color), text)

    @staticmethod
    def _settings_demo_fit_text(text: str, width: float, suffix: str = "…") -> str:
        """Fit one-line helper copy without letting it enter the control."""
        value = str(text or "")
        if width <= 1.0 or not value:
            return value
        if float(imgui.calc_text_size(value)[0]) <= width:
            return value
        tail = suffix if float(imgui.calc_text_size(suffix)[0]) < width else ""
        result = ""
        for char in value:
            candidate = result + char + tail
            if float(imgui.calc_text_size(candidate)[0]) > width:
                break
            result += char
        return result + tail

    def _draw_settings_demo_nav_item(
        self,
        origin: tuple[float, float],
        width: float,
        key: str,
        label: str,
        icon: str | None,
        selected: bool,
        *,
        primary: bool,
        dense: bool = False,
    ) -> bool:
        """Paint one settings navigation row with explicit hierarchy spacing."""
        theme = get_theme()
        height = (36.0 if primary else 30.0) if dense else (48.0 if primary else 42.0)
        x, y = origin
        clicked = CustomWidgets.invisible_button(
            f"##gallery_settings_{'primary' if primary else 'secondary'}_{key}",
            (width, height),
            sound_key="switch",
            flags=imgui.ButtonFlags.ENABLE_NAV,
        )
        pmin, pmax = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        hovered = imgui.is_item_hovered()
        palette = theme.palette
        # Primary selection keeps the theme accent. Secondary selection is
        # intentionally neutral, while selected text remains white in both
        # levels so the active hierarchy reads immediately.
        selected_fill = palette.accent if primary else palette.surface_hovered
        draw_settings_selection(
            imgui.get_window_draw_list(), pmin, pmax,
            selected=selected, hovered=hovered, radius=8.0,
            inset=2.0, inner_radius=6.0, thickness=1.0,
            background=palette.surface, accent=selected_fill,
            hover=palette.surface_hovered,
        )
        selected_label = theme.controls.buttons.selected.label.normal
        foreground = selected_label if selected else palette.text_muted
        dl = imgui.get_window_draw_list()
        icon_size = 22.0 if primary else 18.0
        left = pmin[0] + (16.0 if primary else 34.0)
        if icon:
            draw_centered_icon(
                dl, (left, pmin[1]), (left + icon_size, pmax[1]),
                icon, (icon_size, icon_size), foreground,
            )
            left += icon_size + (12.0 if primary else 8.0)
        self._settings_demo_text(
            dl,
            (left, pmin[1] + (height - imgui.get_font_size()) * 0.5),
            label,
            foreground,
        )
        return bool(clicked)

    def _draw_settings_demo_row_surface(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        label: str,
        description: str,
    ) -> None:
        theme = get_theme()
        dl = imgui.get_window_draw_list()
        # The reference uses flat preference rows with a shared divider. Keep
        # cards for the account hero and graphical choices, but let ordinary
        # settings breathe on the shell background like macOS Preferences.
        dl.add_line(
            (x, y + height), (x + width, y + height),
            imgui.get_color_u32(theme.palette.divider), 1.0,
        )
        # Desktop rows reserve the right-hand 196px for the graphical
        # control.  Keep explanatory copy inside the remaining label column;
        # on narrow rows the control is stacked below, so the full width is
        # available again.
        label_width = max(120.0, width - (218.0 if width >= 520.0 else 8.0))
        self._settings_demo_text(
            dl, (x + 2.0, y + 13.0),
            self._settings_demo_fit_text(label, label_width), theme.palette.text,
        )
        if self._settings_demo_detail_mode and description:
            self._settings_demo_text(
                dl, (x + 2.0, y + 35.0),
                self._settings_demo_fit_text(description, label_width), theme.palette.text_muted,
                size=max(10.0, imgui.get_font_size() * 0.82),
            )

    def _draw_settings_demo_switch(
        self,
        ident: str,
        position: tuple[float, float],
        value: bool,
        *,
        width: float = 78.0,
        height: float = 32.0,
        on_label: str = "开",
        off_label: str = "关",
    ) -> tuple[bool, bool]:
        """Draw the reusable macOS-like switch used by the settings sample.

        ``Toggle`` in the legacy control set is a checkbox and changes its
        visible label with the value.  This native sample needs a stable hit
        target, a full-height 40px control rhythm and a compact graphical
        state, so the gallery owns this small switch primitive instead.
        """
        x, y = position
        clicked = CustomWidgets.invisible_button(
            ident, (max(42.0, float(width)), max(28.0, float(height))),
            sound_key="switch", flags=imgui.ButtonFlags.ENABLE_NAV,
        )
        hovered = imgui.is_item_hovered()
        current = bool(value)
        if clicked:
            current = not current
        theme = get_theme()
        palette = theme.palette
        dl = imgui.get_window_draw_list()
        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        track = palette.accent if current else palette.surface_hovered
        if hovered and not current:
            track = palette.border
        draw_settings_surface(
            dl, lo, hi, radius=(hi[1] - lo[1]) * 0.5,
            fill=track, edge=palette.border, thickness=1.0, target="controls",
        )
        inset = max(3.0, (hi[1] - lo[1]) * 0.14)
        knob_radius = max(5.0, (hi[1] - lo[1]) * 0.5 - inset)
        knob_x = hi[0] - inset - knob_radius if current else lo[0] + inset + knob_radius
        dl.add_circle_filled(
            (knob_x, (lo[1] + hi[1]) * 0.5), knob_radius,
            imgui.get_color_u32(palette.text),
        )
        label = on_label if current else off_label
        label_width = float(imgui.calc_text_size(label)[0])
        text_x = lo[0] + 10.0 if not current else hi[0] - label_width - 10.0
        self._settings_demo_text(
            dl, (text_x, lo[1] + (hi[1] - lo[1] - imgui.get_font_size()) * 0.5),
            label, palette.text_muted if not current else palette.text,
            size=10.0,
        )
        return bool(clicked), current

    @staticmethod
    def _draw_settings_demo_icon(
        dl: imgui.DrawList,
        position: tuple[float, float],
        size: float,
        icon: str,
        tint,
    ) -> None:
        draw_centered_icon(
            dl,
            (position[0], position[1]),
            (position[0] + size, position[1] + size),
            icon,
            (size * 0.72, size * 0.72),
            tint,
        )

    def _draw_settings_demo_banner(
        self,
        origin: tuple[float, float],
        width: float,
        height: float,
    ) -> None:
        """Draw the dark CONFIG banner from the approved settings preview."""
        theme = get_theme()
        palette = theme.palette
        dl = imgui.get_window_draw_list()
        x, y = origin
        draw_settings_surface(
            dl, (x, y), (x + width, y + height), radius=14.0,
            fill=palette.surface_raised, edge=palette.border,
            thickness=1.0, target="surfaces",
        )
        pill_left, pill_top = x + 16.0, y + 11.0
        pill_right = x + width - 70.0
        pill_bottom = y + height - 11.0
        draw_settings_surface(
            dl, (pill_left, pill_top), (pill_right, pill_bottom), radius=24.0,
            fill=palette.surface, edge=palette.text_muted,
            thickness=1.0, target="surfaces",
        )
        gear_left = pill_left + 4.0
        gear_size = max(28.0, pill_bottom - pill_top - 8.0)
        draw_settings_surface(
            dl, (gear_left, pill_top + 4.0),
            (gear_left + gear_size, pill_bottom - 4.0),
            radius=gear_size * 0.5, fill=palette.bg_base,
            edge=palette.text_muted, thickness=1.0, target="surfaces",
        )
        self._draw_settings_demo_icon(
            dl, (gear_left, pill_top + 4.0), gear_size,
            "illustrations/headers/settings", palette.text_muted,
        )
        self._settings_demo_text(
            dl, (gear_left + gear_size + 13.0, pill_top + 13.0),
            "设置", palette.text, size=18.0,
        )
        self._settings_demo_text(
            dl, (gear_left + gear_size + 82.0, pill_top + 16.0),
            "CONFIG", palette.text_muted, size=10.0,
        )
        # A sparse geometric texture gives the title pill the same game-like
        # identity without introducing a new bitmap asset.
        pattern_left = max(gear_left + gear_size + 160.0, pill_right - 220.0)
        for index in range(14):
            px = pattern_left + (index % 7) * 25.0
            py = pill_top + 14.0 + (index // 7) * 14.0
            dl.add_rect(
                (px, py), (px + 6.0, py + 6.0),
                imgui.get_color_u32((*palette.text_muted[:3], 0.35)),
                rounding=2.0, thickness=1.0,
            )
        mute_left = x + width - 52.0
        mute_size = 38.0
        imgui.set_cursor_screen_pos((mute_left, y + 16.0))
        mute_clicked = CustomWidgets.invisible_button(
            "##gallery_settings_mute", (mute_size, mute_size),
            sound_key="switch", flags=imgui.ButtonFlags.ENABLE_NAV,
        )
        if mute_clicked:
            self._settings_demo_muted = not self._settings_demo_muted
        mute_fill = palette.danger if self._settings_demo_muted else palette.surface
        draw_settings_surface(
            dl, (mute_left, y + 16.0), (mute_left + mute_size, y + 16.0 + mute_size),
            radius=mute_size * 0.5, fill=mute_fill, edge=palette.text_muted,
            thickness=1.0, target="surfaces",
        )
        self._draw_settings_demo_icon(
            dl, (mute_left, y + 16.0), mute_size,
            "material_symbols/campaign", palette.text,
        )
        if self._settings_demo_muted:
            dl.add_line(
                (mute_left + 10.0, y + 24.0), (mute_left + 28.0, y + 42.0),
                imgui.get_color_u32(palette.text), 2.0,
            )

    def _draw_settings_demo_search(
        self,
        origin: tuple[float, float],
        width: float,
    ) -> None:
        """Render a real local search field in the gallery sidebar."""
        theme = get_theme()
        x, y = origin
        dl = imgui.get_window_draw_list()
        draw_settings_surface(
            dl, (x, y), (x + width, y + 34.0), radius=7.0,
            fill=theme.palette.bg_base, edge=theme.palette.border,
            thickness=1.0, target="controls",
        )
        self._draw_settings_demo_icon(
            dl, (x + 7.0, y + 4.0), 25.0,
            "material_symbols/search", theme.palette.text_muted,
        )
        imgui.set_cursor_screen_pos((x + 32.0, y + 1.0))
        imgui.set_next_item_width(max(24.0, width - 36.0))
        changed, value = imgui.input_text_with_hint(
            "##gallery_settings_search", "Search settings", self._settings_demo_search,
        )
        if changed:
            self._settings_demo_search = value
            query = value.strip().casefold()
            if query:
                # Search is intentionally local to the gallery.  The first
                # matching page becomes active so typing is immediately
                # useful even before a separate result list is opened.
                for primary, primary_label, _icon, secondary in self._SETTINGS_DEMO_NAV:
                    if query in f"{primary} {primary_label}".casefold():
                        self._settings_demo_primary = primary
                        self._settings_demo_secondary = secondary[0][0]
                        break
                    match = next(
                        ((key, label) for key, label in secondary
                         if query in f"{key} {label}".casefold()),
                        None,
                    )
                    if match is not None:
                        self._settings_demo_primary = primary
                        self._settings_demo_secondary = match[0]
                        break
            else:
                default_primary, _label, _icon, default_secondary = self._SETTINGS_DEMO_NAV[0]
                self._settings_demo_primary = default_primary
                self._settings_demo_secondary = default_secondary[0][0]
        imgui.set_cursor_screen_pos((x, y + 34.0))

    def _draw_settings_demo_topbar(
        self,
        origin: tuple[float, float],
        width: float,
    ) -> None:
        """Draw breadcrumb and the top-level Detailed mode control."""
        theme = get_theme()
        palette = theme.palette
        dl = imgui.get_window_draw_list()
        x, y = origin
        dl.add_line(
            (x, y + 62.0), (x + width, y + 62.0),
            imgui.get_color_u32(palette.divider), 1.0,
        )
        secondary = self._settings_demo_secondary
        title = self._SETTINGS_DEMO_SECONDARY_HEADINGS.get(
            secondary, ("Account Center", ""),
        )[0]
        self._settings_demo_text(dl, (x + 26.0, y + 23.0), "设置", palette.text_muted, size=11.0)
        self._draw_settings_demo_icon(
            dl, (x + 78.0, y + 17.0), 20.0,
            "material_symbols/expand_more", palette.text_muted,
        )
        self._settings_demo_text(dl, (x + 104.0, y + 23.0), title, palette.text, size=12.0)
        switch_width = 94.0 if width >= 420.0 else 78.0
        imgui.set_cursor_screen_pos((x + width - switch_width - 20.0, y + 15.0))
        changed, value = self._draw_settings_demo_switch(
            "##gallery_settings_detail_switch", imgui.get_cursor_screen_pos(),
            self._settings_demo_detail_mode, width=switch_width, height=34.0,
            on_label="详细模式", off_label="简洁",
        )
        if changed:
            self._settings_demo_detail_mode = value
        imgui.set_cursor_screen_pos((x, y + 63.0))

    def _draw_settings_demo_choice_row(
        self,
        x: float,
        y: float,
        width: float,
        label: str,
        description: str,
        control_id: str,
        current: str,
        choices: tuple[tuple[str, str, str], ...],
        *,
        preview: str = "segments",
        height: float | None = None,
    ) -> tuple[bool, str]:
        # The design keeps labels and controls side by side on desktop, but
        # stacks them once the content column gets narrow. The gallery can be
        # resized independently of the Blender window, so this breakpoint is
        # based on the sample's actual content width rather than its window.
        stacked = width < 520.0
        control_width = max(170.0, width - 24.0) if stacked else max(170.0, width - 212.0)
        layout_height = settings_choice_height(choices, control_width, preview=preview)
        row_height = max(
            float(height or 0.0),
            (70.0 if stacked else 24.0) + layout_height,
        )
        self._settings_demo_last_choice_height = row_height
        self._draw_settings_demo_row_surface(x, y, width, row_height, label, description)
        control_x = x + 12.0 if stacked else x + 196.0
        control_y = y + 58.0 if stacked else y + 12.0
        imgui.set_cursor_screen_pos((control_x, control_y))
        changed, value = draw_settings_choices(
            control_id, current, choices, control_width, preview=preview,
        )
        imgui.set_cursor_screen_pos((x, y + row_height))
        return changed, value

    def _draw_settings_demo_model_picker_row(
        self,
        x: float,
        y: float,
        width: float,
        label: str,
        description: str,
        control_id: str,
        current: str,
        options: tuple[tuple[str, str], ...],
    ) -> tuple[bool, str]:
        """Draw the model picker from the settings preview as a native popup.

        The model list is intentionally a gallery-only fixture.  It uses the
        real ImGui popup lifecycle, so it demonstrates the same trigger,
        selected state, hover treatment and outside-click dismissal as the
        production picker without touching account or provider state.
        """
        stacked = width < 520.0
        height = 126.0 if stacked else 78.0
        self._draw_settings_demo_row_surface(x, y, width, height, label, description)
        control_x = x + 12.0 if stacked else x + 196.0
        control_y = y + 60.0 if stacked else y + 19.0
        control_width = max(170.0, width - 24.0) if stacked else max(170.0, width - 212.0)
        popup_id = f"{control_id}##model_popup"
        imgui.set_cursor_screen_pos((control_x, control_y))
        clicked = CustomWidgets.invisible_button(
            control_id, (control_width, 38.0),
            sound_key="switch", flags=imgui.ButtonFlags.ENABLE_NAV,
        )
        trigger_min, trigger_max = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        hovered = imgui.is_item_hovered()
        theme = get_theme()
        palette = theme.palette
        draw_settings_surface(
            imgui.get_window_draw_list(), trigger_min, trigger_max,
            radius=theme.radius.control_inner, fill=palette.surface_hovered if hovered else palette.surface,
            edge=palette.accent if hovered else palette.border, thickness=1.0, target="controls",
        )
        current_label = dict(options).get(current, current)
        self._settings_demo_text(
            imgui.get_window_draw_list(), (trigger_min[0] + 12.0, trigger_min[1] + 11.0),
            self._settings_demo_fit_text(current_label, control_width - 42.0), palette.text,
        )
        self._draw_settings_demo_icon(
            imgui.get_window_draw_list(),
            (trigger_max[0] - 28.0, trigger_min[1] + 7.0), 24.0,
            "material_symbols/expand_more", palette.text_muted,
        )
        if clicked:
            imgui.open_popup(popup_id)

        changed = False
        value = current
        if clicked or imgui.is_popup_open(popup_id):
            imgui.set_next_window_size((control_width, 0.0), imgui.Cond.ALWAYS)
            imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (7.0, 7.0))
            imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (4.0, 4.0))
            imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, min(10.0, theme.radius.popup))
            imgui.push_style_color(imgui.Col.POPUP_BG, palette.surface_raised)
            imgui.push_style_color(imgui.Col.BORDER, palette.border)
            imgui.push_style_color(imgui.Col.BUTTON, palette.surface_raised)
            imgui.push_style_color(imgui.Col.BUTTON_HOVERED, palette.surface_hovered)
            imgui.push_style_color(imgui.Col.BUTTON_ACTIVE, palette.surface_hovered)
            try:
                if imgui.begin_popup(popup_id):
                    imgui.push_style_color(imgui.Col.TEXT, palette.text_muted)
                    imgui.text("选择模型 · 离线示例")
                    imgui.pop_style_color()
                    imgui.separator()
                    for option, option_label in options:
                        imgui.push_id(option)
                        selected = option == value
                        option_clicked = imgui.selectable(
                            self._settings_demo_fit_text(option_label, control_width - 34.0),
                            selected, imgui.SelectableFlags.NONE,
                            (max(1.0, control_width - 14.0), 32.0),
                        )[0]
                        option_min, option_max = imgui.get_item_rect_min(), imgui.get_item_rect_max()
                        self._draw_settings_demo_icon(
                            imgui.get_window_draw_list(),
                            (option_max[0] - 23.0, option_min[1] + 3.0), 18.0,
                            "material_symbols/check" if selected else "material_symbols/radio_button_unchecked",
                            palette.accent if selected else palette.text_muted,
                        )
                        if option_clicked:
                            value = option
                            changed = True
                            imgui.close_current_popup()
                        imgui.pop_id()
                    imgui.push_style_color(imgui.Col.TEXT, palette.text_muted)
                    imgui.text_wrapped("未连接服务，仅用于预览选择状态。")
                    imgui.pop_style_color()
                    imgui.end_popup()
            finally:
                imgui.pop_style_color(5)
                imgui.pop_style_var(3)
        imgui.set_cursor_screen_pos((x, y + height))
        return changed, value

    def _draw_settings_demo_dropdown_row(
        self,
        x: float,
        y: float,
        width: float,
        label: str,
        description: str,
        control_id: str,
        current: str,
        options: tuple[tuple[str, str], ...],
    ) -> tuple[bool, str]:
        """Draw the native dropdown row with the same responsive rhythm."""
        stacked = width < 520.0
        height = 118.0 if stacked else 72.0
        self._draw_settings_demo_row_surface(x, y, width, height, label, description)
        control_x = x + 12.0 if stacked else x + 196.0
        control_y = y + 58.0 if stacked else y + 17.0
        control_width = max(170.0, width - 24.0) if stacked else max(170.0, width - 212.0)
        imgui.set_cursor_screen_pos((control_x, control_y))
        changed, value = Dropdown(dropdown_style(), control_id).size(
            control_width, 38.0,
        ).render(
            dict(options).get(current, current), options, current,
        )
        imgui.set_cursor_screen_pos((x, y + height))
        return changed, value

    def _draw_settings_demo_toggle_row(
        self, x: float, y: float, width: float, label: str, description: str,
        value: bool,
    ) -> bool:
        height = 72.0
        self._draw_settings_demo_row_surface(x, y, width, height, label, description)
        switch_width = 88.0 if width >= 260.0 else max(70.0, width - 24.0)
        imgui.set_cursor_screen_pos((x + width - switch_width - 12.0, y + 19.0))
        # Toggle-compatible native switch: unlike the legacy checkbox, this
        # has a stable identifier per row and never changes its hit geometry.
        changed, new_value = self._draw_settings_demo_switch(
            f"##gallery_settings_toggle_{label}", imgui.get_cursor_screen_pos(),
            value, width=switch_width, height=34.0, on_label="开", off_label="关",
        )
        imgui.set_cursor_screen_pos((x, y + height))
        return new_value if changed else value

    def _draw_settings_demo_range_row(
        self, x: float, y: float, width: float, label: str,
        description: str, control_id: str, current: float,
    ) -> float:
        """Render a 40px native drag/slider row for numeric demo values."""
        height = 72.0 if width >= 520.0 else 112.0
        self._draw_settings_demo_row_surface(x, y, width, height, label, description)
        stacked = width < 520.0
        control_x = x + 12.0 if stacked else x + 196.0
        control_y = y + 58.0 if stacked else y + 17.0
        control_width = max(170.0, width - 24.0) if stacked else max(170.0, width - 212.0)
        imgui.set_cursor_screen_pos((control_x, control_y))
        changed, value = Drag(
            drag_style(), control_id,
        ).size(control_width, 38.0).range(0.0, 100.0).text("").render(float(current))
        imgui.set_cursor_screen_pos((x, y + height))
        return float(value) if changed else float(current)

    def _draw_settings_demo_advanced_page(
        self, origin: tuple[float, float], width: float,
    ) -> None:
        """Render low-frequency settings as a native expandable section."""
        x, y = origin
        theme = get_theme()
        palette = theme.palette
        header_height = 56.0
        header_label = "高级选项"
        header_hint = "低频设置按需展开，不打断日常配置。"
        imgui.set_cursor_screen_pos((x, y))
        clicked = CustomWidgets.invisible_button(
            "##gallery_settings_advanced_section", (width, header_height),
            sound_key="switch", flags=imgui.ButtonFlags.ENABLE_NAV,
        )
        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        if clicked:
            self._settings_demo_advanced_expanded = not self._settings_demo_advanced_expanded
        draw_settings_surface(
            imgui.get_window_draw_list(), lo, hi,
            radius=8.0, fill=palette.surface_hovered if imgui.is_item_hovered() else palette.surface,
            edge=palette.border, thickness=1.0, target="surfaces",
        )
        self._draw_settings_demo_icon(
            imgui.get_window_draw_list(), (lo[0] + 14.0, lo[1] + 16.0), 24.0,
            "material_symbols/expand_less" if self._settings_demo_advanced_expanded
            else "material_symbols/expand_more", palette.text_muted,
        )
        self._settings_demo_text(
            imgui.get_window_draw_list(), (lo[0] + 48.0, lo[1] + 11.0),
            header_label, palette.text,
        )
        self._settings_demo_text(
            imgui.get_window_draw_list(), (lo[0] + 48.0, lo[1] + 32.0),
            header_hint, palette.text_muted, size=max(10.0, imgui.get_font_size() * 0.82),
        )
        imgui.set_cursor_screen_pos((x, y + header_height))
        if not self._settings_demo_advanced_expanded:
            return
        y += header_height + 10.0
        for row in self._SETTINGS_DEMO_PAGE_ROWS["advanced"]:
            label, description, _kind, key, *_extra = row
            current = bool(self._settings_demo_values.get(key, False))
            self._settings_demo_values[key] = self._draw_settings_demo_toggle_row(
                x, y, width, label, description, current,
            )
            y += 84.0 if width < 520.0 else 78.0

    def _draw_settings_demo_generic_page(
        self, origin: tuple[float, float], width: float, page: str,
    ) -> None:
        """Draw the compact representative rows for every design page."""
        x, y = origin
        if page == "advanced":
            self._draw_settings_demo_advanced_page(origin, width)
            return
        rows = self._SETTINGS_DEMO_PAGE_ROWS.get(page, ())
        for index, row in enumerate(rows[:4]):
            label, description, kind, key, *extra = row
            if kind == "choice":
                preview = str(extra[0]) if extra else "segments"
                if preview == "thinking_lower":
                    choices = (
                        ("auto", "自动", "跟随当前模型建议。"),
                        ("low", "低", "更快的响应节奏。"),
                        ("medium", "中", "平衡速度与思考深度。"),
                        ("high", "高", "为复杂任务保留更多思考。"),
                    )
                elif preview == "effects":
                    choices = self._SETTINGS_DEMO_CHOICES["thinking"]
                elif preview == "presence":
                    choices = self._SETTINGS_DEMO_CHOICES["presence"]
                elif preview == "cards":
                    choices = (
                        ("CARDS", "操作卡片", "保留完整的操作上下文。"),
                        ("LIST", "紧凑列表", "在较小空间内快速扫描。"),
                    )
                elif preview == "segments":
                    choices = (
                        ("BUILT_IN", "内置", "使用随插件提供的资源。"),
                        ("IMAGE", "本地图片", "从当前配置加载图片。"),
                        ("VIDEO", "本地视频", "保持欢迎页视频静音。"),
                    )
                else:
                    choices = (
                        ("FIT", "适应", "完整显示素材。"),
                        ("FILL", "填充", "裁切填满单元格。"),
                        ("STRETCH", "拉伸", "拉伸到单元格比例。"),
                    )
                current = self._settings_demo_values.get(key, choices[0][0])
                changed, value = self._draw_settings_demo_choice_row(
                    x, y, width, label, description, f"settings_{key}",
                    current, choices, preview=("effects" if preview == "thinking_lower" else preview),
                )
                if changed:
                    self._settings_demo_values[key] = value
                y += max(88.0, self._settings_demo_last_choice_height + 10.0)
            elif kind == "model":
                options = tuple(extra[0]) if extra else (("sample", "示例模型"),)
                current = self._settings_demo_values.get(key, options[0][0])
                changed, value = self._draw_settings_demo_model_picker_row(
                    x, y, width, label, description, f"##gallery_settings_{key}",
                    current, options,
                )
                if changed:
                    self._settings_demo_values[key] = value
                y += 136.0 if width < 520.0 else 90.0
            elif kind == "dropdown":
                options = tuple(extra[0]) if extra else (("sample", "示例值"),)
                current = self._settings_demo_values.get(key, options[0][0])
                changed, value = self._draw_settings_demo_dropdown_row(
                    x, y, width, label, description, f"##gallery_settings_{key}",
                    current, options,
                )
                if changed:
                    self._settings_demo_values[key] = value
                y += 130.0 if width < 520.0 else 84.0
            elif kind == "toggle":
                current = bool(self._settings_demo_values.get(key, False))
                self._settings_demo_values[key] = self._draw_settings_demo_toggle_row(
                    x, y, width, label, description, current,
                )
                y += 84.0 if width < 520.0 else 78.0
            elif kind == "range":
                current = float(self._settings_demo_values.get(key, 50.0))
                self._settings_demo_values[key] = self._draw_settings_demo_range_row(
                    x, y, width, label, description, f"##gallery_settings_{key}", current,
                )
                y += 122.0 if width < 520.0 else 82.0
            elif kind == "text":
                height = 112.0 if width < 520.0 else 72.0
                self._draw_settings_demo_row_surface(x, y, width, height, label, description)
                stacked = width < 520.0
                control_x = x + 12.0 if stacked else x + 196.0
                control_y = y + 58.0 if stacked else y + 17.0
                control_width = max(170.0, width - 24.0) if stacked else max(170.0, width - 212.0)
                imgui.set_cursor_screen_pos((control_x, control_y))
                imgui.set_next_item_width(control_width)
                changed, value = imgui.input_text(
                    f"##gallery_settings_{key}", self._settings_demo_values.get(key, ""),
                )
                if changed:
                    self._settings_demo_values[key] = value
                imgui.set_cursor_screen_pos((x, y + height))
                y += height + 10.0
            else:
                height = 72.0
                self._draw_settings_demo_row_surface(x, y, width, height, label, description)
                control_x = x + 196.0 if width >= 520.0 else x + 12.0
                control_y = y + 17.0 if width >= 520.0 else y + 58.0
                control_width = max(170.0, width - 212.0) if width >= 520.0 else max(170.0, width - 24.0)
                imgui.set_cursor_screen_pos((control_x, control_y))
                CustomWidgets.button(
                    f"{('打开' if kind == 'link' else '打开')}##gallery_settings_action_{key}",
                    (control_width, 38.0),
                )
                imgui.set_cursor_screen_pos((x, y + height))
                y += height + 10.0

    def _draw_settings_demo_appearance_page(
        self, origin: tuple[float, float], width: float,
    ) -> None:
        """Render the complete graphic-first appearance page from the preview.

        The page deliberately composes the reusable choice, switch, dropdown
        and range rows instead of introducing a page-only widget.  This keeps
        the gallery useful as a component reference while still matching the
        approved "外观与布局" information hierarchy.
        """
        x, y = origin

        changed, value = self._draw_settings_demo_choice_row(
            x, y, width, "Studio 主题", "预览配色方向，沿用现有四种主题。",
            "settings_theme", self._settings_demo_theme,
            self._SETTINGS_DEMO_CHOICES["theme"], preview="swatches",
        )
        if changed:
            self._settings_demo_theme = value
        y += max(92.0, self._settings_demo_last_choice_height + 10.0)

        changed, value = self._draw_settings_demo_choice_row(
            x, y, width, "控件圆角", "方形或圆角，直接比较轮廓。",
            "settings_corners", self._settings_demo_corners,
            self._SETTINGS_DEMO_CHOICES["corners"], preview="corners",
        )
        if changed:
            self._settings_demo_corners = value
        y += max(92.0, self._settings_demo_last_choice_height + 10.0)

        changed, value = self._draw_settings_demo_choice_row(
            x, y, width, "思考控件样式", "只改变显示方式，不改变模型思考等级。",
            "settings_reason_style", self._settings_demo_reason_style,
            self._SETTINGS_DEMO_CHOICES["reason_style"], preview="reason_style",
        )
        if changed:
            self._settings_demo_reason_style = value
        y += max(92.0, self._settings_demo_last_choice_height + 10.0)

        changed, value = self._draw_settings_demo_choice_row(
            x, y, width, "设置密度", "保持文字大小，调整控件之间的留白。",
            "settings_density", self._settings_demo_density,
            self._SETTINGS_DEMO_CHOICES["density"], preview="density",
        )
        if changed:
            self._settings_demo_density = value
        y += max(92.0, self._settings_demo_last_choice_height + 10.0)

        changed, value = self._draw_settings_demo_dropdown_row(
            x, y, width, "界面大小", "文字与控件同步缩放。",
            "##gallery_settings_ui_scale_mode",
            self._settings_demo_values.get("ui_scale_mode", "AUTO"),
            (("AUTO", "自动适配"), ("CUSTOM", "自定义")),
        )
        if changed:
            self._settings_demo_values["ui_scale_mode"] = value
        y += 130.0 if width < 520.0 else 84.0

        current_navigation = bool(self._settings_demo_values.get("show_board_navigation", True))
        self._settings_demo_values["show_board_navigation"] = self._draw_settings_demo_toggle_row(
            x, y, width, "画板导航", "在工作区中显示快速导航。", current_navigation,
        )
        y += 84.0 if width < 520.0 else 78.0

        current_smoothing = float(self._settings_demo_values.get("corner_smoothing", 45.0))
        self._settings_demo_values["corner_smoothing"] = self._draw_settings_demo_range_row(
            x, y, width, "圆角平滑度", "调整控件轮廓的连续程度。",
            "##gallery_settings_corner_smoothing", current_smoothing,
        )

    def _draw_settings_demo_content(self, origin: tuple[float, float], width: float, height: float) -> None:
        """Render the selected sample page using only demo state."""
        theme = get_theme()
        x, y = origin
        dl = imgui.get_window_draw_list()
        active = self._settings_demo_primary
        secondary = self._settings_demo_secondary
        # Detailed mode only hides explanatory copy; controls stay usable.
        page_title, page_description = self._SETTINGS_DEMO_SECONDARY_HEADINGS.get(
            secondary, ("设置", "选择一个分类，预览对应的原生控件。"),
        )
        self._settings_demo_text(dl, (x, y), page_title, theme.palette.text, size=22.0)
        if self._settings_demo_detail_mode:
            self._settings_demo_text(dl, (x, y + 30.0), page_description, theme.palette.text_muted)
            y += 58.0
        else:
            y += 34.0

        if active == "account":
            if secondary == "security":
                changed, value = self._draw_settings_demo_choice_row(
                    x, y, width, "安全策略", "选择敏感操作需要的确认程度。",
                    "account_security", self._settings_demo_security,
                    self._SETTINGS_DEMO_CHOICES["security"], preview="effects",
                )
                if changed:
                    self._settings_demo_security = value
                y += max(96.0, self._settings_demo_last_choice_height + 12.0)
                self._draw_settings_demo_row_surface(
                    x, y, width, 72.0, "授权记录", "查看近期账户授权与拒绝记录。",
                )
                return
            if secondary == "devices":
                self._draw_settings_demo_row_surface(
                    x, y, width, 82.0, "MacBook Pro", "Current device  •  Active now",
                )
                y += 94.0
                self._draw_settings_demo_row_surface(
                    x, y, width, 82.0, "Safari on macOS", "Last active  •  Yesterday",
                )
                return
            # The account hero is a reusable native component.  Its buttons
            # intentionally mutate only the gallery fixture, so reviewers can
            # inspect both login states without touching the real account.
            account_height = account_preview_height(width, self._settings_demo_login, 320.0)
            result = draw_account_preview(
                (x, y), width, state=self._settings_demo_login,
                height=account_height, identifier="gallery_account",
                display_name="Sunkan Wei", handle="@sunkan",
            )
            if result.was_clicked("sign_in"):
                self._settings_demo_login = "signed_in"
            elif result.was_clicked("sign_out"):
                self._settings_demo_login = "signed_out"
            return

        if active == "interface":
            if secondary == "layout":
                self._draw_settings_demo_appearance_page((x, y), width)
                return
            if secondary == "appearance":
                # Keep the pre-redesign key usable for callers that opened a
                # saved gallery state before the navigation label was aligned.
                self._draw_settings_demo_appearance_page((x, y), width)
                return
            if secondary == "theme":
                changed, value = self._draw_settings_demo_choice_row(
                    x, y, width, "主题", "通过图形色块预览完整配色。",
                    "settings_theme", self._settings_demo_theme,
                    self._SETTINGS_DEMO_CHOICES["theme"], preview="swatches",
                )
                if changed:
                    self._settings_demo_theme = value
                return
            if secondary not in {"appearance", "theme"}:
                self._draw_settings_demo_generic_page((x, y), width, secondary)
                return

        if active == "creation":
            if secondary == "defaults":
                changed, value = self._draw_settings_demo_model_picker_row(
                    x, y, width, "默认对话模型",
                    "新任务未指定模型时使用。",
                    "##gallery_settings_default_model", self._settings_demo_default_model,
                    (("gpt-5.4", "GPT-5.4"), ("gpt-5.6", "GPT-5.6"), ("local", "Local model")),
                )
                if changed:
                    self._settings_demo_default_model = value
                y += 136.0 if width < 520.0 else 90.0
                current_thinking = self._settings_demo_thinking.get(
                    self._settings_demo_default_model, "STANDARD",
                )
                changed, value = self._draw_settings_demo_choice_row(
                    x, y, width, "默认思考等级", "保持稳定默认值，同时允许模型单独配置。",
                    "settings_default_thinking", current_thinking,
                    self._SETTINGS_DEMO_CHOICES["thinking"], preview="effects",
                )
                if changed:
                    self._settings_demo_thinking[self._settings_demo_default_model] = value
                return

            if secondary not in {"models", "generation"}:
                self._draw_settings_demo_generic_page((x, y), width, secondary)
                return
            changed, value = self._draw_settings_demo_model_picker_row(
                x, y, width, "内置模型",
                "每个模型拥有独立的思考等级默认值。",
                "##gallery_settings_model", self._settings_demo_model,
                (("gpt-5.4", "GPT-5.4"), ("gpt-5.6", "GPT-5.6"), ("local", "Local model")),
            )
            if changed:
                self._settings_demo_model = value
            y += 136.0 if width < 520.0 else 90.0
            current_thinking = self._settings_demo_thinking.get(self._settings_demo_model, "STANDARD")
            changed, value = self._draw_settings_demo_choice_row(
                x, y, width, "思考等级", "每个模型会记住自己的默认值。",
                "settings_thinking", current_thinking,
                self._SETTINGS_DEMO_CHOICES["thinking"], preview="effects",
            )
            if changed:
                self._settings_demo_thinking[self._settings_demo_model] = value
            return

        # Genesis Mode sample: graphical presence/narration choices plus the
        # detailed-mode switch requested for the redesigned settings surface.
        if secondary == "reasoning":
            current_thinking = self._settings_demo_thinking.get(self._settings_demo_model, "STANDARD")
            changed, value = self._draw_settings_demo_choice_row(
                x, y, width, "思考等级", "设置 AGENT模式的默认思考深度。",
                "settings_genesis_thinking", current_thinking,
                self._SETTINGS_DEMO_CHOICES["thinking"], preview="effects",
            )
            if changed:
                self._settings_demo_thinking[self._settings_demo_model] = value
            return

        if secondary not in {"conversation"}:
            self._draw_settings_demo_generic_page((x, y), width, secondary)
            return

        changed, value = self._draw_settings_demo_choice_row(
            x, y, width, "助手存在感", "选择助手在界面中的可见程度。",
            "settings_presence", self._settings_demo_presence,
            self._SETTINGS_DEMO_CHOICES["presence"], preview="presence",
        )
        if changed:
            self._settings_demo_presence = value
        y += max(92.0, self._settings_demo_last_choice_height + 12.0)
        changed, value = self._draw_settings_demo_choice_row(
            x, y, width, "播报方式", "选择进度反馈的语音节奏。",
            "settings_narration", self._settings_demo_narration,
            self._SETTINGS_DEMO_CHOICES["narration"], preview="narration",
        )
        if changed:
            self._settings_demo_narration = value

    def _draw_settings_redesign_demo(self) -> None:
        """Render the approved dark settings composition as a reusable sample."""
        # The surrounding gallery uses a large title font.  Scope the sample
        # to the same compact 13.75px body rhythm as the design preview so
        # labels, controls and CJK copy share a predictable baseline.
        self.app.font_manager.push_h4_font(11.0)
        available_width = max(430.0, imgui.get_content_region_avail()[0])
        sample_width = min(1090.0, available_width)
        sample_height = 820.0
        sample_origin = imgui.get_cursor_screen_pos()
        imgui.begin_group()
        dl = imgui.get_window_draw_list()
        theme = get_theme()
        palette = theme.palette
        shell_min = sample_origin
        shell_max = (sample_origin[0] + sample_width, sample_origin[1] + sample_height)
        draw_settings_surface(
            dl, shell_min, shell_max, radius=theme.radius.window,
            fill=palette.bg_base, edge=palette.border,
            thickness=1.0, target="surfaces",
        )
        banner_height = 72.0 if sample_width > 690.0 else 58.0
        self._draw_settings_demo_banner(
            sample_origin, sample_width, banner_height,
        )
        body_y = sample_origin[1] + banner_height
        body_height = sample_height - banner_height
        if sample_width <= 690.0:
            nav_width = 154.0
        elif sample_width <= 860.0:
            nav_width = 183.0
        else:
            nav_width = 218.0
        nav_x, nav_y = sample_origin[0], body_y
        nav_bottom = nav_y + 16.0
        draw_settings_surface(
            dl, (nav_x, body_y), (nav_x + nav_width, sample_origin[1] + sample_height),
            radius=0.0, fill=palette.surface_raised, edge=palette.divider,
            thickness=1.0, target="surfaces",
        )
        brand_x = nav_x + (16.0 if nav_width >= 183.0 else 10.0)
        self._draw_settings_demo_icon(
            dl, (brand_x, nav_bottom + 1.0), 24.0,
            "illustrations/headers/settings", palette.accent,
        )
        self._settings_demo_text(
            dl, (brand_x + 33.0, nav_bottom + 6.0), "InfHeartOS",
            palette.text, size=13.0,
        )
        nav_bottom += 36.0
        self._draw_settings_demo_search(
            (nav_x + (11.0 if nav_width >= 183.0 else 8.0), nav_bottom),
            nav_width - (22.0 if nav_width >= 183.0 else 16.0),
        )
        nav_bottom += 50.0
        dense_nav = False
        for primary, _label, _icon, secondary in self._SETTINGS_DEMO_NAV:
            if self._settings_demo_primary == primary and len(secondary) >= 4:
                dense_nav = True
                break
        for primary, label, icon, secondary in self._SETTINGS_DEMO_NAV:
            imgui.set_cursor_screen_pos((nav_x, nav_bottom))
            if self._draw_settings_demo_nav_item(
                (nav_x, nav_bottom), nav_width, primary, label, icon,
                self._settings_demo_primary == primary, primary=True, dense=dense_nav,
            ):
                self._settings_demo_primary = primary
                self._settings_demo_secondary = secondary[0][0]
            nav_bottom += (36.0 if dense_nav else 48.0) + (6.0 if dense_nav else 10.0)
            if self._settings_demo_primary == primary:
                nav_bottom += 6.0 if dense_nav else 10.0
                for secondary_key, secondary_label in secondary:
                    imgui.set_cursor_screen_pos((nav_x, nav_bottom))
                    if self._draw_settings_demo_nav_item(
                        (nav_x, nav_bottom), nav_width, secondary_key, secondary_label, None,
                        self._settings_demo_secondary == secondary_key, primary=False, dense=dense_nav,
                    ):
                        self._settings_demo_secondary = secondary_key
                    nav_bottom += (30.0 if dense_nav else 42.0) + (3.0 if dense_nav else 5.0)
                nav_bottom += 8.0 if dense_nav else 12.0

        content_x = nav_x + nav_width
        content_width = max(260.0, sample_width - nav_width)
        draw_settings_surface(
            dl, (content_x, body_y), (sample_origin[0] + sample_width, sample_origin[1] + sample_height),
            radius=0.0, fill=palette.bg_base, edge=palette.divider,
            thickness=1.0, target="surfaces",
        )
        self._draw_settings_demo_topbar((content_x, body_y), content_width)
        content_origin = (content_x + (27.0 if content_width >= 500.0 else 16.0), body_y + 86.0)
        content_inner_width = max(220.0, content_width - (54.0 if content_width >= 500.0 else 32.0))
        imgui.set_cursor_screen_pos(content_origin)
        self._draw_settings_demo_content(content_origin, content_inner_width, body_height - 100.0)
        footer_y = sample_origin[1] + sample_height - 34.0
        dl.add_line(
            (content_x + 16.0, footer_y), (sample_origin[0] + sample_width - 16.0, footer_y),
            imgui.get_color_u32(palette.divider), 1.0,
        )
        self._settings_demo_text(
            dl, (content_x + 27.0, footer_y + 12.0), "InfHeartOS 设置  •  演示数据",
            palette.text_muted, size=10.0,
        )
        imgui.set_cursor_screen_pos((sample_origin[0], sample_origin[1] + sample_height))
        imgui.dummy((sample_width, 1.0))
        imgui.end_group()
        self.app.font_manager.pop_font()

    @staticmethod
    def _section(title: str, height: float, draw: Callable[[], None]) -> None:
        imgui.text(title)
        content_start_y = imgui.get_cursor_pos_y()
        draw()
        # Preserve each sample's original vertical allocation without putting
        # it inside a visible card. Several legacy widgets draw at a dynamic
        # height, so this prevents later sections from jumping frame to frame.
        used_height = imgui.get_cursor_pos_y() - content_start_y
        remaining_height = max(0.0, height - used_height)
        if remaining_height:
            imgui.dummy((1.0, remaining_height))
        imgui.dummy((1.0, 12.0))
        imgui.separator()
        imgui.dummy((1.0, 12.0))

    def _draw_box_and_frame(self) -> None:
        theme = get_theme()
        imgui.text("Box section container")
        frame = Frame(
            BoxStyle(theme.radius.control, fill=theme.palette.surface,
                     strokes=stroke_layers(theme.controls.buttons.default.stroke)),
            "##gallery_frame",
        ).size(-1, 42)
        frame.push()
        imgui.set_cursor_screen_pos((frame.content_min[0] + 10, frame.content_min[1] + 10))
        imgui.text("Frame content")
        frame.pop()

    def _draw_buttons(self) -> None:
        theme = get_theme()
        roles = (("Default", theme.controls.buttons.default),
                 ("Primary", theme.controls.buttons.primary),
                 ("Secondary", theme.controls.buttons.secondary),
                 ("Ghost", theme.controls.buttons.ghost),
                 ("Selected", theme.controls.buttons.selected),
                 ("Close", theme.controls.buttons.close),
                 ("Help", theme.controls.buttons.help))
        width = max(80.0, (imgui.get_content_region_avail()[0] - 12.0) / 2.0)
        for index, (label, role) in enumerate(roles):
            Button(text_button_style(role.fill, role.label,
                                     rounding=theme.radius.control_inner,
                                     strokes=stroke_layers(role.stroke)),
                   f"##gallery_button_{label}").size(width, 34).render(label)
            if index % 2 == 0 and index != len(roles) - 1:
                imgui.same_line()

    def _draw_icon_buttons(self) -> None:
        theme = get_theme()
        items = (("Default", "common/status/info", theme.controls.buttons.default),
                 ("Primary", "common/status/info", theme.controls.buttons.primary),
                 ("Close", "common/chrome/panel_close", theme.controls.buttons.close))
        for index, (label, icon, role) in enumerate(items):
            imgui.begin_group()
            IconButton(icon_button_style(role.fill, role.label,
                                         rounding=theme.radius.control_inner,
                                         strokes=stroke_layers(role.stroke)),
                       f"##gallery_icon_button_{label}").size(44, 44).render(icon)
            imgui.text(label)
            imgui.end_group()
            if index < len(items) - 1:
                imgui.same_line()

    def _draw_toggle(self) -> None:
        changed, value = Toggle("##gallery_toggle").render(self._toggle_value, "Toggle")
        if changed:
            self._toggle_value = value
        imgui.begin_disabled(True)
        Toggle("##gallery_toggle_disabled").render(False, "Disabled Toggle")
        imgui.end_disabled()

    def _draw_image_cell(self) -> None:
        theme = get_theme()
        ImageCell("##gallery_image_cell").size(150, 110).bar(
            "ImageCell", imgui.get_color_u32(theme.palette.accent)
        ).image_rounding(12.0).bar_rounding(9.0).render(
            self.app, TexturePool.get_tex_id("media/source_add")
        )
        imgui.same_line()
        # Selected variant: the accent border persists without hover.
        ImageCell("##gallery_image_cell_selected").size(150, 110).bar(
            "Selected", imgui.get_color_u32(theme.palette.accent)
        ).image_rounding(12.0).bar_rounding(9.0).selected(True).render(
            self.app, TexturePool.get_tex_id("media/source_add")
        )
        imgui.same_line()
        draw_header_close_button("##gallery_header_close_dismiss", 36.0, theme=theme,
                                 icon=HEADER_CLOSE_DISMISS_ICON)

    def _draw_production_navigation(self) -> None:
        """Use the exact StudioShell navigation style and icon mapping."""
        from ....panels.studio_shell import GENERATION_SIDE_PANELS, SIDE_BUTTON_CONFIG

        shell = self.app.studio_shell
        btn_size = (76.0, 76.0)
        for index, panel in enumerate(GENERATION_SIDE_PANELS):
            config = SIDE_BUTTON_CONFIG[panel]
            selected = panel == self.app.active_panel
            button = IconButton(
                shell._nav_button_style(
                    shell._resolve_nav_fill(panel),
                    selected=selected,
                ),
                f"##gallery_production_nav_{panel.value}",
            )
            button.size(*btn_size).icon_size(40.0 * config.get("icon_scale", 1.0)).sound("switch").render(config["icon"])
            if index < len(GENERATION_SIDE_PANELS) - 1:
                imgui.same_line()
        imgui.text_disabled("StudioShell._draw_nav_button")

    def _draw_production_header(self) -> None:
        """Render the production header against a gallery-only app proxy."""
        from ....panels.generation_panel import _PANEL_HEADER_CONFIG
        from ....panels.types import AIStudioPanelType

        self._generation_header_preview.draw(
            _PANEL_HEADER_CONFIG[AIStudioPanelType.IMAGE_GENERATION]
        )

    def _draw_production_reference_cells(self) -> None:
        """Use the same icons, captions, tool tiles and geometry as image/media descriptors."""
        theme = get_theme()
        # The generator's prompt and reference tools share one tile style.
        tile = tool_tile_style(12.0)
        for index, icon in enumerate(("prompt/camera", "prompt/light", "prompt/reverse", "media/paste")):
            if index:
                imgui.same_line()
            IconButton(tile, f"##gallery_tool_tile_{index}").size(64, 64).icon_size(40, 40).render(icon)
        cells = (
            ("Add", "media/source_add"),
            ("Frame Range", "media/video_frame_range"),
            ("Image Source", "generation/image"),
            ("Video Source", "generation/video"),
        )
        for index, (label, icon) in enumerate(cells):
            fill, ink = reference_bar_colors(theme, add=index == 0)
            ImageCell(f"##gallery_production_cell_{index}").size(88, 88).bar(
                label,
                imgui.get_color_u32(fill),
                ink,
            ).image_rounding(12.0).bar_rounding(9.0).render(
                self.app,
                TexturePool.get_tex_id(icon),
            )
            if index % 2 == 0:
                imgui.same_line()

    def _draw_reference_view_queue(self) -> None:
        theme = get_theme()
        names = ("reference_images", "back_view", "left_view", "right_view")
        labels = ("Front *", "Back (Opt.)", "Left (Opt.)", "Right (Opt.)")
        slots = tuple(
            ReferenceViewSlot(name, _T(label), f"media/reference_view_{view}")
            for name, label, view in zip(names, labels, ("front", "back", "left", "right"))
        )
        primary = theme.controls.buttons.primary

        def draw_cell(slot: ReferenceViewSlot, size: float) -> None:
            icon = "generation/image" if self._reference_view_filled[slot.key] else slot.empty_icon
            result = self._reference_view_cell.size(size, size).bar(
                slot.label, imgui.get_color_u32(primary.fill.normal), primary.label.normal,
            ).image_rounding(asset_cell_rounding(size, theme)).bar_rounding(
                asset_label_rounding(size, theme),
            ).render(self.app, TexturePool.get_tex_id(icon))
            if not self._reference_view_filled[slot.key] and result.hovered:
                preview = TexturePool.get_tex_id("generation/image")
                texture = TexturePool.get_tex(preview)
                if texture is not None:
                    self._reference_view_queue.draw_drop_preview(
                        result.pmin, result.pmax, preview, (texture.width, texture.height), theme.radius.control,
                    )

        with Box(BoxStyle(theme.radius.card, fill=theme.palette.surface), "##GalleryReferenceViewGroup"):
            self.app.font_manager.push_content_font()
            size = max(80.0, max(imgui.calc_text_size(slot.label)[0] for slot in slots) + 18.0)
            self.app.font_manager.pop_font()
            gap = theme.spacing.item_spacing[0]
            self._reference_view_queue.render(
                slots, layout=_calc_asset_grid(imgui.get_content_region_avail()[0], len(slots), gap, size),
                row_gap=gap, draw_cell=draw_cell,
            )

    def _draw_asset_count_badge(self) -> None:
        """History thumbnails: one result (no count), a Tripo multiview set and a large batch."""
        theme = get_theme()
        size = 96.0
        cached = self._count_badge_cache
        if cached is None or cached[0] is not theme:
            cached = (theme, prepare_asset_type_badge("image", size, theme=theme))
            self._count_badge_cache = cached
        badge = cached[1]
        icon = TexturePool.get_tex_id("generation/image")
        gap = theme.spacing.item_spacing[0]
        for column, count in enumerate((1, 4, 12)):
            if column:
                imgui.same_line(0.0, gap)
            imgui.invisible_button(f"##GalleryCountBadge{count}", (size, size))
            pmin, pmax = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            dl = imgui.get_window_draw_list()
            dl.add_rect_filled(pmin, pmax, imgui.get_color_u32(theme.palette.surface), theme.radius.card)
            dl.add_image(icon, (pmin[0] + 24.0, pmin[1] + 24.0), (pmax[0] - 24.0, pmax[1] - 24.0))
            draw_asset_type_badge(dl, self.app, pmin, pmax, "image", size, caption_visible=False, prepared=badge)
            draw_asset_count_badge(dl, pmin, pmax, count, badge)

    def _draw_asset_type_badges(self) -> None:
        """Type badges over light, dark and busy thumbnails, then library cards with and without names."""
        theme, unit = get_theme(), ui_unit(self.app.screen_scale)
        kinds = ("image", "video", "model", "splat", "audio", "group", "text")
        cell, gap = 64.0 * unit, 8.0 * unit
        cached = self._type_badge_cache
        if cached is None or cached[0] is not theme or cached[1] != unit:
            cached = (theme, unit, {kind: prepare_asset_type_badge(kind, cell, theme=theme) for kind in kinds},
                      {kind: prepare_asset_type_badge(kind, 0.0, theme=theme, size=ASSET_CARD_BADGE_SIZE * unit)
                       for kind in kinds})
            self._type_badge_cache = cached
        history, library = cached[2], cached[3]
        dl = imgui.get_window_draw_list()
        origin = imgui.get_cursor_screen_pos()
        light, dark = imgui.get_color_u32((.9, .9, .91, 1)), imgui.get_color_u32((.07, .07, .08, 1))
        busy = tuple(imgui.get_color_u32(color) for color in ((.95, .36, .42, 1), (.27, .72, .96, 1),
                                                             (.98, .82, .28, 1), (.42, .86, .52, 1)))
        for row, fill in enumerate((light, dark, busy)):
            for column, kind in enumerate(kinds):
                lo = (origin[0] + column * (cell + gap), origin[1] + row * (cell + gap))
                hi = (lo[0] + cell, lo[1] + cell)
                if isinstance(fill, tuple):
                    dl.add_rect_filled_multi_color(lo, hi, *fill)
                else:
                    dl.add_rect_filled(lo, hi, fill, theme.radius.card)
                draw_asset_type_badge(dl, self.app, lo, hi, kind, cell, caption_visible=False, prepared=history[kind])
        # Library cards: the badge stays put whether or not the name strip shows.
        x = origin[0] + len(kinds) * (cell + gap) + 16 * unit
        card = (150.0 * unit, 120.0 * unit)
        for index, (kind, name, show_name) in enumerate((("model", "Blue jacket hero.fbx", True),
                                                         ("image", "Product still.png", False),
                                                         ("group", "Desk scene", True))):
            lo = (x + index * (card[0] + gap), origin[1])
            hi = (lo[0] + card[0], lo[1] + card[1])
            dl.add_rect_filled_multi_color(lo, hi, busy[1], busy[3], dark, light)
            draw_asset_card_caption(dl, lo, hi, name, library[kind], show_name=show_name, unit=unit,
                                    text_color=theme.palette.text)
        imgui.dummy((x - origin[0] + 3 * (card[0] + gap), 3 * cell + 2 * gap))

    def _draw_loading_spinners(self) -> None:
        """Background removal being submitted: a dimmed thumbnail and a busy action button."""
        theme = get_theme()
        size = 96.0
        icon = TexturePool.get_tex_id("generation/image")
        imgui.invisible_button("##GalleryLoadingThumb", (size, size))
        pmin, pmax = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        dl = imgui.get_window_draw_list()
        dl.add_rect_filled(pmin, pmax, imgui.get_color_u32(theme.palette.surface), theme.radius.card)
        dl.add_image(icon, (pmin[0] + 24.0, pmin[1] + 24.0), (pmax[0] - 24.0, pmax[1] - 24.0))
        draw_loading_spinner(dl, pmin, pmax, scrim=True, rounding=theme.radius.card, theme=theme)
        imgui.same_line(0.0, theme.spacing.item_spacing[0])
        imgui.begin_disabled(True)
        secondary = theme.controls.buttons.secondary
        Button(text_button_style(secondary.fill, secondary.label, strokes=stroke_layers(secondary.stroke)),
               "##GalleryLoadingButton").size(240, 36).render("Remove Background (4 credits)")
        imgui.end_disabled()
        bmin, bmax = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        side = bmax[1] - bmin[1]
        draw_loading_spinner(dl, (bmax[0] - side, bmin[1]), bmax, theme=theme)

    def _draw_drag(self) -> None:
        changed, value = Drag(drag_style(), "##gallery_drag").size(-1, 36).range(
            0, 100).text("Drag").render(self._drag_value)
        if changed:
            self._drag_value = value

    def _draw_hover_slider(self) -> None:
        theme = get_theme()
        role = theme.controls.buttons.default
        IconButton(icon_button_style(role.fill, role.label, rounding=theme.radius.control_inner,
                                     strokes=stroke_layers(role.stroke)),
                   "##gallery_hover_slider_trigger").size(28, 28).icon_size(20).render(
            "material_symbols/photo_size_select_large")
        trigger_min, trigger_max = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        result = self._hover_slider.render(trigger_min, trigger_max, imgui.is_item_hovered(), HoverSliderSpec(
            value=self._hover_slider_value, minimum=60, maximum=200, label="Reference Image Size",
            hint="Tip: hold Ctrl and drag the middle mouse button up or down over the references, "
                 "or Ctrl + scroll, to resize reference images", reset_value=80))
        if result.changed:
            self._hover_slider_value = result.value
        imgui.same_line()
        imgui.text(f"Hover the icon: {int(self._hover_slider_value)} px")

    def _draw_clear_confirm(self) -> None:
        # The live popover is a root popup; this specimen paints the same body
        # inside a child styled like it.
        theme = get_theme()
        popup = theme.controls.dropdown
        message = _T("Clear all prompt text?")
        size = (CONFIRM_POPOVER_WIDTH, confirm_popover_height(message, CONFIRM_POPOVER_WIDTH))
        imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, theme.radius.popup)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, theme.spacing.window_padding)
        imgui.push_style_var(imgui.StyleVar.CHILD_BORDER_SIZE, popup.popup_stroke.thickness)
        imgui.push_style_color(imgui.Col.CHILD_BG, popup.popup_bg)
        imgui.push_style_color(imgui.Col.BORDER, popup.popup_stroke.outer or theme.palette.border)
        imgui.begin_child("##gallery_clear_confirm", size,
                          imgui.ChildFlags.BORDERS | imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
                          imgui.WindowFlags.NO_SCROLLBAR)
        choice = draw_confirm_popover_body(message, self._clear_confirm_skip, "##gallery_clear_confirm")
        imgui.end_child()
        imgui.pop_style_color(2)
        imgui.pop_style_var(3)
        self._clear_confirm_skip = choice.skip
        if choice.confirmed or choice.cancelled:
            self._clear_confirm_choice = "Confirm" if choice.confirmed else "Cancel"
        if self._clear_confirm_choice:
            imgui.same_line()
            imgui.text(f"Last choice: {self._clear_confirm_choice}")

    def _draw_enum_tile(self) -> None:
        changed, value = EnumTile(enum_tile_style(), "##gallery_enum_tile").size(-1, 42).render(
            (("render", "Render"), ("preview", "Preview"), ("depth", "Depth"),
             ("white", "White Model")), self._enum_value)
        if changed:
            self._enum_value = value

    def _draw_tripo_input_mode(self) -> None:
        items = [("Single", _T("Single image")), ("Multiview", _T("Multiview")), ("Text", _T("Text to 3D"))]
        changed, value = configure_expanded_enum_tile(
            self._tripo_input_tile, fit_labels=tuple(label for _mode, label in items),
        ).render(items, self._tripo_input_mode)
        if changed:
            self._tripo_input_mode = value

    def _draw_segmented(self) -> None:
        changed, value = SegmentedControl(segmented_control_style(), "##gallery_segmented").size(
            -1, 38).render((("place", "Place"), ("replace", "Replace"), ("copy", "Copy")),
                           self._segment_value)
        if changed:
            self._segment_value = value

    def _draw_theme_chips(self) -> None:
        width = max(170.0, imgui.get_content_region_avail()[0])
        changed, value = draw_compact_swatch_chips(
            "##gallery_theme_chips", self._theme_chips_value,
            tuple(theme_manager.theme_items), width, 46.0)
        if changed:
            self._theme_chips_value = value

    def _draw_dropdown(self) -> None:
        changed, value = Dropdown(dropdown_style(), "##gallery_dropdown").size(-1, 36).render(
            self._dropdown_value.title(), (("render", "Render"), ("preview", "Preview"),
            ("depth", "Depth")), self._dropdown_value)
        if changed:
            self._dropdown_value = value

    def _draw_legacy_buttons(self) -> None:
        CustomWidgets.button("CustomWidgets.button", (-1, 34))
        CustomWidgets.icon_label_button("common/status/info", "CustomWidgets.icon_label_button",
                                        size=(-1, 38))
        CustomWidgets.colored_image_button("##gallery_colored_image_button",
                                           "common/chrome/panel_close", (38, 38))

    def _draw_legacy_combo(self) -> None:
        if CustomWidgets.begin_combo("##gallery_legacy_combo", self._dropdown_value.title()):
            for value in ("render", "preview", "depth"):
                selected = value == self._dropdown_value
                if imgui.selectable(value.title(), selected)[0]:
                    self._dropdown_value = value
                if selected:
                    imgui.set_item_default_focus()
            imgui.end_combo()

    def _draw_legacy_sliders(self) -> None:
        changed, value = CustomWidgets.slider_int("CustomWidgets.slider_int",
                                                  self._legacy_slider_int, 0, 10)
        if changed:
            self._legacy_slider_int = value
        changed, value = CustomWidgets.filled_slider_float(
            "##gallery_filled_slider", self._legacy_slider_value, 0, 100,
            text="CustomWidgets.filled_slider_float")
        if changed:
            self._legacy_slider_value = value

    def _draw_legacy_toggle(self) -> None:
        changed, value = CustomWidgets.bool_toggle("##gallery_bool_toggle",
                                                   self._legacy_toggle_value,
                                                   text="CustomWidgets.bool_toggle")
        if changed:
            self._legacy_toggle_value = value

    def _draw_legacy_color(self) -> None:
        changed, value = CustomWidgets.color_edit_swatch(
            "Component Gallery Color", self._color_value,
            popup_id="##gallery_color_swatch")
        if changed:
            self._color_value = value

    @staticmethod
    def _draw_legacy_progress() -> None:
        CustomWidgets.progress_bar_with_overlay(
            0.62, (imgui.get_content_region_avail()[0], 20), "62%")

    def _draw_update_presentation(self) -> None:
        """Settled frames of every update window state, drawn by the feature's renderers."""
        unit = ui_unit(self.app.screen_scale)
        fonts = UpdateFonts.from_manager(self.app.font_manager)
        colors = update_presentation_colors()
        width = min(imgui.get_content_region_avail()[0], 560 * unit)
        if width <= 0.0:
            return
        dl = imgui.get_window_draw_list()
        x, y = imgui.get_cursor_screen_pos()
        gap = 16 * unit
        reveal = RevealSpec("INFHEARTOS · " + _T("New version ready"), "1.4.0", (
            (_T("Current") + " ", False), ("v1.3.2", True), ("  →  ", False),
            (_T("Latest") + " ", False), ("v1.4.0", True)),
            (UpdateChip(_T("Released {date}").format(date="2026-10-14")),
             UpdateChip(_T("Includes {count} releases").format(count=2)),
             UpdateChip(_T("Package {size} MB").format(size="29.7")),
             UpdateChip(_T("SHA-256 verified"), ok=True)))
        draw_reveal(dl, (x, y), width, reveal, fonts, colors, unit, None)
        y += reveal_height(unit) + gap
        card = VersionCardSpec("InfHeartOS 1.3.2", _T("Update available: {version}").format(version="1.4.0"), False,
                               ((_T("Latest version"), "1.4.0"),
                                (_T("Last checked"), _T("{count} min ago").format(count=3))))
        draw_version_card(dl, (x, y), width, 0.0, card, fonts, colors, unit, 18 * unit)
        y += version_card_height(unit) + gap
        views = self._update_sample_views
        if not views:
            views = (ChangelogView("v1.4.0", "2026-10-14", (_T("Latest"),), (
                ChangelogEntry("Online updates now present new releases inside Studio", "新增"),
                ChangelogEntry("Downloads are verified before installing", "修复"))),
                ChangelogView("v1.3.2", "2026-09-30", (_T("Current version"),), (
                    ChangelogEntry("Faster magic wand selection"),)))
            self._update_sample_views = views
        layout = layout_changelog(views, width, fonts, unit)
        draw_changelog(dl, (x, y), layout, colors)
        y += layout.height + gap
        steps = (UpdateStep(_T("Download"), "download", StepState.ACTIVE),
                 UpdateStep(_T("Verify"), "verified", StepState.PENDING),
                 UpdateStep(_T("Install"), "install", StepState.PENDING))
        progress = ProgressSpec("62%", _T("Downloading InfHeartOS {version}").format(version="1.4.0"),
                                "18.4 / 29.7 MB", steps, .62, _T("Download"), "18.4 / 29.7 MB",
                                _T("Keep using Blender; the update runs in the background"), NoteTone.NORMAL,
                                ((_T("Start downloading updates"), False),))
        draw_progress(dl, (x, y), width, progress, fonts, colors, unit, None)
        y += progress_height(progress, width, fonts, unit) + gap
        half = (width - gap) * .5
        done = ResultSpec(True, _T("Updated to {version}").format(version="1.4.0"),
                          _T("Or restart later; the new version applies the next time Blender starts"))
        failed = ResultSpec(False, _T("The update was not installed"), _T("The installed version was not modified."),
                            (("✓ " + _T("Download"), False),
                             ("✗ " + _T("The downloaded file size does not match the release"), True)))
        draw_result(dl, (x, y), half, done, fonts, colors, unit, None)
        draw_result(dl, (x + half + gap, y), half, failed, fonts, colors, unit, None)
        y += max(result_height(done, half, fonts, unit), result_height(failed, half, fonts, unit))
        imgui.dummy((width, y - imgui.get_cursor_screen_pos()[1]))

    def _draw_download_progress(self) -> None:
        """Settled downloading, installing and failed frames of the local AI component card."""
        unit = ui_unit(self.app.screen_scale)
        colors = update_presentation_colors()
        width = min(imgui.get_content_region_avail()[0], 360 * unit)
        if width <= 0.0:
            return
        dl = imgui.get_window_draw_list()
        x, y = imgui.get_cursor_screen_pos()
        step = download_progress_height(unit) + 14 * unit
        mb = 1024 * 1024
        specs = (
            DownloadProgressSpec(_T("Downloading {item} ({index}/{count})").format(
                item="birefnet_lite.onnx", index=2, count=2),
                format_transfer(118 * mb, 233 * mb, 9.6 * mb), 118 / 233),
            DownloadProgressSpec(_T("Installing the local AI runtime…"), "", None),
            DownloadProgressSpec(_T("Download failed"), "birefnet_lite.onnx failed its integrity check", .4,
                                 DownloadTone.DANGER),
        )
        for index, spec in enumerate(specs):
            draw_download_progress(dl, (x, y + index * step), width, spec, colors, unit, None)
        imgui.dummy((width, step * len(specs)))

    def _draw_slice_grid(self) -> None:
        self._slice_grid_values = self._slice_grid.render(self._slice_grid_values, (2048, 2048), 1.0)

    def _draw_layer_list(self) -> None:
        unit = ui_unit(self.app.screen_scale)
        names = {"text": "Title Text", "stroke": "Brush Stroke", "photo": "Photo"}
        rows: list[LayerRow] = [
            LayerRow("group:g", "Group 1", visible=None, group=True,
                     expanded=not self._layer_collapsed, selected=False, lockable=False, draggable=False),
        ]
        for key in self._layer_order:
            if self._layer_collapsed and key != "photo":
                continue
            rows.append(LayerRow(key, names[key], visible=self._layer_visible[key],
                                 depth=0 if key == "photo" else 1, locked=self._layer_locked[key],
                                 selected=self._layer_selected == key))
        rows.append(LayerRow("__background__", "Background", visible=None,
                             locked=self._layer_locked["__background__"], renamable=False, draggable=False,
                             selected=self._layer_selected == "__background__"))
        event = self._layer_list.render(rows, unit, 5 * 40.0 * unit + 2.0 * unit)
        if event is not None:
            if event.kind == "toggle_visible" and event.key in self._layer_visible:
                self._layer_visible[event.key] = not self._layer_visible[event.key]
            elif event.kind == "toggle_locked" and event.key in self._layer_locked:
                self._layer_locked[event.key] = not self._layer_locked[event.key]
            elif event.kind == "reorder" and event.key in self._layer_order:
                self._layer_order.remove(event.key)
                if event.target in self._layer_order:
                    index = self._layer_order.index(event.target) + (1 if event.below else 0)
                else:
                    index = 0 if event.target == "group:g" else len(self._layer_order)
                self._layer_order.insert(index, event.key)
            elif event.kind == "toggle_expanded":
                self._layer_collapsed = not self._layer_collapsed
            elif event.kind == "select" and not event.key.startswith("group:"):
                self._layer_selected = event.key
        self._layer_list.render_actions((
            LayerAction("mask", material_icon("image_edit_layer_mask"), "Add Layer Mask"),
            LayerAction("new", material_icon("image_edit_layer_new"), "New Layer"),
            LayerAction("delete", material_icon("delete"), "Delete Layer"),
        ), unit)

    def _draw_theme_collections(self) -> None:
        unit = ui_unit(self.app.screen_scale)
        width = imgui.get_content_region_avail()[0]
        draw_theme_cover(ThemeCover("gallery-theme", _T("Theme generation", "ThemeCollection"), _T("Pending", "ThemeCollection")), min(width, 300*unit), unit=unit)
        draw_theme_cover(ThemeCover("gallery-reference", _T("References", "ThemeCollection"), _T("Remove reference", "ThemeCollection"), compact=True), min(width, 150*unit), unit=unit)
        draw_theme_row(ThemeProductionRow("sample", _T("Mechanical arm", "ThemeCollection"), _T("Parametric", "ThemeCollection"), _T("Ready", "ThemeCollection"), True), width, unit=unit, selected=True)
        draw_theme_row(ThemeProductionRow("working", _T("Model", "ThemeCollection"), _T("Generate", "ThemeCollection"), _T("Working…", "ThemeCollection")), width, unit=unit)
        draw_theme_row(ThemeProductionRow("readonly", _T("Material", "ThemeCollection"), _T("Reuse", "ThemeCollection"), _T("Pending", "ThemeCollection")), width, unit=unit, interactive=False)

    def _draw_asset_naming(self) -> None:
        unit, rects = 1.0, {}
        width = min(820, imgui.get_content_region_avail()[0])
        draw_folder_form("GalleryFolder", self._asset_folder_form, (("", _T("Asset Library")),),
                         min(288, width), unit=unit, rects=rects)
        imgui.spacing()
        action = draw_name_selection("GalleryNamingSelection", int(self._asset_name_row.selected), 1, 0, 1,
                                     width, unit=unit, rects=rects)
        if action:
            self._asset_name_row = replace(self._asset_name_row, selected=action != "clear")
        toggled, name, changed = draw_name_row("GalleryNaming", self._asset_name_row, width, unit=unit, rects=rects)
        self._asset_name_row = replace(self._asset_name_row, after=name,
            selected=not self._asset_name_row.selected if toggled else self._asset_name_row.selected)

    def _draw_asset_browser(self) -> None:
        width = max(300.0, imgui.get_content_region_avail()[0])
        unit = ui_unit(self.app.screen_scale)
        def draw_strip_cell(cell: FilmstripCell) -> None:
            icon = ("generation/image", "generation/video", "generation/model")[cell.index % 3]
            texture = TexturePool.get_tex_id(icon)
            imgui.get_window_draw_list().add_image(texture, cell.minimum, cell.maximum)
        strip = draw_filmstrip("##GalleryFilmstrip", self._asset_filmstrip_keys,
            self._asset_filmstrip_selected, width, self._asset_filmstrip, draw_strip_cell, unit=unit)
        if strip.selected is not None:
            self._asset_filmstrip_selected = self._asset_filmstrip_keys[strip.selected]
        start = imgui.get_cursor_screen_pos()
        draw_translation_row(TranslationRow("gallery", "Copy prompt", "复制提示词", "资产库 · 3", "待校对"),
                             width, selected=True, unit=unit)
        start = imgui.get_cursor_screen_pos()
        draw_asset_browser_chrome("GalleryAssetBrowser", width, 164 * unit, unit=unit)
        wrapped = width - 248 * unit < 280 * unit
        toolbar_y = start[1] + (36 * unit if wrapped else 0)
        imgui.set_cursor_screen_pos((start[0] if wrapped else start[0] + 174 * unit, toolbar_y))
        draw_browser_toolbar("##GalleryAssetToolbar", "", width if wrapped else width - 248 * unit,
                             unit=unit, filtered=True, inspector=True, filter_count=2,
                             transfer_label=_T("Adding {current}/{total}").format(current=2,total=3),transfer_fraction=.64)
        imgui.set_cursor_screen_pos((start[0], toolbar_y + 49 * unit))
        draw_browser_toolbar("##GalleryAssetToolbarIdle", "", width if wrapped else width - 248 * unit,
                             unit=unit, title=_T("All assets"))
        draw_browser_navigation("GalleryAssets", "All assets", material_icon("cards"), 24,
                                selected=True, width=164 * unit, unit=unit)
        draw_browser_button("##GalleryAgentReference", _T("Reference to Agent"), 200 * unit,
                            unit=unit, tone="emphasis", icon=material_icon("image_edit_ai"), height=32)
        draw_splat_asset_button("##GallerySplatPlace", 200 * unit, unit=unit, enabled=True, height=32)
        # One button family: neutral, the inverted on-state, a text link and tool icons.
        draw_browser_button("##GalleryNeutralAction", _T("Reuse parameters"), 130 * unit, unit=unit)
        imgui.same_line()
        draw_browser_button("##GalleryOnAction", _T("Newest first"), 110 * unit, unit=unit, active=True)
        imgui.same_line()
        draw_browser_button("##GalleryLinkAction", _T("Edit tags"), 70 * unit, unit=unit, tone="link")
        for index, (key, icon, active, tone) in enumerate((("display", "settings", False, ""),
                                                           ("properties", "properties", True, ""),
                                                           ("close", "close", False, "close"))):
            if index:
                imgui.same_line()
            draw_browser_icon_button("##GalleryIcon:" + key, material_icon(icon), key.title(), unit=unit,
                                     active=active, tone=tone)
        draw_browser_chip("##GalleryTag", _T("Generated"), unit=unit)
        draw_browser_sort("##GallerySort", _T("Date added"), True, 180 * unit, unit=unit, rects={})
        origin = imgui.get_cursor_screen_pos()
        draw_browser_marquee(origin, (origin[0] + 180 * unit, origin[1] + 60 * unit), unit=unit)
        imgui.dummy((180 * unit, 65 * unit))
        draw_browser_stars("##GalleryRating", 3, 200 * unit, unit=unit)
        draw_browser_fold("##GalleryFold", "Generation info", False, 200 * unit, unit=unit)
        draw_filter_strip("##GalleryConditions:", (FilterChip("kind", _T("Image"), material_icon("image"), True),
            FilterChip("tags", _T("Tags"), material_icon("image_edit_layer_new"))), width, unit=unit)
        draw_choice_row("##GalleryConditionOption", ChoiceRow(_T("Image"), True, "24"), 230 * unit, unit=unit)
        draw_choice_row("##GalleryPartialTag", ChoiceRow(_T("Tags"), False, _T("Partial"), True), 230 * unit, unit=unit)
        draw_palette("##GalleryPalette", (dict(hex="#526581", weight=.6), dict(hex="#BFA174", weight=.4)), 230 * unit, unit=unit, selected=self._asset_color.hex)
        draw_storage_modes("##GalleryAssetStorage", "managed", min(width,440*unit),unit=unit,rects={})
        draw_transfer_card("##GalleryAssetTransfer", TransferCard(_T("Copying"), "factory.glb", .64, "640 MB / 1 GB"), min(width,320*unit),unit=unit)
        self._asset_color = draw_color_picker("##GalleryColorPicker", self._asset_color, 230 * unit, unit=unit).state
        draw_filter_field("##GalleryConditionSearch", "", "Search", 230 * unit, unit=unit)
        draw_tag_switch("##GalleryTagPreference", "Prefer existing tags", True, 230 * unit, unit=unit)
        draw_tag_select("##GalleryTagLanguage", "Tag language", "auto",
                        (("auto", "Follow Blender"), ("zh", "Simplified Chinese"), ("en", "English"),
                         ("ja", "Japanese"), ("ko", "Korean")), 230 * unit, unit=unit,
                        value_label=_T("Blender · {language}").format(language=_T("Simplified Chinese")))
        draw_tag_suggestion("##GalleryTagSuggestion", TagSuggestion(_T("Generated")), width=230 * unit, unit=unit)
        draw_tag_suggestion("##GalleryTagUnselected", TagSuggestion(_T("Image"), False), width=230 * unit, unit=unit)
        draw_tag_suggestion("##GalleryTagUncertain", TagSuggestion(_T("Needs confirmation"), False, True), width=230 * unit, unit=unit)
        draw_browser_button("##GalleryTagDiscard", _T("Discard suggestions"), 230 * unit, unit=unit, quiet=True)
        tex_id = TexturePool.get_tex_id("generation/image")
        texture = TexturePool.get_tex(tex_id)
        if texture is not None:
            draw_media_viewport("##GalleryMediaViewport", tex_id, (texture.width, texture.height),
                                (width, 150 * unit), self._asset_viewport)
        draw_browser_properties((BrowserProperty("Dimensions", "1920 × 1080"),
                                 BrowserProperty("Size", "2.4 MB")), width, unit=unit)
        draw_browser_footer("##GalleryAssetSize", width, 24, 180, unit=unit)
        self._bench_thumbnail = draw_thumbnail_size_bar("##GalleryBenchThumbnailSize", self._bench_thumbnail,
                                                        50, 180, 100, width, unit=unit).value
        draw_media_transport("GalleryTransport", TransportState(position=37, duration=128), width, unit=unit)
        model_lo = imgui.get_cursor_screen_pos()
        model_size = (width, 400 * unit)
        draw_preview_backdrop(model_lo, model_size, self._asset_model_state.background)
        imgui.dummy(model_size)
        draw_model_preview_overlay("GalleryModelControls", self._asset_model_state, model_lo,
                                   model_size, chrome=self._asset_model_chrome, unit=unit, triangles=968, vertices=555)
        cover = cover_menu_rect(model_size, unit)
        draw_model_cover_menu("GalleryModelCoverMenu", (model_lo[0] + cover[0], model_lo[1] + cover[1]), unit=unit)
        quality = draw_quality_overlay("GalleryModelQuality", self._asset_model_state.quality,
            self._asset_frame_stats, self._asset_quality_chrome, model_lo, model_size, unit=unit, rects={},
            dynamic_resolution=self._asset_dynamic_resolution)
        if quality == "dynamic_resolution":
            self._asset_dynamic_resolution = not self._asset_dynamic_resolution
        elif quality:
            self._asset_model_state.apply_quality(quality, explicit=True)
        imgui.set_cursor_screen_pos((model_lo[0], model_lo[1] + model_size[1]))

    def _draw_preview_notices(self) -> None:
        """Preview notices on model canvases, drawn by the asset viewer's own overlays."""
        unit = ui_unit(self.app.screen_scale)
        origin = imgui.get_cursor_screen_pos()
        available = max(1.0, imgui.get_content_region_avail()[0])
        x, y, row_height, gap = origin[0], origin[1], 0.0, 16 * unit
        for ident, width, height, preparing, state, chrome, rail, stats in self._notice_specimens:
            size = (width * unit, height * unit)
            if x > origin[0] and x + size[0] > origin[0] + available:
                x, y, row_height = origin[0], y + row_height + gap, 0.0
            lo = (x, y)
            draw_preview_backdrop(lo, size, state.background)
            imgui.set_cursor_screen_pos(lo)
            imgui.dummy(size)
            draw_model_preview_overlay(ident + "Controls", state, lo, size, chrome=chrome, unit=unit,
                                       triangles=None if preparing else 968, vertices=None if preparing else 555)
            cover = cover_menu_rect(size, unit)
            draw_model_cover_menu(ident + "Cover", (lo[0] + cover[0], lo[1] + cover[1]), unit=unit)
            # The advice re-arms each frame so its specimen stays visible after a click.
            stats.notice = not preparing
            action = draw_quality_overlay(ident + "Quality", state.quality, stats, rail, lo, size, unit=unit, rects={},
                                          loading=preparing, preparing=preparing)
            if action in QUALITY_LEVELS:
                state.apply_quality(action, explicit=True)
            x, row_height = x + size[0] + gap, max(row_height, size[1])
        imgui.set_cursor_screen_pos((origin[0], y + row_height))
        imgui.dummy((1, 1))

    def _draw_token_usage(self) -> None:
        sample = TokenUsageView("58.5 tok/s · Input 18,420 · Output 860", "Reply usage · 2 requests",
            (TokenMetric("Input", "18,420"), TokenMetric("Output", "860"), TokenMetric("Cache read", "15,420"),
             TokenMetric("Cache write", "0"), TokenMetric("Reasoning", "—"), TokenMetric("Total", "19,280")),
            ("Unknown fields stay unknown. Explicit zero is retained.",),
            speed="58.5 tok/s", speed_kind="Average", input_value="18,420", output_value="860",
            total_value="19,280", request_label="2 model requests", coverage="Reported: 2/2 requests",
            rows=(TokenMetric("Input", "18,420"), TokenMetric("Cache read", "15,420", nested=True),
                  TokenMetric("Output", "860")), cache_ratio="83.7%", stack=(.8, .15, .05),
            footer=FooterLabel("This conversation", "1.62M", "tok"))
        context = TokenContextView("Context · ≈ 38%", .38,
            (TokenMetric("Working context", "≈ 48,640"), TokenMetric("Effective input budget", "99,904")),
            ("Gallery fixture; no provider requests.",), can_compact=False, current="≈ 48,640", window="128,000",
            budget_ratio=.78, budget_label="Effective budget ≈ 78%", footer=FooterLabel("Context", "38%"))
        draw_usage_row("##GalleryReplyUsage", sample, self._token_usage_state,
                       fonts=TokenUsageFonts.from_manager(self.app.font_manager, self.app.screen_scale))
        draw_usage_footer("##GalleryTokenUsage", context, sample, self._token_usage_state,
                          fonts=TokenUsageFonts.from_manager(self.app.font_manager, self.app.screen_scale))

    def _draw_gallery(self) -> None:
        self._section("Token usage / reply, context and session disclosures", 0, self._draw_token_usage)
        self._section("ModalDialog / decision type, geometry and actions", 0, self._draw_modal_dialog)
        self._section("Coachmark, Banner and FocusFrame / guidance", 0, self._draw_guidance)
        self._section("GuideFrame, GuideChip, GuidePointer and GuideCard / pointing things out", 0, self._draw_guides)
        self._section("MenuTrigger and ModeMenu / the composer's mode and permission", 0, self._draw_composer_menus)
        self._section("DemoBar, StageBar, key caps, drag line and value / an Agent demo", 0, self._draw_demo_marks)
        self._section("ServerCards / measuring, recommended and switch confirmation", 0, self._draw_server_cards)
        self._section("BalanceGauge / ok, low, empty, learning and signed out", 0, self._draw_balance_gauges)
        self._section("UsagePlanCard / monthly budget, history and reminders", 0, self._draw_usage_plan)
        self._section("WalletCompanion / Aurora's poses, emotes and dialogue card", 0, self._draw_wallet_companion)
        self._section("Asset naming / folder form and name review", 0, self._draw_asset_naming)
        self._section("Material comparison / original and generated surfaces", 0, self._draw_material_comparison)
        self._section("Theme collections / shared covers and production rows", 0, self._draw_theme_collections)
        self._section("AssetBrowser / compact chrome, properties and media viewport", 0, self._draw_asset_browser)
        self._section("PreviewNotice / waiting for preparation and slow preview", 0, self._draw_preview_notices)
        self._section("UpdatePresentation / reveal, changelog, progress and results", 0,
                      self._draw_update_presentation)
        self._section("DownloadProgress / local AI components", 0, self._draw_download_progress)
        self._section("SliceGridControls / image pixels", 240, self._draw_slice_grid)
        self._section("LayerList / layer rows and actions", 240, self._draw_layer_list)
        self._section("SceneDropIndicator / placement and preparation", 288, self._draw_scene_drop_indicators)
        self._section("SceneLanding / where a dragged asset lands", 150, self._draw_scene_landings)
        self._section("View source / object rail tile (hidden without a recorded source)", 0, self._draw_asset_source_tiles)
        self._section("ShortcutStrip / tool keys above the scene's bottom edge", 0, self._draw_shortcut_strips)
        self._section("SamplingHint / beside the rail, with pointer labels", 0, self._draw_sampling_hints)
        self._section("MenuSliderRow / object rail and selection toolbar menus", 0, self._draw_menu_slider_rows)
        self._section("SettingRows / one-line rows with switches, buttons, meta and notes", 0,
                      self._draw_setting_rows)
        self._section("DiscoveryPanel / ready, running, results and confirmations", 0, self._draw_discovery_panels)
        self._section("FocusCards / part cards around an object, leaders and an overflow card", 0,
                      self._draw_focus_cards)
        self._section("FocusDetailPanel / recognized, recognizing and failed", 0, self._draw_focus_details)
        self._section("MasterMovePanel / suggestions, consent, search, group and collapsed", 0,
                      self._draw_master_move_panels)
        self._section("SplitterGrip / docked panel resize", 150, self._draw_splitter_grips)
        self._section("GenerationSubmitButton / estimated video price", 120, self._draw_estimated_generation_submit)
        self._section("GenerationSubmitButton / Tripo campaign price", 120, self._draw_campaign_generation_submit)
        self._section("DataTable / external detail selection", 365, self._draw_external_table)
        self._section("MailControls / sources, filters and feedback categories", 360, self._draw_mail_controls)
        self._section("MailConversation / account feedback thread", 520, self._draw_mail_conversation)
        self._section("Settings redesign / native sample", 850, self._draw_settings_redesign_demo)
        self._section("controls.Box / controls.Frame", 105, self._draw_box_and_frame)
        self._section("Production StudioShell navigation", 118, self._draw_production_navigation)
        self._section("Production GenerationPanel header", 92, self._draw_production_header)
        self._section("ReferenceViewQueue / Tripo multiview", 150, self._draw_reference_view_queue)
        self._section("Production reference/media cells", 210, self._draw_production_reference_cells)
        self._section("AssetCountBadge / multi-result thumbnail", 120, self._draw_asset_count_badge)
        self._section("AssetTypeBadge / light, dark and busy thumbnails; library cards", 0,
                      self._draw_asset_type_badges)
        self._section("LoadingSpinner / submitting thumbnail and button", 120, self._draw_loading_spinners)
        self._section("controls.Button", 176, self._draw_buttons)
        self._section("controls.IconButton", 92, self._draw_icon_buttons)
        self._section("controls.Toggle", 86, self._draw_toggle)
        self._section("controls.ImageCell", 146, self._draw_image_cell)
        self._section("controls.Drag", 72, self._draw_drag)
        self._section("HoverSliderPopover / reference thumbnail size", 64, self._draw_hover_slider)
        self._section("ClearConfirmPopover / message, don't ask again and actions", 150,
                      self._draw_clear_confirm)
        self._section("controls.EnumTile (Render Mode)", 78, self._draw_enum_tile)
        self._section("controls.EnumTile (Tripo inputs)", 146, self._draw_tripo_input_mode)
        self._section("controls.SegmentedControl", 74, self._draw_segmented)
        self._section("settings_choices.compact theme chips", 74, self._draw_theme_chips)
        self._section("controls.Dropdown", 74, self._draw_dropdown)
        self._section("CustomWidgets button variants", 142, self._draw_legacy_buttons)
        self._section("CustomWidgets.begin_combo", 72, self._draw_legacy_combo)
        self._section("CustomWidgets slider variants", 112, self._draw_legacy_sliders)
        self._section("CustomWidgets.bool_toggle", 70, self._draw_legacy_toggle)
        self._section("CustomWidgets.color_edit_swatch", 74, self._draw_legacy_color)
        self._section("CustomWidgets.progress_bar_with_overlay", 62, self._draw_legacy_progress)

    def _draw_server_cards(self) -> None:
        """Signed out while measuring, then signed in with a recommendation and a pending switch."""
        unit = ui_unit(self.app.screen_scale)
        fonts = role_fonts(self.app.font_manager)
        width = imgui.get_content_region_avail()[0]

        def cards(measured: bool) -> tuple[ServerCard, ...]:
            return tuple(ServerCard(
                key=key, name=_T(name), code=code, site=site, hint=_T(hint),
                latency_ms=latency if measured else None, measured=measured, current=key == self._gallery_server,
                recommended=measured and key == "cn", account_name="Creator" if measured else "",
                account_balance=_T("{credits} credits").format(credits=balance) if measured else "",
                account_live=key == self._gallery_server)
                for key, name, code, site, hint, latency, balance in (
                    ("cn", "China server", "CN", "tripo3d.com", "Suits networks in mainland China", 42.0, "7,782.8"),
                    ("ov", "Global server", "GL", "tripo3d.ai", "Suits networks outside mainland China", 318.0,
                     "120")))

        for index, state in enumerate((
                ServerCardsState(cards(False), False, True, None, 0),
                ServerCardsState(cards(True), True, False, self._gallery_server_pending, 2))):
            origin = imgui.get_cursor_screen_pos()
            action = draw_server_cards(f"##GalleryServers{index}", state, origin=origin, width=width, unit=unit,
                                       fonts=fonts)
            imgui.set_cursor_screen_pos(origin)
            imgui.dummy((width, server_cards_height(state, width, unit)))
            imgui.dummy((1.0, 12.0 * unit))
            if index == 1:
                if action.choose is not None:
                    self._gallery_server_pending = action.choose
                if action.cancel:
                    self._gallery_server_pending = None
                if action.confirm and self._gallery_server_pending is not None:
                    self._gallery_server, self._gallery_server_pending = self._gallery_server_pending, None

    def _draw_balance_gauges(self) -> None:
        """The battery, whole credits and the CP gem in each tone, as the HUD and Aurora's plate draw them."""
        unit = ui_unit(self.app.screen_scale)
        fonts = role_fonts(self.app.font_manager)
        dl = imgui.get_window_draw_list()
        origin = imgui.get_cursor_screen_pos()
        specs = (GaugeSpec(.82, "ok", "7,782", "101"), GaugeSpec(.16, "low", "412", "9.4", cp_low=True),
                 GaugeSpec(0.0, "critical", "0", "3"), GaugeSpec(None, "unknown", "1,250", "40"),
                 GaugeSpec(None, "off", off_text=_T("Sign in to see your balance")))
        row = 34.0 * unit
        for index, spec in enumerate(specs):
            draw_balance_gauge(dl, origin[0], origin[1] + row * (index + .5), spec, font=fonts.heavy,
                               size=font_px(STRONG_NOTE, unit), scale=unit)
        imgui.dummy((1.0, row * len(specs)))

    def _draw_usage_plan(self) -> None:
        """A monthly budget with fourteen days of history, the kinds of spending and the reminder switches."""
        unit = ui_unit(self.app.screen_scale)
        fonts = role_fonts(self.app.font_manager)
        mode, budget, overrun = self._gallery_plan
        amounts = (120, 0, 340, 80, 260, 410, 190, 75, 300, 0, 520, 230, 160, 95)
        bars = tuple(PlanBar(_T("Today") if index == len(amounts) - 1 else (f"10/{20 + index}" if index % 2 else ""),
                             float(amount), today=index == len(amounts) - 1) for index, amount in enumerate(amounts))
        spec = PlanCardSpec(
            mode, budget, overrun,
            (PlanTile("today", _T("Spent today"), "95", _T("credits")),
             PlanTile("average", _T("Daily average (7 days)"), "214", _T("credits")),
             PlanTile("runway", _T("Credits last"), _T("about {days}").format(days=36), _T("days")),
             PlanTile("cp", _T("Genesis CP lasts"), "30+", _T("days"))),
            PlanMeter(_T("{period}: {used} / {budget} credits used · {remaining} left").format(
                period=_T("This month"), used="2,800", budget="6,000", remaining="3,200"), .47, .91, "5,460", "ok",
                _T("Within the plan") + " · " + _T("Past the budget, only a reminder")) if mode != "none" else None,
            bars,
            (("model", _T("3D models"), 820.0), ("image", _T("Images"), 310.0), ("video", _T("Videos"), 240.0),
             ("exchange", _T("CP exchanges"), 100.0), ("other", _T("Other"), 30.0)),
            (PlanReminder("runway", _T("Remind me when credits last under {days} days").format(days=3), True),
             PlanReminder("plan", _T("Remind me at 80%, then at 100%"), True),
             PlanReminder("cp", _T("Remind me when CP drops below {cp}").format(cp=10), True),
             PlanReminder("spend_float", _T("Show what each generation spent"), False)),
            _T("Credits spent per day (14 days)"), _T("Where the last 7 days went"))
        width = min(imgui.get_content_region_avail()[0], 760.0 * unit)
        origin = imgui.get_cursor_screen_pos()
        height = plan_card_height(spec, width, unit, fonts)
        draw_framed_surface(imgui.get_window_draw_list(), origin, (origin[0] + width, origin[1] + height), unit=unit,
                            rounding=14 * unit)
        action = draw_plan_card("GalleryPlan", spec, origin=origin, width=width, unit=unit, fonts=fonts)
        imgui.set_cursor_screen_pos(origin)
        imgui.dummy((width, height))
        if action.mode is not None:
            self._gallery_plan = (action.mode, budget, overrun)
        elif action.budget is not None:
            self._gallery_plan = (mode, action.budget, overrun)
        elif action.overrun is not None:
            self._gallery_plan = (mode, budget, action.overrun)

    def _draw_wallet_companion(self) -> None:
        """Her five poses on their plates with the emotes they wear (the last one again with a bottom fade), then a
        line under her and one under the HUD."""
        unit = ui_unit(self.app.screen_scale)
        fonts = role_fonts(self.app.font_manager)
        dl = imgui.get_window_draw_list()
        origin = imgui.get_cursor_screen_pos()
        poses = (("dozing", GaugeSpec(None, "off", off_text=_T("Not signed in")), ("zzz",), 0.0),
                 ("happy", GaugeSpec(.82, "ok", "7,782", "101"), ("note",), 0.0),
                 ("plead", GaugeSpec(.12, "low", "412", "9.4", cp_low=True), ("sweat", "alert"), 0.0),
                 ("surprised", GaugeSpec(.9, "ok", "12,782", "101"), ("spark",), 0.0),
                 ("cold", GaugeSpec(0.0, "critical", "0", "3"), ("sweat",), 0.0),
                 ("cold", GaugeSpec(0.0, "critical", "0", "3"), (), .25))
        x, bottom = origin[0], origin[1]
        top = origin[1] + 40 * unit
        for pose, gauge, emotes, fade in poses:
            layout = figure_layout((x, top), self._gallery_looks["scale"] / 100.0,
                                   plate_gauge_width(gauge, fonts, unit), unit)
            texture = TexturePool.get_tex_id(f"illustrations/companion/{pose}")
            texture = 0 if TexturePool.is_placeholder_tex_id(texture) else texture
            draw_figure(dl, layout, FigureSpec(texture=texture, gauge=gauge, tone=gauge.tone, dim=pose == "dozing",
                                               cold=pose == "cold",
                                               brightness=self._gallery_looks["brightness"] / 100.0, fade=fade),
                        unit=unit, fonts=fonts)
            for emote in emotes:
                draw_emote(dl, emote, layout.sprite, unit=unit, fonts=fonts, now=imgui.get_time(), age=.6,
                           still=False)
            x = layout.window[1][0] + 28 * unit
            bottom = max(bottom, layout.window[1][1])
        imgui.set_cursor_screen_pos((origin[0], bottom + 18 * unit))
        head = TexturePool.get_tex_id("illustrations/companion/head")
        head = 0 if TexturePool.is_placeholder_tex_id(head) else head
        # Her menu, drawn by the production renderer; the sliders drive the poses above.
        if CustomWidgets.button("Open Aurora's menu##GalleryCompanionMenu"):
            self._gallery_menu_at = (imgui.get_item_rect_min()[0], imgui.get_item_rect_max()[1] + 6 * unit)
            imgui.open_popup("##GalleryCompanionMenuPopup")
        looks = self._gallery_looks
        menu = draw_companion_menu("##GalleryCompanionMenuPopup", CompanionMenuSpec(_T("Aurora"), head, (
            MenuSlider("scale", _T("Size"), looks["scale"], 60, 140),
            MenuSlider("opacity", _T("Opacity"), looks["opacity"], 30, 100),
            MenuSlider("brightness", _T("Brightness"), looks["brightness"], 50, 100)), (
            MenuRow("tuck", _T("Tuck into the account bar")), MenuRow("plan", _T("Usage & plan")),
            MenuRow("home", _T("Back to the default place")), MenuRow("hide", _T("Hide"), divider=True))),
            self._gallery_menu_at, unit=unit, fonts=fonts, rects={})
        if menu.changed is not None:
            looks[menu.changed[0]] = menu.changed[1]
        imgui.dummy((1.0, 12.0 * unit))
        voice = Voice(_T, active_locale(), name="Alex")
        glue = (*CATCHPHRASES.values(), "meow")
        lines = (DialogueSpec(_T("Aurora"), voice.line("Credits last only about **{days} days**... could you top up a little",
                                                   "?", days=3), 0, 3,
                              (DialogueButton("topup", _T("Top up"), "primary"),
                               DialogueButton("later", _T("Later"), "ghost")), glue=glue),
                 DialogueSpec(_T("Aurora"), voice.line("You still have **{credits}** credits, about **{days} days** at the "
                                                   "recent pace", "~", credits="7,782.8", days=36), 1, 4,
                              (DialogueButton("wallet", _T("View wallet")),), head=head, glue=glue))
        y = imgui.get_cursor_screen_pos()[1] + 24 * unit
        x = origin[0] + 24 * unit
        for index, spec in enumerate(lines):
            layout = dialogue_layout(spec, fonts=fonts, unit=unit)
            card = ((x, y), (x + layout.width, y + layout.height))
            side = "above" if index == 0 else "below"
            draw_dialogue(f"##GalleryCompanionSay{index}", spec, layout, DialoguePlace(card, side, 80 * unit),
                          unit=unit, fonts=fonts, now=imgui.get_time())
            x = card[1][0] + 48 * unit
            bottom = card[1][1]
        imgui.set_cursor_screen_pos((origin[0], bottom + 24 * unit))
        imgui.dummy((1.0, 1.0))

    def _draw_splitter_grips(self) -> None:
        """Idle, hovered and dragging states, plus a live grip; the workspace splitters use the same renderer."""
        unit = ui_unit(self.app.screen_scale)
        dl = imgui.get_window_draw_list()
        origin = tuple(imgui.get_cursor_screen_pos())
        width = imgui.get_content_region_avail()[0]
        cell, height = 8.0 * unit, 96.0 * unit
        for index, (hovered, active) in enumerate(((False, False), (True, False), (True, True))):
            x = origin[0] + index * 40.0 * unit
            draw_splitter_grip(dl, (x, origin[1], cell, height), vertical=True,
                               hovered=hovered, active=active, unit=unit)
            y = origin[1] + index * 24.0 * unit
            draw_splitter_grip(dl, (origin[0] + 140.0 * unit, y, 160.0 * unit, cell), vertical=False,
                               hovered=hovered, active=active, unit=unit)
        splitter_grip("##GallerySplitterGrip", (origin[0] + 340.0 * unit, origin[1], 160.0 * unit, cell),
                      vertical=False, unit=unit)
        # Edge variant (workspace side panels): invisible at rest, accent flush to the panel edge.
        for index, (hovered, active) in enumerate(((True, False), (True, True))):
            draw_splitter_grip(dl, (origin[0] + (540.0 + index * 40.0) * unit, origin[1], cell, height),
                               vertical=True, hovered=hovered, active=active, unit=unit,
                               handle=False, edge=0.0)
        imgui.set_cursor_screen_pos(origin)
        imgui.dummy((width, height))

    def _draw_modal_dialog(self) -> None:
        """Open the production dialog shell with a stop confirmation's text and actions."""
        if CustomWidgets.button("Open sample dialog##GalleryOpenDialog"):
            imgui.open_popup("##GallerySampleDialog")
        if self._sample_dialog_choice:
            imgui.same_line()
            imgui.text(f"Last choice: {self._sample_dialog_choice}")
        opened, closed = self._sample_dialog.begin(self.app, "Stop Agent?", "common/status/info")
        try:
            if closed:
                self._sample_dialog_choice = "close"
                imgui.close_current_popup()
            elif opened:
                imgui.text_wrapped(_T("Stop the current Agent response? Completed work will be kept."))
                imgui.push_style_color(imgui.Col.TEXT, get_theme().palette.text_muted)
                imgui.text_wrapped(_T("Official models bill Genesis CP by usage. Stopping before the reply "
                                      "finishes may keep the amount reserved for it."))
                imgui.pop_style_color()
                self._sample_dialog.gap(12.0)
                choice = self._sample_dialog.actions((
                    DialogAction("cancel", _T("Cancel"), "##GalleryDialogCancel"),
                    DialogAction("stop", _T("Stop"), "##GalleryDialogStop", tone="danger"),
                ))
                if choice:
                    self._sample_dialog_choice = choice
                    imgui.close_current_popup()
        finally:
            self._sample_dialog.end()

    def _draw_guidance(self) -> None:
        """Production renderers of the training offer, list notices and the focused prompt."""
        unit = ui_unit(self.app.screen_scale)
        width = min(imgui.get_content_region_avail()[0], 360 * unit)
        if width <= 0.0:
            return
        fonts = CoachmarkFonts(title=self.app.font_manager.bold_font, body=self.app.font_manager.medium_font)
        spec = CoachmarkSpec(
            title=_T("Get to know your workbench"),
            body=_T("Explore at your own pace. Training is always available from the sidebar."),
            primary=_T("Explore training"), secondary=_T("Maybe later"), step="1 / 3",
        )
        imgui.push_font(self.app.font_manager.medium_font, 15.0 * unit)
        try:
            draw_coachmark("##GalleryCoachmark", spec, fonts, (width, coachmark_height(spec, width, fonts, unit=unit)),
                           unit=unit)
        finally:
            imgui.pop_font()
        imgui.dummy((1.0, 10 * unit))
        for tone, text, icon, action in (
                (BannerTone.INFO, _T("Sign in to view generation history"), material_icon("verified"), _T("Sign in")),
                (BannerTone.WARNING, _T("Missing attachment reference"), material_icon("warning"), ""),
                (BannerTone.DANGER, _T("Download failed"), material_icon("warning"), _T("Retry"))):
            draw_banner("##GalleryBanner" + tone.value, BannerSpec(text, tone, icon, action), width, unit=unit)
            imgui.dummy((1.0, 6 * unit))
        theme = get_theme()
        extent = focus_frame_extent(unit)
        imgui.dummy((1.0, extent))
        lo = tuple(imgui.get_cursor_screen_pos())
        lo = (lo[0] + extent, lo[1])
        hi = (lo[0] + width - extent * 2, lo[1] + 96 * unit)
        dl = imgui.get_window_draw_list()
        draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(theme.palette.input_area_bg), theme.radius.card,
                                target="surfaces")
        draw_focus_frame(dl, lo, hi, radius=theme.radius.card, unit=unit)
        draw_ellipsized_text(dl, (lo[0] + 12 * unit, lo[1] + 8 * unit), (hi[0] - 12 * unit, lo[1] + 36 * unit),
                             _T("Describe the changes you want..."), theme.palette.text_muted, (0.0, .5))
        imgui.dummy((width, hi[1] - lo[1] + extent))

    def _draw_composer_menus(self) -> None:
        """Production renderers of the composer's top row: triggers in their states and the mode menu's rows."""
        theme, unit = get_theme(), ui_unit(self.app.screen_scale)
        height = control_height()
        gap = 12 * unit
        origin = tuple(imgui.get_cursor_screen_pos())
        x = origin[0]
        # The default mode, a switch that is on, Plan as its icon alone and a permission with its level's color.
        for key, label, icon, accent, tint in (
                ("execute", _T("Execute"), "panels/channel_filter/quick", False, None),
                ("team", _T("Execute") + " · " + _T("Team"), "panels/channel_filter/quick", True, None),
                ("plan", "", material_icon("agent_plan"), True, None),
                ("permission", _T("Needs confirmation"), "agent/permissions/ask", False, theme.palette.success)):
            width = trigger_width(imgui.calc_text_size(label)[0] if label else 0.0, height)
            imgui.set_cursor_screen_pos((x, origin[1]))
            draw_menu_trigger("##GalleryMenuTrigger:" + key, label, icon, size=(width, height), icon_color=tint,
                              accent=accent)
            x += width + gap
        # Team and Demo together, and the demo's speed as a row of segments.
        items = (ModeMenuItem("execute", _T("Execute"), "panels/channel_filter/quick", selected=True),
                 ModeMenuItem("plan", _T("Plan"), material_icon("agent_plan")), ModeMenuItem(""),
                 ModeMenuItem("team", _T("Team"), material_icon("agent_team"), switch=True),
                 ModeMenuItem("demo", _T("Demo", GUIDE_TCTX), "material_symbols/ads_click", switch=True),
                 ModeMenuItem("demo_speed", _T("Speed", GUIDE_TCTX),
                              segments=(("0.5", "0.5x"), ("1", "1x"), ("2", "2x"), ("4", "4x"),
                                        ("step", _T("Step", GUIDE_TCTX))), segment="2"))
        size = menu_size(items, tuple(imgui.calc_text_size(item.label)[0] * 1.06 + segments_width(item, height)
                                      for item in items if item.key), height)
        top = (origin[0], origin[1] + height + gap)
        pad = .2 * height
        draw_smooth_rect_filled(imgui.get_window_draw_list(), top, (top[0] + size[0], top[1] + size[1]),
                                imgui.get_color_u32(theme.controls.dropdown.popup_bg), theme.radius.popup,
                                target="surfaces")
        imgui.set_cursor_screen_pos((top[0] + pad, top[1] + pad))
        menu = self.__dict__.setdefault("_gallery_mode_menu", ModeControl())
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0.0, 0.0))
        try:
            menu.draw_rows(items, size[0] - 2 * pad, height)
        finally:
            imgui.pop_style_var()
        imgui.set_cursor_screen_pos((origin[0], top[1] + size[1]))
        imgui.dummy((1.0, 1.0))

    def _draw_demo_marks(self) -> None:
        """Production renderers of a demo: key caps, a drag with its value, and the caption bar's states."""
        unit = ui_unit(self.app.screen_scale)
        dl = imgui.get_window_draw_list()
        bold = self.app.font_manager.bold_font
        origin = tuple(imgui.get_cursor_screen_pos())
        draw_key_caps(dl, (origin[0], origin[1]), ("Shift", "A"), font=bold, unit=unit)
        caps = key_caps_size(("Shift", "A"), bold, unit)
        draw_key_caps(dl, (origin[0] + caps[0] + 24 * unit, origin[1]), ("Ctrl", "B"), font=bold, unit=unit)
        start = (origin[0] + 20 * unit, origin[1] + caps[1] + 30 * unit)
        end = (start[0] + 160 * unit, start[1] + 40 * unit)
        draw_drag_line(dl, start, end, .8, unit=unit)
        draw_value_chip(dl, (end[0], end[1] + 12 * unit), "−0.9 m", font=bold, unit=unit)
        fonts = DemoBarFonts(bold, self.app.font_manager.medium_font)
        labels = DemoBarLabels(_T("Pause", GUIDE_TCTX), _T("Play", GUIDE_TCTX), _T("Replay this step", GUIDE_TCTX),
                               _T("Speed", GUIDE_TCTX), _T("Stop", GUIDE_TCTX), _T("Watch again", GUIDE_TCTX),
                               _T("Try it yourself", GUIDE_TCTX), _T("Close", GUIDE_TCTX),
                               finish=_T("Finish now", GUIDE_TCTX))
        top = end[1] + 60 * unit
        for index, spec in enumerate((
                DemoBarSpec(_T("Add a cylinder", GUIDE_TCTX), labels, count="1 / 9", speed="1x"),
                DemoBarSpec(_T("Add a cylinder", GUIDE_TCTX), labels, DemoBarState.PAUSED, "1 / 9", "2x"),
                DemoBarSpec(_T("Add a cylinder", GUIDE_TCTX), labels, count="1 / 9", speed="1x",
                            approve=_T("Go · Enter", GUIDE_TCTX)),
                DemoBarSpec(_T("Demo done · {count} steps", GUIDE_TCTX).format(count=9), replace(
                    labels, task=_T("Whole task", GUIDE_TCTX)), DemoBarState.ENDED, can_again=True, can_try=True,
                            can_task=True))):
            size = demo_bar_size(spec, fonts, unit=unit)
            imgui.set_cursor_screen_pos((origin[0], top))
            draw_demo_bar(f"##GalleryDemoBar:{index}", spec, fonts, size, unit=unit)
            top += size[1] + 14 * unit
        # Several heroes: one row each, the colors they came on stage with, and what each waits for.
        stage_labels = StageBarLabels(_T("Pause", GUIDE_TCTX), _T("Play", GUIDE_TCTX), _T("Speed", GUIDE_TCTX),
                                      _T("Finish now", GUIDE_TCTX), _T("Stop", GUIDE_TCTX), _T("Close", GUIDE_TCTX),
                                      _T("Pause only this hero, do its step yourself, or write to it", GUIDE_TCTX))
        caption = _T("Add a cylinder", GUIDE_TCTX)
        waiting = _T("Waiting for {name} · edit mode", GUIDE_TCTX).format(name="Hertz")
        rows = (StageRow("1", "Hertz", caption, "4 / 5", color=guidance_colors().focus_edge),
                StageRow("2", "Selene", f"{caption} · {waiting}", "4 / 4", color=(.957, .447, .714, 1.),
                         tone=StageRowTone.WAITING),
                StageRow("3", "Mika", _T("Your turn: {step}", GUIDE_TCTX).format(step=caption), "2 / 3",
                         color=(.22, .741, .973, 1.), tone=StageRowTone.USER))
        # The whole-task replay: previous / play / next / speed, the timeline, and one pill per hero and the user.
        replay_labels = replace(stage_labels, row=_T("Show only these steps; click again for everyone", GUIDE_TCTX),
                                back=_T("Previous step", GUIDE_TCTX), forward=_T("Next step", GUIDE_TCTX),
                                again=_T("Play again", GUIDE_TCTX))
        colors = (guidance_colors().focus_edge, (.957, .447, .714, 1.), (.965, .796, .184, 1.))
        replay_rows = (StageRow("hertz", "Hertz", "", "3 / 6", color=colors[0], tone=StageRowTone.PLAYING),
                       StageRow("selene", "Selene", "", "1 / 2", color=colors[1], tone=StageRowTone.IDLE),
                       StageRow("you", _T("You", GUIDE_TCTX), "", "1 / 2", color=colors[2], tone=StageRowTone.HIDDEN))
        marks = tuple(StageMark(colors[(0, 1, 0, 2, 1, 0, 0, 2)[index]], current=index == 5, dim=index in {3, 7})
                      for index in range(8))
        for index, spec in enumerate((
                StageBarSpec(_T("Demo · {count} heroes", GUIDE_TCTX).format(count=3), rows, stage_labels,
                             speed="1x", approve=_T("Go · {name}", GUIDE_TCTX).format(name="Selene")),
                StageBarSpec(_T("Demo done · {count} steps", GUIDE_TCTX).format(count=12), tuple(
                    StageRow(row.key, row.name, _T("Done · {count} steps", GUIDE_TCTX).format(count=4), color=row.color,
                             tone=StageRowTone.DONE) for row in rows), replace(stage_labels, task=_T("Whole task",
                                                                                                    GUIDE_TCTX)),
                             ended=True),
                StageBarSpec(_T("Replay · {index}/{count}", GUIDE_TCTX).format(index=6, count=8), replay_rows,
                             replay_labels, speed="8x", replay=True, marks=marks),
                StageBarSpec(_T("Replay done · {count} steps", GUIDE_TCTX).format(count=8), replay_rows, replay_labels,
                             replay=True, ended=True, marks=tuple(replace(mark, current=False) for mark in marks)))):
            size = stage_bar_size(spec, fonts, unit=unit)
            imgui.set_cursor_screen_pos((origin[0], top))
            draw_stage_bar(f"##GalleryStageBar:{index}", spec, fonts, size, unit=unit)
            top += size[1] + 14 * unit
        # A crew of eight from the demo menu's hero count: portraits in one row, each in its pointer color.
        crew_colors = ((.957, .447, .714, 1.), (.22, .741, .973, 1.), (.984, .749, .141, 1.), (.204, .827, .600, 1.),
                       (.984, .573, .235, 1.), (.655, .545, .980, 1.), (.973, .443, .443, 1.))
        crew_rows = tuple(StageRow(str(index), name, caption, color=(guidance_colors().focus_edge, *crew_colors)[index],
                                   tone=StageRowTone.DONE if index == 2 else StageRowTone.PLAYING)
                          for index, name in enumerate(("Hertz", "Selene", "Mika", "Nova", "Kai", "Hertz·2",
                                                        "Selene·2", "Mika·2")))
        crew = StageBarSpec(_T("{count} heroes at once", GUIDE_TCTX).format(count=8), crew_rows, stage_labels, speed="1x")
        size = stage_bar_size(crew, fonts, unit=unit)
        imgui.set_cursor_screen_pos((origin[0], top))
        draw_stage_bar("##GalleryStageBar:crew", crew, fonts, size, unit=unit)
        top += size[1] + 14 * unit
        # The shared 3D shapes: a generation placeholder's box and board with the light sweep (the default
        # effect), and a recognized part (lit).
        dl = imgui.get_window_draw_list()
        muted = imgui.get_color_u32(get_theme().palette.text_muted)
        # A box seen from above and to the side: the top face sits up and to the right of the bottom.
        base = ((0., 60.), (0., 0.), (30., -20.), (30., 40.), (90., 60.), (90., 0.), (120., -20.), (120., 40.))
        sweep = EffectFrame("sweep", .55, .75, seed=7)
        box = tuple((origin[0] + 20 * unit + x * unit, top + 50 * unit + y * unit) for x, y in base)
        draw_effect(dl, box, crew_colors[0], sweep, unit=unit)
        draw_outline(dl, box, crew_colors[0], unit=unit)
        board = tuple((origin[0] + 200 * unit + x * unit, top + 10 * unit + y * unit)
                      for x, y in ((0., 110.), (80., 110.), (80., -10.), (0., -10.)))
        draw_effect(dl, board, crew_colors[1], sweep, unit=unit)
        draw_outline(dl, board, crew_colors[1], unit=unit)
        dl.add_text((origin[0] + 20 * unit, top + 120 * unit), muted, _T("Generation placeholder", GUIDE_TCTX))
        part = tuple((origin[0] + 340 * unit + x * unit, top + 50 * unit + y * unit) for x, y in base)
        draw_scene_box(dl, part, SceneBoxStyle(get_theme().palette.accent, edge_alpha=.85, fill_alpha=.1, width=1.8),
                       unit=unit)
        dl.add_text((origin[0] + 340 * unit, top + 120 * unit), muted, _T("Local reference"))
        top += 150 * unit
        imgui.set_cursor_screen_pos((origin[0], top))
        imgui.dummy((1.0, 1.0))

    def _draw_guides(self) -> None:
        """Production renderers of every guide: the Agent's pointing, the practice guide and replayed footprints."""
        unit = ui_unit(self.app.screen_scale)
        width = min(imgui.get_content_region_avail()[0], 400 * unit)
        if width <= 0.0:
            return
        dl = imgui.get_window_draw_list()
        bold = self.app.font_manager.bold_font
        extent = guide_frame_extent(unit)
        origin = tuple(imgui.get_cursor_screen_pos())
        # A guided target (lively, theme accent), a region glowing inward, a quiet read frame and a step
        # the user has done (success color, a check in the chip).
        success = get_theme().palette.success
        frames = ((dict(), GuideChipSpec(_T("Craft Bench", GUIDE_TCTX), number="2")),
                  (dict(inner=True), GuideChipSpec(_T("Scene", GUIDE_TCTX), number="3")),
                  (dict(quiet=True, color=action_color("read")),
                   GuideChipSpec(_T("Reading · {name}").format(name="Chair"), icon="material_symbols/view_in_ar",
                                 color=action_color("read"))),
                  (dict(color=success), GuideChipSpec(_T("Model"), color=success, done=True)))
        column = (width - extent * 2) / len(frames)
        for index, (style, chip) in enumerate(frames):
            lo = (origin[0] + extent + index * column + 8 * unit, origin[1] + 40 * unit)
            hi = (lo[0] + column - 16 * unit, lo[1] + 86 * unit)
            draw_guide_frame(dl, lo, hi, radius=10 * unit, unit=unit, breath=.5, **style)
            chip_size = guide_chip_size(chip, bold, unit)
            draw_guide_chip(dl, (lo[0], lo[1] - chip_size[1] - 6 * unit, min(chip_size[0], hi[0] - lo[0]), chip_size[1]),
                            chip, font=bold, unit=unit)
        draw_guide_pointer(dl, (origin[0] + extent + column - 24 * unit, origin[1] + 108 * unit), GuidePointerSpec(),
                           font=bold, unit=unit, trail=(((origin[0] + extent + column - 52 * unit, origin[1] + 118 * unit), .5),))
        draw_guide_pointer(dl, (origin[0] + extent + column * 2 - 24 * unit, origin[1] + 108 * unit),
                           GuidePointerSpec(badge="3"), font=bold, unit=unit)
        imgui.dummy((width, 150 * unit))
        fonts = GuideCardFonts(title=bold, body=self.app.font_manager.medium_font)
        labels = GuideCardLabels(kind=_T("Showing you", GUIDE_TCTX), previous=_T("Previous", GUIDE_TCTX), replay=_T("Replay", GUIDE_TCTX),
                                 help=_T("Do it for me", GUIDE_TCTX), next=_T("Next", GUIDE_TCTX), done=_T("Done", GUIDE_TCTX), got_it=_T("Got it", GUIDE_TCTX),
                                 collapse=_T("Collapse", GUIDE_TCTX), close=_T("Close", GUIDE_TCTX))
        spec = GuideCardSpec("Mika", "Render Engine", "Switch the render engine from EEVEE to Cycles here.",
                             1, 3, labels, offer_help=True, meta=_T("Switched to the “{tab}” tab", GUIDE_TCTX).format(tab="Render"),
                             meta_action=_T("Back to the previous tab", GUIDE_TCTX))
        # Guide mode: waiting for the user, the Agent doing the step, and the step done.
        message = "Switch the render engine from EEVEE to Cycles here."
        states = (spec,
                  GuideCardSpec("Mika", "Render Engine", message, 1, 3, labels, offer_help=True,
                                status=_T("Waiting for you to click the “{tab}” tab", GUIDE_TCTX).format(tab="Render"),
                                tone=GuideCardTone.WAITING),
                  GuideCardSpec("Mika", "Render Engine", message, 1, 3, labels, offer_help=True,
                                status=_T("{actor} is doing this step…", GUIDE_TCTX).format(actor="Mika"),
                                tone=GuideCardTone.WORKING),
                  GuideCardSpec("Mika", "Render Engine", message, 1, 3, labels, offer_help=True,
                                status=_T("You did it", GUIDE_TCTX), tone=GuideCardTone.DONE))
        card_width = width - extent * 2
        for index, state in enumerate(states):
            imgui.dummy((1.0, extent))
            lo = tuple(imgui.get_cursor_screen_pos())
            imgui.set_cursor_screen_pos((lo[0] + extent, lo[1]))
            draw_guide_card(f"##GalleryGuideCard:{index}", state, fonts,
                            (card_width, guide_card_height(state, card_width, fonts, unit=unit)), unit=unit)
            imgui.dummy((1.0, extent))

    def _draw_asset_source_tiles(self) -> None:
        control_icon_button("##GalleryAssetSource:ready", "", icon=material_icon("library"), size=40, unit=1.0)
        imgui.same_line()
        imgui.text("View source")
        # The object rail's move grip: idle, hovered and dragging, drawn by the rail's own renderer.
        unit = ui_unit(self.app.screen_scale)
        origin = tuple(imgui.get_cursor_screen_pos())
        dl = imgui.get_window_draw_list()
        for index, (hovered, active) in enumerate(((False, False), (True, False), (False, True))):
            lo = (origin[0] + index * 64 * unit, origin[1])
            hi = (lo[0] + 52 * unit, lo[1] + 60 * unit)
            draw_framed_surface(dl, lo, hi, unit=unit, rounding=14 * unit)
            draw_corner_grip(dl, lo, hi, unit=unit, rounding=14 * unit, hovered=hovered, active=active)
        imgui.dummy((3 * 64 * unit, 60 * unit))

    def _draw_scene_drop_indicators(self) -> None:
        """Demo states use the same input-free renderer as real scene drags."""
        unit = ui_unit(self.app.screen_scale)
        origin = tuple(imgui.get_cursor_screen_pos())
        width = imgui.get_content_region_avail()[0]
        height = 64 * unit
        specs = (
            (SceneDropIndicatorSpec(_T("Create in scene")), True),
            (SceneDropIndicatorSpec(_T("Replace asset"), SceneDropIndicatorState.REPLACE), True),
            (SceneDropIndicatorSpec(_T("Drop not supported"), SceneDropIndicatorState.BLOCKED), True),
            (SceneDropIndicatorSpec(_T("Preparing source assets"), SceneDropIndicatorState.PREPARING, 3), True),
            # A tool's own caption: no marker, a state badge and a guidance line.
            (SceneDropIndicatorSpec(_T("Drop to the ground"), badge=_T("Stay upright"), badge_tone="neutral",
                                    detail=_T("Move over an object to replace it")), False),
        )
        for index, (spec, marker) in enumerate(specs):
            lo = (origin[0], origin[1] + index * height)
            draw_scene_drop_indicator(imgui.get_window_draw_list(), (lo[0] + 24 * unit, lo[1] + 24 * unit),
                                      lo, (lo[0] + width, lo[1] + height), spec, unit=unit, marker=marker)
        imgui.dummy((width, height * len(specs)))

    def _draw_scene_landings(self) -> None:
        """Demo landings (a tilted size box, an unknown size, a picture layer, an Alt target) with the scene drag's renderer."""
        unit = ui_unit(self.app.screen_scale)
        origin = tuple(imgui.get_cursor_screen_pos())
        width = imgui.get_content_region_avail()[0]
        cell, height = width / 4.0, 140 * unit

        def oblique(cx: float, cy: float, x: float, y: float, z: float, tilt: float = 0.0) -> tuple[float, float]:
            # A fixed oblique view: X right, Y into the screen, Z up, tipped by ``tilt`` about X.
            y, z = y * math.cos(tilt) - z * math.sin(tilt), y * math.sin(tilt) + z * math.cos(tilt)
            return cx + (x + y * .45) * 34 * unit, cy - (z + y * .3) * 34 * unit

        def ring(cx: float, cy: float, radius: float, tilt: float = 0.0) -> tuple[tuple[float, float], ...]:
            return tuple(oblique(cx, cy, radius * math.cos(a), radius * math.sin(a), 0.0, tilt)
                         for a in (index * math.tau / 40 for index in range(40)))

        def box(cx: float, cy: float, size: tuple[float, float, float], tilt: float = 0.0):
            hx, hy, hz = size[0] / 2, size[1] / 2, size[2]
            corners = [oblique(cx, cy, hx if i & 1 else -hx, hy if i & 2 else -hy, hz if i & 4 else 0.0, tilt)
                       for i in range(8)]
            return tuple((corners[a], corners[b]) for a, b in ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3),
                                                               (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)))

        dl = imgui.get_window_draw_list()
        for index in range(4):
            cx, cy = origin[0] + cell * (index + .5), origin[1] + height * .72
            if index == 0:
                tilt = -.45
                spec = SceneLandingSpec(ring=ring(cx, cy, .55, tilt), box=box(cx, cy, (1.1, .8, 1.4), tilt),
                                        stem=(oblique(cx, cy, 0, 0, 0, tilt), oblique(cx, cy, 0, 0, 1.1, tilt)))
            elif index == 1:
                spec = SceneLandingSpec(ring=ring(cx, cy, .6), ring_dashed=True)
            elif index == 2:
                quad = (oblique(cx, cy, -1.0, 0, .3), oblique(cx, cy, 1.0, 0, .3), oblique(cx, cy, 1.0, 0, 1.55),
                        oblique(cx, cy, -1.0, 0, 1.55))
                spec = SceneLandingSpec(quad=quad)
            else:
                spec = SceneLandingSpec(box=box(cx, cy, (1.3, 1.0, 1.5)), tone="warning")
            draw_scene_landing(dl, spec, unit=unit)
        imgui.dummy((width, height))

    def _draw_shortcut_strips(self) -> None:
        """Demo keys use the same renderer as the scatter and placement tools; the narrow one wraps."""
        unit = ui_unit(self.app.screen_scale)
        width = imgui.get_content_region_avail()[0]
        items = (
            ShortcutItem((_T("Drag"),), _T("Scatter"), active=True),
            ShortcutItem(("Ctrl",), _T("Erase")),
            ShortcutItem(("[", "]"), _T("Brush size"), joiner=" / "),
            ShortcutItem(("Esc",), _T("Exit")),
        )
        x, y = imgui.get_cursor_screen_pos()
        dl = imgui.get_window_draw_list()
        wide = draw_shortcut_strip(dl, items, x + width * .5, y + 50 * unit, max_width=width, unit=unit)
        top = (wide[1][1] if wide is not None else y) + 12 * unit
        narrow = draw_shortcut_strip(dl, items, x + width * .5, top + 100 * unit, max_width=min(width, 300 * unit),
                                     unit=unit)
        bottom = narrow[1][1] if narrow is not None else top
        imgui.dummy((width, bottom - y + 6 * unit))

    def _draw_menu_slider_rows(self) -> None:
        """The drag handle's menu and the toolbar's spacing menu, with the production row renderers."""
        unit = ui_unit(self.app.screen_scale)
        pad, row_height = 6 * unit, 40 * unit
        library = _T("Add to asset library")
        menus = (("rail", _T("Control spacing"), "gap_beside", 24.0), ("toolbar", _T("Toolbar spacing"), "gap_above", 48.0))
        x0, top = imgui.get_cursor_screen_pos()
        x, bottom = x0, top
        for key, label, icon, default in menus:
            width = max(menu_slider_row_size(label, "240 px", unit=unit)[0],
                        scene_button_width(library, unit=unit, label_size=16, icon=True))
            height = menu_slider_row_size(label, "240 px", unit=unit)[1]
            if key == "rail":
                height += row_height + 3 * unit + 8 * unit
            draw_framed_surface(imgui.get_window_draw_list(), (x, top), (x + width + pad * 2, top + height + pad * 2),
                                unit=unit, rounding=14 * unit)
            imgui.set_cursor_screen_pos((x + pad, top + pad))
            imgui.begin_group()
            if key == "rail":
                scene_button("##GalleryRailMenu:library", library, icon=material_icon("library_add"), kind="row",
                             size=(width, row_height), unit=unit, label_size=16)
                draw_menu_separator(width, unit)
            value = draw_menu_slider_row(
                "##GalleryMenuSlider:" + key, label, self._menu_slider_values[key], minimum=12.0, maximum=240.0,
                default=default, width=width, unit=unit, icon=material_icon(icon),
                reset_tip=_T("Restore default: {value}").format(value=f"{default:.0f} px"))
            imgui.end_group()
            if value is not None:
                self._menu_slider_values[key] = value
            x += width + pad * 2 + 16 * unit
            bottom = max(bottom, top + height + pad * 2)
        imgui.set_cursor_screen_pos((x0, bottom + 8 * unit))
        imgui.dummy((1.0, 1.0))

    def _draw_setting_rows(self) -> None:
        """A card of setting rows as the Agent configuration draws them, with demo-only values."""
        state = self._setting_rows_state
        palette = get_theme().palette
        # The card takes its window's width; a child keeps the specimen at the configuration window's width.
        width = min(imgui.get_content_region_avail()[0], imgui.get_font_size() * 20.0)
        with with_child("##GallerySettingRowsHost", (width, 0), imgui.ChildFlags.AUTO_RESIZE_Y):
            rows = self._setting_rows
            metrics = rows.begin()
            try:
                row = rows.row("follow", _T("Follow the current file's conversation"), controls=toggle_width(),
                               tip=_T("Example only"))
                if row_toggle("##GalleryRowsFollow", state["follow"], row.controls):
                    state["follow"] = not state["follow"]
                install = _T("Install")
                row = rows.row("uv", "uv (uvx)", dot=palette.icon_inactive, meta=_T("Not found"),
                               meta_color=palette.warning, controls=row_button_width(install))
                if row_button("##GalleryRowsInstall", install, row.controls, primary=True):
                    state["installs"] += 1
                row = rows.row("profile", _T("General"), meta="deepseek-flash", chip=_T("Current"))
                row = rows.row("skill", "addon-development", chevron=state["open"], dot=palette.success,
                               meta=_T("Bundled Skill"), clickable=True)
                if row.clicked:
                    state["open"] = not state["open"]
                if state["open"]:
                    rows.note(_T("Example only") + f" · {state['installs']}", indent=metrics.em * .75)
                rows.row("proxy", _T("Proxy"), meta=_T("None"), info=True, tip=_T("Example only"))
            finally:
                rows.end()

    def _draw_sampling_hints(self) -> None:
        """Every hint state and pointer label, drawn by the sampler's own renderers."""
        unit = ui_unit(self.app.screen_scale)
        discover = _T("Auto-discover parts")
        specs = (
            SamplingHintSpec(SamplingHintState.IDLE, _T("Click a spot or drag to select"),
                             "· " + _T("Shift: continuous"), discover_label=discover, show_close=True),
            SamplingHintSpec(SamplingHintState.DRAGGING, _T("Release to finish the selection"),
                             "· " + _T("Right-click cancels")),
            SamplingHintSpec(SamplingHintState.DONE, _T("Added to the conversation"), "· " + _T("Recognizing"),
                             "@" + _T("Local") + "1"),
            SamplingHintSpec(SamplingHintState.CONTINUOUS, _T("Sampled {count}").format(count=3),
                             "· " + _T("Keep clicking, Esc finishes"), discover_label=discover, show_close=True),
            SamplingHintSpec(SamplingHintState.ERROR, _T("No visible model or board at this point"),
                             discover_label=discover, show_close=True),
        )
        for index, spec in enumerate(specs):
            draw_sampling_hint(f"##GallerySamplingHint{index}", spec, unit=unit)
            imgui.dummy((1.0, 6 * unit))
        x, y = imgui.get_cursor_screen_pos()
        display = tuple(imgui.get_io().display_size)
        for kind, text in ((SamplingPointerKind.SAMPLE, _T("Sample this spot")),
                           (SamplingPointerKind.CONTINUOUS, _T("Continuous sampling")),
                           (SamplingPointerKind.REUSE, _T("Reference “{label}”").format(label=_T("Local") + "1")),
                           (SamplingPointerKind.ERROR, _T("No visible model or board at this point"))):
            # The label sits 16 units below and right of its pointer.
            _lo, hi = draw_sampling_pointer(imgui.get_window_draw_list(), (x - 16 * unit, y - 16 * unit),
                                            SamplingPointerSpec(kind, text), display, unit=unit)
            x = hi[0] + 12 * unit
        imgui.dummy((1.0, 30 * unit))

    def _draw_discovery_panels(self) -> None:
        """Each discovery panel phase, drawn by the panel's own renderer with sample rows."""
        unit = ui_unit(self.app.screen_scale)
        width = FLOATING_PANEL_WIDTH * unit
        thumb = PanelThumb(TexturePool.get_tex_id("generation/image"))
        menu = (PanelMenuItem("settings", _T("Recognition settings…"), "material_symbols/tune"),
                PanelMenuItem("insert", _T("Add recognition results to the chat"), "material_symbols/add_circle",
                                  toggled=True, detail=_T("Global · shared by sampling and discovery")),
                PanelMenuItem(""),
                PanelMenuItem("reset_place", _T("Back to the default place"), "material_symbols/my_location"),
                PanelMenuItem("collapse", _T("Collapse the panel"), "material_symbols/expand_more"))
        title = _T("Auto-discover parts")
        requests = _T("{count} requests").format(count=3)
        engine = _T("Recognition engine {model} (follows the chat) · may incur charges").format(model="GPT-5.5")
        rows = (
            DiscoveryRow("guard", "护手", 1, "part", _T("Part"), "金色护手，连接剑身与剑柄", in_chat=True, thumb=thumb),
            DiscoveryRow("blade", "剑身", 2, "part", _T("Part"), "带符文的剑身", thumb=thumb, highlighted=True),
            DiscoveryRow("sword", "圣剑", 3, "entity", _T("Whole object"), "完整的剑", in_chat=True,
                         state=DiscoveryRowState.PREPARING, thumb=thumb),
            DiscoveryRow("glow", "微光", 0, "appearance", _T("Appearance"), "剑身周围的光晕",
                         state=DiscoveryRowState.UNLOCATED),
            DiscoveryRow("gem", "宝石", 4, "part", _T("Part"), "", state=DiscoveryRowState.FAILED, thumb=thumb),
        )
        specs = (
            DiscoveryPanelSpec(
                DiscoveryPhase.READY, title, menu=menu,
                subject=_T("AI will find parts of the {count} selected objects you can reference and mark them on "
                           "the objects.").format(count=3),
                choices=(DiscoveryChoice("selected", _T("One by one"), requests),
                         DiscoveryChoice("group", _T("All together"), _T("1 request")),
                         DiscoveryChoice("scene", _T("Whole scene"), _T("1 request"))),
                choice="selected", engine=engine, start_label=_T("Start discovery · {count} requests").format(count=3)),
            DiscoveryPanelSpec(
                DiscoveryPhase.RUNNING, title, menu=menu,
                progress_title=_T("Recognizing “{name}”…").format(name="灯笼"),
                progress_detail=_T("{index} of {count} · {model}").format(index=2, count=3, model="GPT-5.5"),
                progress=.5, notice=_T("You can close this panel; discovery continues and the markers appear on "
                                       "the object when it finishes.")),
            DiscoveryPanelSpec(
                DiscoveryPhase.RESULTS, title, menu=menu, rows=rows,
                summary=_T("Found {count} parts").format(count=len(rows)),
                summary_detail=" · ".join((_T("{count} in the chat").format(count=2),
                                           _T("{count} not located").format(count=1))),
                add_all_label=_T("Add all"),
                warning=_T("The object changed; these results are from before"), warning_action=_T("Discover again"),
                preview=thumb, more_label=_T("Find more"), more_tip=_T("Skips the parts already found"),
                background=_T("Discovering while idle · {count} left · valid for {minutes} min").format(
                    count=4, minutes=5),
                row_menu=(PanelMenuItem("rename", _T("Rename"), "material_symbols/edit"),
                          PanelMenuItem("delete", _T("Delete marker"), "material_symbols/delete", danger=True))),
            DiscoveryPanelSpec(
                DiscoveryPhase.CONFIRM_BACKGROUND, title, menu=menu,
                confirm_text=_T("Discovers once now, then again 1.5 seconds after this object changes. At most 5 "
                                "times within 5 minutes; may incur charges.")),
            DiscoveryPanelSpec(DiscoveryPhase.ERROR, title, menu=menu, error_title=_T("Discovery did not finish"),
                               error_text=_T("The recognition model or account changed")),
            # Collapsed in place: the title bar with the run's status.
            DiscoveryPanelSpec(DiscoveryPhase.RUNNING, title, menu=menu, collapsed=True, collapsed_busy=True,
                               collapsed_title=_T("Recognizing “{name}”…").format(name="灯笼")),
            DiscoveryPanelSpec(DiscoveryPhase.RESULTS, title, menu=menu, rows=rows, collapsed=True,
                               collapsed_title=_T("Found {count} parts").format(count=len(rows)),
                               collapsed_detail=_T("Marked on the object, not in the chat")),
        )
        x0 = imgui.get_cursor_screen_pos()[0]
        row_top, row_height = imgui.get_cursor_screen_pos()[1], 0.0
        available = max(width, imgui.get_content_region_avail()[0])
        x = x0
        for index, spec in enumerate(specs):
            height = discovery_panel_height(spec, width, unit=unit)
            if x > x0 and x + width > x0 + available:
                x, row_top, row_height = x0, row_top + row_height + 12 * unit, 0.0
            imgui.set_cursor_screen_pos((x, row_top))
            draw_discovery_panel(f"##GalleryDiscovery{index}", spec, self._discovery_panel_states[index],
                                 width=width, height=height, unit=unit)
            x += width + 12 * unit
            row_height = max(row_height, height)
        imgui.set_cursor_screen_pos((x0, row_top + row_height))
        imgui.dummy((1.0, 6 * unit))

    def _draw_focus_cards(self) -> None:
        """Cards around a stand-in object, laid out and drawn by the overlay's own layout and renderers."""
        unit = ui_unit(self.app.screen_scale)
        width = max(1.0, imgui.get_content_region_avail()[0])
        height = 520 * unit
        lo = tuple(imgui.get_cursor_screen_pos())
        imgui.dummy((width, height))
        dl = imgui.get_window_draw_list()
        middle = (lo[0] + width * .5, lo[1] + height * .5)
        selection = (middle[0] - 120 * unit, middle[1] - 165 * unit, middle[0] + 120 * unit, middle[1] + 165 * unit)
        draw_smooth_rect_filled(dl, selection[:2], selection[2:], imgui.get_color_u32((.62, .62, .64, 1.)), 60 * unit,
                                target="surfaces")
        rail = (selection[2] + 16 * unit, selection[1] + 40 * unit, selection[2] + 68 * unit, selection[1] + 236 * unit)
        draw_framed_surface(dl, rail[:2], rail[2:], unit=unit, rounding=14 * unit)
        draw_corner_grip(dl, rail[:2], rail[2:], unit=unit, rounding=14 * unit)
        spots = {"ear": (.25, .1, "猫耳"), "collar": (.5, .55, "衣领"), "hand": (.12, .8, "伸出的手"),
                 "ear2": (.75, .08, "右耳"), "face": (.55, .35, "低垂面部"), "tail": (.9, .72, "条纹尾巴"),
                 "hem": (.6, .9, "衣摆")}
        points = tuple((key, (selection[0] + x * (selection[2] - selection[0]), selection[1] + y * (selection[3] - selection[1])))
                       for key, (x, y, _name) in spots.items())
        box = object_box(selection, tuple(point for _key, point in points), unit)
        layout = card_layout(points, box, (lo[0], lo[1], lo[0] + width, lo[1] + height), unit, passable=(rail,))
        positions = dict(points)
        thumb = PanelThumb(TexturePool.get_tex_id("generation/image"))
        states = {"face": ("recognizing", False), "hand": ("failed", False), "ear": ("ready", True)}
        for card in layout.cards:
            if not card.overflow:
                draw_leader(dl, leader_path(card, positions[card.ids[0]], box, unit), hovered=card.ids[0] == "collar",
                            unit=unit)
        for key, point in points:
            draw_focus_dot(dl, point, hovered=key == "collar", unit=unit)
        for number, card in enumerate(layout.cards, start=1):
            if card.overflow:
                draw_overflow_card(dl, card.rect[:2], card.rect[2:],
                                   _T("{count} more parts").format(count=len(card.ids)), unit=unit)
                continue
            key = card.ids[0]
            state, in_chat = states.get(key, ("ready", False))
            draw_focus_card(dl, card.rect[:2], card.rect[2:], name=spots[key][2], number=number, thumb=thumb,
                            state=state, in_chat=in_chat, hovered=key == "collar", unit=unit)

    def _draw_focus_details(self) -> None:
        """The detail panel's states, drawn by its own renderer with sample pictures."""
        unit = ui_unit(self.app.screen_scale)
        width = FOCUS_DETAIL_WIDTH * unit
        thumb = PanelThumb(TexturePool.get_tex_id("generation/image"))
        menu = (PanelMenuItem("recognize", _T("Recognize again"), "material_symbols/restart_alt"),
                PanelMenuItem("resample", _T("Sample again on the object"), "material_symbols/dropper_eye"),
                PanelMenuItem("copy", _T("Copy the part image"), "material_symbols/content_copy"),
                PanelMenuItem(""),
                PanelMenuItem("delete", _T("Delete marker"), "material_symbols/delete", danger=True))
        ranges = (FocusDetailRange("collar", "衣领", "part", _T("Part"), thumb, True),
                  FocusDetailRange("bust", "猫耳半身像", "entity", _T("Whole object"), thumb),
                  FocusDetailRange("cloth", "灰白布料", "appearance", _T("Appearance"), thumb))
        specs = (
            FocusDetailSpec(6, "衣领", kind_label=_T("Part"), description="领口一圈浅浅的弧形褶边，布料柔软，和身体同为灰白色",
                            alternatives=("领口", "褶边", "衣襟"), crop=thumb, whole=thumb, region=(.3, .45, .7, .62),
                            ranges=ranges, material="tripo_material_c2a17f96-3b1e-4a2f", material_analyzable=True,
                            in_chat=True, menu=menu),
            FocusDetailSpec(3, "右耳", FocusDetailPhase.RECOGNIZING, kind_label=_T("Part"), crop=thumb, whole=thumb,
                            region=(.55, .05, .82, .26), view="whole", menu=menu),
            FocusDetailSpec(12, "表面1", FocusDetailPhase.FAILED, reason=_T("Recognition did not finish"),
                            kind_label=_T("Part"), crop=thumb, menu=menu),
        )
        x0 = imgui.get_cursor_screen_pos()[0]
        row_top, row_height = imgui.get_cursor_screen_pos()[1], 0.0
        available = max(width, imgui.get_content_region_avail()[0])
        x = x0
        for index, spec in enumerate(specs):
            height = focus_detail_panel_height(spec, width, unit=unit)
            if x > x0 and x + width > x0 + available:
                x, row_top, row_height = x0, row_top + row_height + 12 * unit, 0.0
            imgui.set_cursor_screen_pos((x, row_top))
            draw_focus_detail_panel(f"##GalleryFocusDetail{index}", spec, self._focus_detail_states[index],
                                    width=width, height=height, unit=unit)
            x += width + 12 * unit
            row_height = max(row_height, height)
        imgui.set_cursor_screen_pos((x0, row_top + row_height))
        imgui.dummy((1.0, 6 * unit))

    def _draw_material_comparison(self) -> None:
        unit = ui_unit(self.app.screen_scale)
        choices = (VersionChoice("", _T("Original material")), VersionChoice("a", "V1"), VersionChoice("b", "V2"))
        selected = draw_version_choices(choices, self._material_gallery_version, unit, {})
        if selected is not None:
            self._material_gallery_version = selected
        draw_material_reference(self._material_gallery_reference, _T("Material reference"), unit)
        draw_material_comparison(MaterialComparison("media/render_previews/concrete_cat_statue_white_model",
                                                    "media/render_previews/concrete_cat_statue_render"),
                                 unit)

    def _draw_master_move_panels(self) -> None:
        """Master Move's states, drawn by the panel's own renderer with sample moves and suggestions."""
        unit = ui_unit(self.app.screen_scale)
        width = FLOATING_PANEL_WIDTH * unit
        thumb = PanelThumb(TexturePool.get_tex_id("generation/image"))

        def tile(identifier: str, *, favorite: bool = False, running: bool = False, enabled: bool = True,
                 short: bool = True) -> MoveTile:
            spec = master_moves.BUILTIN[identifier]
            return MoveTile(identifier, _T(spec.short if short else spec.label), spec.icon, spec.quote, enabled,
                            running, favorite)

        quick = tuple(tile(identifier, running=identifier == "export_image")
                      for identifier in master_moves.QUICK_DEFAULTS["image"])
        groups = tuple(MoveGroup(key, _T(title), tuple(tile(identifier, short=False, favorite=identifier in {
            "send_reference", "copy_image"}) for identifier, spec in master_moves.BUILTIN.items() if spec.group == key))
            for key, title in master_moves.GROUPS)
        suggestions = (MoveSuggestion("0:0", "做成 3D 道具", "material_symbols/view_in_ar", "generate", True),
                       MoveSuggestion("0:1", "设计配套的盾牌", "navigation/roles", "agent"),
                       MoveSuggestion("0:2", "作为风格参考", "commands/create_reference_board", "local"))
        menu = (PanelMenuItem("live", _T("Live AI suggestions"), "material_symbols/auto_awesome", toggled=False,
                              detail=_T("{count} automatic requests left").format(count=10)),
                PanelMenuItem("model", _T("Analysis model…"), "material_symbols/tune"),
                PanelMenuItem(""),
                PanelMenuItem("reset_quick", _T("Restore default quick moves"), "material_symbols/restart_alt"),
                PanelMenuItem("reset_place", _T("Back to the default place"), "material_symbols/fit_screen"))
        pin = HeaderButton("pin", icon="prompt/picker_unpinned", tip=_T("Pin to this object"))

        def header(title: str = "圣剑", **values) -> FloatingHeader:
            return FloatingHeader(title, icon="material_symbols/image", thumb=thumb, buttons=(pin,), menu=menu,
                                  **values)

        base = MasterMovePanelSpec(header(), hint=_T("Search or ask AI"), quick=quick, groups=groups,
                                   all_count=sum(len(group.moves) for group in groups))
        matches = tuple(tile(identifier, short=False) for identifier in ("prepare_model", "refine_model"))
        specs = (
            replace(base, advice=AdviceState.READY, suggestions=suggestions),
            replace(base, advice=AdviceState.CONSENT,
                    advice_line=_T("Sends a picture of it to the analysis model; may incur charges")),
            replace(base, advice=AdviceState.ANALYZING, suggestions=suggestions[:1], live=True),
            replace(base, query="3d", matches=matches),
            replace(base, header=header(_T("{first}, {second}").format(first="圣剑", second="灯笼"), count=2),
                    compose="group", all_open=True, advice=AdviceState.LIMIT,
                    advice_line=_T("Automatic suggestions resume in {minutes} min").format(minutes=4),
                    results=(MoveResult("a", thumb), MoveResult("b", thumb))),
            replace(base, advice=AdviceState.NO_MODEL, advice_line=_T("No analysis model is set up"),
                    keys_shown=True),
            replace(base, header=header(collapsed=True, collapsed_detail=_T("{count} suggestions").format(count=3))),
        )
        x0 = imgui.get_cursor_screen_pos()[0]
        row_top, row_height = imgui.get_cursor_screen_pos()[1], 0.0
        available = max(width, imgui.get_content_region_avail()[0])
        x = x0
        for index, spec in enumerate(specs):
            height = master_move_panel_height(spec, width, unit=unit)
            if x > x0 and x + width > x0 + available:
                x, row_top, row_height = x0, row_top + row_height + 12 * unit, 0.0
            imgui.set_cursor_screen_pos((x, row_top))
            draw_master_move_panel(f"##GalleryMasterMove{index}", spec, self._master_move_panel_states[index],
                                   width=width, height=height, unit=unit)
            x += width + 12 * unit
            row_height = max(row_height, height)
        imgui.set_cursor_screen_pos((x0, row_top + row_height))
        imgui.dummy((1.0, 6 * unit))

    def _draw_estimated_generation_submit(self) -> None:
        clicked, _minimum, _maximum = self._generation_submit_preview.render(
            self.app, "##GalleryEstimatedSubmit", (imgui.get_content_region_avail()[0], 88),
            generation_submit_label(53.6, estimated=True))
        if clicked:
            self._generation_submit_preview_clicks += 1
        imgui.text(_T("Example only") + f" · {self._generation_submit_preview_clicks}")

    def _draw_campaign_generation_submit(self) -> None:
        clicked, _minimum, _maximum = self._campaign_submit_preview.render(
            self.app, "##GalleryCampaignSubmit", (imgui.get_content_region_avail()[0], 88),
            generation_submit_label(16, estimated=True), campaign_price=GenerationCampaignPrice(16, 40),
        )
        if clicked:
            self._generation_submit_preview_clicks += 1
        imgui.text(_T("Example only") + f" · {self._generation_submit_preview_clicks}")

    def _draw_external_table(self) -> None:
        """The ticket list's production variant, with demo-only records and state."""
        canvas = self._external_table_canvas
        canvas.font = self.app.font_manager.medium_font
        canvas.strong_font = self.app.font_manager.bold_font
        canvas.font_scale = self.app.font_manager.font_scale
        spec = replace(demo.table(False), external_detail=True)
        width = imgui.get_content_region_avail()[0]
        rect = Rect(*imgui.get_cursor_screen_pos(), width, 330)
        result = DataTable.draw(canvas, "gallery-external-table", rect, spec, self._external_table_state)
        self._external_table_state = result.state
        imgui.dummy((width, rect.h))

    def _draw_mail_controls(self) -> None:
        """Local component state only; use the exact production control renderer."""
        controls = self._mail_controls_preview
        controls.font = self.app.font_manager.medium_font
        controls.strong_font = self.app.font_manager.bold_font
        controls.font_scale = self.app.font_manager.font_scale
        controls.regions.clear()
        unit = ui_unit(self.app.screen_scale)
        width = max(1., imgui.get_content_region_avail()[0])
        gap, height = 7 * unit, controls.button_height(unit=unit)
        origin = tuple(imgui.get_cursor_screen_pos())
        x, y = 0., 0.
        for key, label, count in (("regular", _T("Regular mail"), 1),
                                   ("feedback", _T("Feedback conversations"), 2)):
            icon = material_icon("mail_" + key)
            button_width = min(width, controls.button_width(label, unit=unit, kind="choice", count=count, icon=icon))
            if x and x + button_width > width:
                x, y = 0., y + height + gap
            imgui.set_cursor_screen_pos((origin[0] + x, origin[1] + y))
            if controls.button("gallery:mail:source:" + key, label, (button_width, height),
                               unit=unit, kind="choice", selected=self._mail_demo_source == key, count=count, icon=icon):
                self._mail_demo_source = key
            x += button_width + gap
        label = _T("Feedback suggestions")
        icon = material_icon("mail_compose")
        button_width = min(width, controls.button_width(label, unit=unit, icon=icon))
        if x and x + button_width > width:
            x, y = 0., y + height + gap
        imgui.set_cursor_screen_pos((origin[0] + x, origin[1] + y))
        if controls.button("gallery:mail:compose", label, (button_width, height),
                           unit=unit, kind="feedback", icon=icon):
            self._mail_demo_composing = not self._mail_demo_composing
        imgui.set_cursor_screen_pos((origin[0], origin[1] + y + height + 12 * unit))
        selected = controls.segments("gallery:mail:filters", (
            MailChoice("all", _T("All"), icon=material_icon("mail_all")),
            MailChoice("unread", _T("Unread"), icon=material_icon("mail_unread")),
            MailChoice("archived", _T("Archived"), icon=material_icon("mail_archived"))), self._mail_demo_filters[self._mail_demo_source],
            min(width, 390 * unit), unit=unit)
        if selected is not None:
            self._mail_demo_filters[self._mail_demo_source] = selected
        imgui.dummy((1., 8 * unit))
        if self._mail_demo_composing:
            category_choices = (
                MailChoice("ISSUE", _T("Problem report"), icon=material_icon("mail_bug")),
                MailChoice("SUGGESTION", _T("Feature suggestion"), icon=material_icon("mail_idea")),
                MailChoice("OTHER", _T("Share your workflow"), icon=material_icon("mail_other")),
            )
            top = controls.composer_top_bar("gallery:mail:category", _T("Feedback suggestions"),
                                            _T("To: InfHeartOS Support"), (),
                                            self._mail_demo_category, _T("Back to mail"), width,
                                            back_icon=material_icon("back"), unit=unit)
            imgui.dummy((1., 2 * unit))
            category = controls.segments("gallery:mail:category", category_choices,
                                         self._mail_demo_category, width, unit=unit)
            if category is not None:
                if category != self._mail_demo_category:
                    self._mail_demo_polish_state = ""
                    self._mail_demo_diagnostics_state = ""
                self._mail_demo_category = category
            draft_content = self._mail_demo_content[self._mail_demo_category]
            draft_preflight = preflight_feedback(self._mail_demo_category, draft_content)
            polish_label = _T({"SUGGESTION": "AI improve suggestion", "ISSUE": "AI organize problem",
                               "OTHER": "AI organize share"}[self._mail_demo_category])
            diagnostics_state = getattr(self, "_mail_demo_diagnostics_state", "")
            issue = self._mail_demo_category == "ISSUE"
            tools = (MailChoice("gallery:mail:diagnostics",
                                _T("Recollect current state" if diagnostics_state else "Collect current state"),
                                icon=material_icon("mail_bug")),) if issue else ()
            tools += (MailChoice("gallery:mail:polish", polish_label, icon=material_icon("mail_other")),)
            tool_clicks = controls.composer_tool_row(
                "gallery:mail:tools", tools, width, unit=unit,
                toggle=(MailToggle("gallery:mail:error_report", _T("Send error report"),
                                   self._mail_demo_error_report) if issue else None))
            if tool_clicks.toggle:
                self._mail_demo_error_report = not self._mail_demo_error_report
            if tool_clicks.tool == "gallery:mail:diagnostics":
                self._mail_demo_diagnostics_state = _T("Runtime summary collected: task failed · stage upload")
            if tool_clicks.tool == "gallery:mail:polish":
                self._mail_demo_polish_state = _mail_preflight_status(draft_preflight, completed=True)
            imgui.begin_child("##GalleryMailComposerText", (width, 120 * unit),
                              imgui.ChildFlags.NONE, imgui.WindowFlags.NO_BACKGROUND)
            try:
                changed, content = imgui.input_text_multiline(
                    "##GalleryMailComposerContent", draft_content,
                    (-1., 110 * unit), imgui.InputTextFlags.WORD_WRAP)
            finally:
                imgui.end_child()
            if changed:
                self._mail_demo_content[self._mail_demo_category] = content
                self._mail_demo_polish_state = ""
            preflight = preflight_feedback(self._mail_demo_category,
                                           self._mail_demo_content[self._mail_demo_category])
            status = (self._mail_demo_polish_state or diagnostics_state
                      or _mail_preflight_status(preflight))
            controls.composer_status_row(_T(status),
                                         f"{len(self._mail_demo_content[self._mail_demo_category])} / 4000",
                                         width, unit=unit,
                                         success=bool(self._mail_demo_polish_state and
                                                      not preflight.has_missing_fields))
            compose_attach = MailAttach("gallery:mail:compose:attach", material_icon("mail_attach"),
                                        _T("Add attachments"))
            clicks = controls.composer_send_row(
                "gallery:mail:compose:send", _T("Submit"), "", width, icon=material_icon("mail_send"),
                unit=unit, attach=compose_attach)
            self._mail_demo_clicks += clicks.send + clicks.attach
            if top.back:
                self._mail_demo_composing = False
            imgui.dummy((1., 8 * unit))
        label = _T("Send reply")
        icon = material_icon("mail_send")
        attach = MailAttach("gallery:mail:attach", material_icon("mail_attach"),
                            _T("Add attachments") + "\n" + _T("Paste images or files into the message box"))
        span = controls.attach_span(attach, unit=unit)
        button_width = min(width - span, controls.button_width(label, unit=unit, icon=icon))
        clicks = controls.send_actions("gallery:mail:send", label, button_width, icon=icon,
                                       unit=unit, attach=attach)
        self._mail_demo_clicks += clicks.send + clicks.attach
        disabled_label = _T("Sending reply...")
        disabled_width = min(width, controls.button_width(disabled_label, unit=unit, icon=icon))
        if span + button_width + gap + disabled_width <= width:
            imgui.same_line(spacing=gap)
        controls.button("gallery:mail:disabled", disabled_label, (disabled_width, height),
                        unit=unit, kind="send", icon=icon, enabled=False)
        imgui.text(_T("Example only") + f" · {self._mail_demo_clicks}")

    def _draw_mail_conversation(self) -> None:
        """Offline-only sample using the production reader; no account writes."""
        renderer = self._mail_conversation_preview
        renderer.font = self.app.font_manager.medium_font
        renderer.strong_font = self.app.font_manager.bold_font
        renderer.font_scale = self.app.font_manager.font_scale
        renderer.controls = self._mail_controls_preview
        renderer.controls.font = renderer.font
        renderer.controls.strong_font = renderer.strong_font
        renderer.controls.font_scale = renderer.font_scale
        spec = MailThreadSpec(
            _T("Viewport feedback"), _T("Processing"), "#1024 · " + _T("Problem report"),
            (MailThreadMessage("gallery:sent", _T("You"), "2026-10-10 09:30",
                               _T("The compact layout feels crowded when I narrow the window."), own=True),
             MailThreadMessage("gallery:reply", _T("InfHeartOS Support"), "2026-10-10 10:20",
                               _T("Thanks. We are checking the narrow layout and will update this thread."),
                               attachments=(
                                   MailAttachment("gallery-file", "viewport-example.png", "240 KiB",
                                                  save_label=_T("Download"),
                                                  media=self._mail_draft_examples[0].media),
                                   MailAttachment("gallery-log", "blender-console.log", "18 KiB",
                                                  save_label=_T("Download"))))),
        )
        renderer.draw("##GalleryMailConversation", spec,
                      (max(1., imgui.get_content_region_avail()[0]), 290 * ui_unit(self.app.screen_scale)),
                      unit=ui_unit(self.app.screen_scale))
        self._mail_demo_clicks += len(renderer.attachment_actions)
        if renderer.hovered is not None:
            draw_media_hover(self.app, renderer.hovered.media, anchor=HoverRect(renderer.hovered.lo, renderer.hovered.hi))
        width, unit = max(1., imgui.get_content_region_avail()[0]), ui_unit(self.app.screen_scale)
        items = self._mail_draft_items if self._mail_demo_attached else ()
        removed = self._mail_draft_preview.draw("gallery-draft-files", items, renderer.controls,
                                               width=width, unit=unit, player=self.app.video_preview)
        draft_hover = self._mail_draft_preview.hovered
        if draft_hover is not None:
            draw_media_hover(self.app, draft_hover.media, anchor=HoverRect(draft_hover.lo, draft_hover.hi))
        if removed:
            self._mail_draft_items = tuple(item for item in self._mail_draft_items if item.key not in removed)
            self._mail_demo_attached = bool(self._mail_draft_items)
        controls = renderer.controls
        label, icon = _T("Send reply"), material_icon("mail_send")
        attach = MailAttach("gallery:add-file", material_icon("mail_attach"),
                            _T("Add attachments") + "\n" + _T("Paste images or files into the message box"),
                            not self._mail_demo_attached)
        span = controls.attach_span(attach, unit=unit)
        button_width = min(width - span, controls.button_width(label, unit=unit, icon=icon))
        x, y = imgui.get_cursor_screen_pos()
        imgui.set_cursor_screen_pos((x + max(0., width - span - button_width), y))
        clicks = controls.send_actions("gallery:reply:send", label, button_width, icon=icon,
                                       unit=unit, attach=attach)
        self._mail_demo_clicks += clicks.send
        if clicks.attach:
            self._mail_demo_attached = True
            self._mail_draft_items = self._mail_draft_examples

    def draw(self) -> bool:
        # Give the gallery enough horizontal room for side-by-side controls;
        # its long component list remains vertically scrollable.
        unit = ui_unit(self.app.screen_scale)
        imgui.set_next_window_size((min(1040.0 * unit, self.app.screen_width * .94),
                                    min(980.0 * unit, self.app.screen_height * .94)), imgui.Cond.FIRST_USE_EVER)
        imgui.set_next_window_size_constraints((320.0 * unit, 260.0 * unit), (10000.0, 10000.0))
        # Keep native title-bar movement and border resizing enabled so the
        # gallery can be positioned and sized directly by the user.
        flags = 0
        title = _T("InfHeartOS Component Gallery") + "###AI Studio Component Gallery"
        imgui.set_next_window_bg_alpha(1.0)
        visible, opened = imgui.begin(title, True, flags)
        if visible:
            canvas = self._analytics.canvas
            canvas.unit = unit
            canvas.font = self.app.font_manager.medium_font
            canvas.strong_font = self.app.font_manager.bold_font
            canvas.font_scale = self.app.font_manager.font_scale
            canvas.regions.clear()
            x, y = imgui.get_cursor_screen_pos()
            for index, (key, label) in enumerate((("analytics", _T('Analytics Example')), ("basic", _T('Basic Controls')))):
                if canvas.button("gallery:" + key, Rect(x+index*116*unit,y,108*unit,32*unit),
                                 label, selected=self._view==key, quiet=True):
                    self._view = key
            imgui.dummy((1, 42*unit))
            if self._view == "analytics":
                self._analytics.draw(unit)
            else:
                self._draw_gallery()
        imgui.end()
        # ``opened`` is the close-button state.  Collapsing leaves it true;
        # returning anything derived from ``visible`` would swallow close.
        return bool(opened)
