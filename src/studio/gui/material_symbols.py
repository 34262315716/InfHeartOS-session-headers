"""Offline Material Symbols icons for shared Studio controls.

Glyphs use the upstream 24px, FILL=1 variant. The existing shared controls
retain weight 400; mail controls use the confirmed Rounded weight-500 variant
in a separate directory. The 96px white-alpha textures preserve the official
viewBox, proportions and optical padding; callers choose the tint and DPI.
Source SVGs, provenance and the Apache-2.0 license ship beside the textures.
Most controls use Rounded; local recognition, the account menu and training
use Outlined with the same optical size and fill. Prompt optimization uses
its dedicated white-alpha artwork.
"""

from __future__ import annotations

from types import MappingProxyType


MATERIAL_ICON_SIZE = 24.0
MATERIAL_BUTTON_SIZE = 40.0

MATERIAL_ICONS = MappingProxyType({
    "smooth_preview": "material_symbols/bolt",
    "graph": "material_symbols/hub",
    "cards": "material_symbols/grid_view",
    "library": "material_symbols/perm_media",
    "locate": "material_symbols/my_location",
    # What the Agent is doing (agent/visibility/actions.py): operating the
    # computer, pointing something out for the user, running code.
    "agent_control": "material_symbols/ads_click",
    "agent_point": "material_symbols/pan_tool_alt",
    "agent_code": "material_symbols/code",
    "agent_plan": "material_symbols/assignment",
    "agent_team": "material_symbols/groups",
    "fit": "material_symbols/fit_screen",
    # Reference thumbnail size control in generation reference headers.
    "reference_size": "material_symbols/photo_size_select_large",
    "arrange": "material_symbols/dashboard_customize",
    # Navigation rail destinations share one glyph with the window they open.
    "card_pool": "material_symbols/dashboard_customize",
    "world_environment": "material_symbols/vrpano",
    "color_calibration": "material_symbols/invert_colors",
    # Turns a whole viewport surface off (cards, hero bar); Display turns it back on.
    "hide_surface": "material_symbols/visibility_off",
    "properties": "material_symbols/dock_to_right",
    "clear_filters": "material_symbols/filter_alt_off",
    "groups": "material_symbols/folder",
    "enter": "material_symbols/door_open",
    "new": "material_symbols/add_circle",
    "close": "material_symbols/close",
    "back": "material_symbols/arrow_back",
    "forward": "material_symbols/arrow_forward",
    "next": "material_symbols/chevron_right",
    "more": "material_symbols/more_horiz",
    "search": "material_symbols/search",
    "filter": "material_symbols/filter_alt",
    "sort": "material_symbols/sort",
    "ascending": "material_symbols/arrow_upward",
    "descending": "material_symbols/arrow_downward",
    "settings": "material_symbols/tune",
    "account_menu": "material_symbols/menu",
    "campaign": "material_symbols/campaign",
    "book_2": "material_symbols/book_2",
    "prompt_optimize": "prompt/optimize",
    "training": "material_symbols/exercise",
    "edit": "material_symbols/edit",
    "delete": "material_symbols/delete",
    "update": "material_symbols/system_update_alt",
    "download": "material_symbols/download",
    "verified": "material_symbols/verified_user",
    "install": "material_symbols/deployed_code",
    "restart": "material_symbols/restart_alt",
    "copy": "material_symbols/content_copy",
    "save": "material_symbols/save",
    "cover": "material_symbols/image",
    "capture": "material_symbols/photo_camera",
    "link": "material_symbols/link",
    "unlink": "material_symbols/link_off",
    "image": "material_symbols/image",
    "video": "material_symbols/movie",
    "audio": "material_symbols/graphic_eq",
    "model": "material_symbols/view_in_ar",
    # Point clouds (Gaussian Splats): three solid dots, as solid as the other type glyphs; blur_on stays the blur tool's.
    "splat": "material_symbols/scatter_plot",
    # Point cloud shading (Master Move): emission or Principled.
    "point_shading": "material_symbols/light_mode",
    "prepare_model": "material_symbols/deployed_code",
    "tasks": "material_symbols/task_alt",
    "add_link": "material_symbols/add_link",
    # The Agent toolbar: new goal, chat text size, scheduled messages,
    # Agent configuration and conversation history.
    "add": "material_symbols/add",
    "text_size": "material_symbols/format_size",
    "schedule": "material_symbols/schedule",
    "agent_settings": "material_symbols/settings",
    "conversation_history": "material_symbols/forum",
    # Re-check, refresh and restart actions in the Agent configuration.
    "refresh": "material_symbols/refresh",
    # Object rail and selection toolbar menus: add to the library, and the
    # distance a toolbar keeps from what it serves (beside it, above it).
    "library_add": "material_symbols/library_add",
    "gap_beside": "material_symbols/width",
    "gap_above": "material_symbols/height",
    # Toolbar match-size action: scale assets to the active one.
    "match_size": "material_symbols/open_in_full",
    "drag_handle": "material_symbols/drag_indicator",
    "zoom_in": "material_symbols/zoom_in",
    # Asset menus: open the asset in the large viewer.
    "view": "material_symbols/visibility",
    "zoom_out": "material_symbols/zoom_out",
    "expand": "material_symbols/expand_more",
    "collapse": "material_symbols/expand_less",
    "minimize": "material_symbols/remove",
    "restore": "material_symbols/expand_less",
    # Popup windows: fill the screen (and enter Focus Mode) or return to their own rect.
    "window_maximize": "material_symbols/fullscreen",
    "window_unmaximize": "material_symbols/fullscreen_exit",
    "warning": "material_symbols/warning",
    "local_recognition": "material_symbols/dropper_eye",
    "scatter_pick": "material_symbols/dropper_eye",
    "image_edit_brush": "material_symbols/brush",
    "image_edit_eraser": "material_symbols/ink_eraser",
    "image_edit_magic_wand": "material_symbols/auto_fix_high",
    "image_edit_ai": "material_symbols/auto_awesome",
    "image_edit_undo": "material_symbols/undo",
    "image_edit_redo": "material_symbols/redo",
    "image_edit_rotate_left": "material_symbols/rotate_left",
    "image_edit_rotate_right": "material_symbols/rotate_right",
    "image_edit_flip_horizontal": "material_symbols/flip",
    "image_edit_flip_vertical": "material_symbols/flip_vertical",
    "image_edit_crop": "material_symbols/crop",
    "image_edit_marquee": "material_symbols/select",
    "image_edit_lasso": "material_symbols/lasso_select",
    "image_edit_text": "material_symbols/title",
    "image_edit_blur": "material_symbols/blur_on",
    "image_edit_region_mask": "material_symbols/format_paint",
    "material_generation": "generation/material",
    "image_edit_fill": "material_symbols/format_color_fill",
    "image_edit_gradient": "material_symbols/gradient",
    "image_edit_shape": "material_symbols/shapes",
    # Image workspace panel toggles: the layer tree and the context properties.
    "image_edit_layers": "material_symbols/layers",
    "image_edit_properties": "material_symbols/tune",
    "image_edit_layer_visible": "material_symbols/visibility",
    "image_edit_layer_lock": "material_symbols/lock",
    "image_edit_layer_collapsed": "material_symbols/chevron_right",
    "image_edit_layer_mask": "material_symbols/vignette",
    "image_edit_layer_group": "material_symbols/create_new_folder",
    "image_edit_layer_new": "material_symbols/note_add",
    "image_edit_layer_place": "material_symbols/add_photo_alternate",
    "history_backfill": "material_symbols/input",
    "mail_regular": "material_symbols/mail/mail",
    "mail_feedback": "material_symbols/mail/forum",
    "mail_all": "material_symbols/mail/inbox",
    "mail_unread": "material_symbols/mail/mark_email_unread",
    "mail_read": "material_symbols/mail/mark_email_read",
    "mail_archived": "material_symbols/mail/archive",
    "mail_unarchive": "material_symbols/mail/unarchive",
    "mail_compose": "material_symbols/mail/edit_square",
    "mail_refresh": "material_symbols/mail/refresh",
    "mail_send": "material_symbols/mail/send",
    "mail_idea": "material_symbols/mail/lightbulb",
    "mail_bug": "material_symbols/mail/bug_report",
    "mail_other": "material_symbols/mail/auto_awesome",
    "mail_attach": "material_symbols/mail/attach_file",
})


def material_icon(action: str) -> str:
    """Return the stable TexturePool key for a known semantic action.

    Unknown actions raise KeyError so a spelling mistake cannot silently
    replace an unrelated operation with the generic fallback icon.
    """
    return MATERIAL_ICONS[action]
