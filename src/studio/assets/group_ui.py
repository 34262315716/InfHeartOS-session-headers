"""Saved-group presentation shared by the manager and history library."""

from __future__ import annotations

import zipfile

from slimgui import imgui

from ...i18n import _T
from ...utils.asset_group import group_preview_path
from ..gui.asset_drag import asset_drag_source, current_asset_payload
from ..gui.asset_drag_payload import AssetDragPayload, iter_asset_leaves
from ..gui.texture import TexturePool
from ..gui.paint import draw_ellipsized_text
from ..gui.app.themes import get_theme
from ..gui.video_preview import VideoThumbnailCache
from ..gui.widgets import CustomWidgets


def group_preview_texture(path, fallback):
    try:
        preview = group_preview_path(path)
    except (OSError, ValueError, zipfile.BadZipFile):
        return fallback
    return TexturePool.get_preview_tex_id(preview) if preview else fallback


def group_member_payload(asset, index, member):
    return AssetDragPayload(
        media_kind=member["media_kind"], path=member["path"],
        label=member.get("label", ""), source="library",
        asset_id=f"{asset.id}:member:{index}",
        preview_path=member.get("preview_path", ""),
        video_frame=member.get("video_frame", -1),
        video_time=member.get("video_time", -1.0),
        model_structure=member.get("model_structure", ""),
        source_locations=getattr(asset, "source_locations", []),
    )


def draw_group_expand_button(
    asset, service, app, *, compact=False,
    button_size: tuple[float, float] = (0.0, 0.0),
) -> None:
    """Expand one immutable snapshot; each member keeps its own drag source."""
    label = "+" if compact else _T("Expand group")
    if CustomWidgets.button(f"{label}##ExpandGroup", button_size):
        imgui.open_popup("##SavedGroupMembers")
    if not imgui.begin_popup("##SavedGroupMembers"):
        return
    try:
        imgui.text(asset.display_name)
        imgui.text_disabled(_T("Resource group · %d items") % asset.group_count)
        imgui.separator()
        members = service.group_members(asset)
        error = service.group_error(asset)
        if error:
            imgui.text_wrapped(error)
        elif members is None:
            imgui.text_disabled(_T("Loading group members..."))
        else:
            imgui.begin_child("##GroupMembers", (380.0, min(360.0, max(60.0, len(members) * 58.0))))
            try:
                payloads = tuple(group_member_payload(asset, i, member) for i, member in enumerate(members))
                text_color = get_theme().palette.text
                for index, (member, payload) in enumerate(zip(members, payloads)):
                    imgui.push_id(index)
                    try:
                        kind = member["media_kind"]
                        icon = TexturePool.get_tex_id("generation/model" if kind == "model" else "media/new")
                        preview = member.get("preview_path") or (member["path"] if kind == "image" else "")
                        if preview:
                            icon = TexturePool.get_preview_tex_id(preview)
                        elif kind == "video":
                            icon = VideoThumbnailCache.get_tex_id(member["path"], icon)
                        elif kind == "group":
                            icon = group_preview_texture(member["path"], icon)
                        CustomWidgets.invisible_button("##GroupMember", (imgui.get_content_region_avail()[0], 50.0))
                        minimum, maximum = imgui.get_item_rect_min(), imgui.get_item_rect_max()
                        member_hovered = imgui.is_item_hovered()
                        draw_list = imgui.get_window_draw_list()
                        draw_list.add_image(icon, minimum, (minimum[0] + 48.0, minimum[1] + 48.0))
                        draw_ellipsized_text(
                            draw_list, (minimum[0] + 58.0, minimum[1] + 4.0),
                            (maximum[0], minimum[1] + 24.0),
                            member.get("label") or _T(kind.title()), text_color,
                        )
                        draw_list.add_text((minimum[0] + 58.0, minimum[1] + 27.0), imgui.get_color_u32(imgui.Col.TEXT_DISABLED), _T("Resource group" if kind == "group" else kind.title()))
                        asset_drag_source(app, payload, icon, group=f"library-group:{asset.id}", candidates=lambda: payloads)
                        if member_hovered:
                            from ..agent.ui.message_blocks import MessageListView
                            if kind == "video":
                                MessageListView._draw_video_hover_preview(app, member["path"], icon)
                            elif preview:
                                MessageListView._draw_image_hover_preview(app, preview, icon)
                        active_drag = current_asset_payload(app)
                        if active_drag is not None and any(value.asset_id == payload.asset_id for value in iter_asset_leaves(active_drag)):
                            imgui.close_current_popup()
                            break
                    finally:
                        imgui.pop_id()
            finally:
                imgui.end_child()
    finally:
        imgui.end_popup()
