"""Read-only conversation references using the composer's projection and previews."""

from __future__ import annotations

from slimgui import imgui

from .attachment_mentions import AttachmentMentionEditor
from .attachment_badge import attachment_badge_span, draw_attachment_badge
from ..attachment_inputs import PendingAttachment, pending_attachment_payload
from ..text_selection import SelectionDocument, SelectionRun
from ...core.prompt_wrap import visual_line_ranges
from ...gui.asset_drag import asset_drag_source, get_asset_drag
from ...gui.texture import TexturePool
from ...gui.widgets import mouse_hovering_rect


def reference_items(blocks):
    """Freeze metadata only; no file loading or model conversion during drawing."""
    return tuple(PendingAttachment(
        path=block.path, name=block.name, id=block.attachment_id,
        preview_path=getattr(block, "preview_path", ""),
        source_object=getattr(block, "source_object", ""),
        source_asset_id=getattr(block, "source_asset_id", ""),
        video_frame=getattr(block, "video_frame", -1),
        video_time=getattr(block, "video_time", -1.0),
        model_structure=getattr(block, "model_structure", ""),
        source_locations=getattr(block, "source_locations", ()),
        local_reference=block.local_reference,
        display_classification=getattr(block, "display_classification", ("", "")),
    ) for block in blocks if getattr(block, "attachment_id", "") and getattr(block, "path", ""))


def selection_document(projection, lines, line_height, measure):
    """Map display-only spacing/wraps to readable, indivisible references."""
    display = projection.display_text
    mapping = [0] * (len(display) + 1)
    chunks, spans = [], []
    source = offset = 0
    line_breaks = {token.display_start for token in projection.line_breaks}
    for token in projection.tokens:
        ordinary = "".join(display[index] for index in range(source, token.display_start) if index not in line_breaks)
        chunks.append(ordinary)
        for index in range(source, token.display_start + 1):
            mapping[index] = offset
            if index < token.display_start and index not in line_breaks:
                offset += 1
        label = token.label.replace("\u00a0", " ")
        chunks.append(label)
        start, end = attachment_badge_span(projection, token)
        spans.append((start, end, offset, offset + len(label)))
        for index in range(token.display_start, token.display_end):
            mapping[index] = offset
        offset += len(label)
        mapping[token.display_end] = offset
        source = token.display_end
    chunks.append("".join(display[index] for index in range(source, len(display)) if index not in line_breaks))
    for index in range(source, len(display) + 1):
        mapping[index] = offset
        if index < len(display) and index not in line_breaks:
            offset += 1
    runs = []
    for row, (start, end) in enumerate(lines):
        cursor = start
        def ordinary(lo, hi):
            if lo < hi:
                left = measure(display[start:lo])
                advances = tuple(measure(display[start:i]) - left for i in range(lo, hi + 1))
                runs.append(SelectionRun(mapping[lo], mapping[hi], left, row * line_height, line_height, advances))
        for lo, hi, copy_lo, copy_hi in spans:
            if lo >= end or hi <= start:
                continue
            ordinary(cursor, max(cursor, lo))
            left = measure(display[start:max(start, lo)])
            right = measure(display[start:min(end, hi)])
            runs.append(SelectionRun(copy_lo, copy_hi, left, row * line_height, line_height, (0.0, right - left), True))
            cursor = min(end, hi)
        ordinary(cursor, end)
    return SelectionDocument("".join(chunks), tuple(runs))


class MessageReferencesView:
    """History can preview/drag a reference, but can never move or edit its text."""

    def __init__(self):
        self.editor = AttachmentMentionEditor()
        self._signature = None
        self._lines = ()
        self._badges_by_row = {}
        self._height = 0.0
        self._token_rects = ()
        self._badge_rects = ()
        self._items_signature = None
        self._compact_signature = None
        self._compact_width = None
        self.selection = SelectionDocument("", ())

    def prepare(self, raw_text, blocks, width):
        # Language changes can alter the short type label. Reuse the editor to
        # keep ordinals stable, then cache expensive wrapping by rendered text.
        items_signature = tuple((id(block), getattr(block, "attachment_id", ""), getattr(block, "path", ""),
                                 block.local_reference.get("kind"), block.local_reference.get("label"),
                                 getattr(block, "display_classification", ("", ""))) for block in blocks)
        if items_signature != self._items_signature:
            self._items_signature = items_signature
            self.editor.set_items(reference_items(blocks))
        else:
            # set_items also refreshes translated kind labels without loading files.
            self.editor.set_items(self.editor.items)
        signature = (raw_text, tuple(self.editor.labels.items()), width, imgui.get_font(), imgui.get_font_size())
        if signature != self._signature:
            self._signature = signature
            self.editor._wrap_width = max(1.0, width)
            projection = self.editor.project(raw_text)
            self.editor.projection = projection
            self._lines, badges = self.editor.visual_geometry()
            self._badges_by_row = {}
            for token, row, left, right in badges:
                self._badges_by_row.setdefault(row, []).append((token, left, right))
            self._height = max(1, len(self._lines)) * imgui.get_text_line_height()
            self.selection = selection_document(projection, self._lines, imgui.get_text_line_height(),
                                                lambda value: imgui.calc_text_size(value)[0])
        return self._height

    def prepare_compact(self, raw_text, blocks, maximum):
        """Fit the bubble to displayed glyphs and atomic mention badges."""
        blocks = tuple(blocks)
        candidate = min(maximum, self._compact_width or maximum)
        height = self.prepare(raw_text, blocks, candidate)
        signature = (raw_text, self._items_signature, tuple(self.editor.labels.items()),
                     maximum, imgui.get_font(), imgui.get_font_size())
        if signature == self._compact_signature:
            return candidate, height
        if candidate != maximum:
            self.prepare(raw_text, blocks, maximum)
        extent = max((run.x + (run.advances[-1] if run.advances else 0.0)
                      for run in self.selection.runs), default=0.0)
        width = min(maximum, max(60.0, extent + 2.0))
        height = self.prepare(raw_text, blocks, width)
        self._compact_signature, self._compact_width = signature, width
        return width, height

    def draw(self, app, *, key="", source_list_id="", on_hover=None, text_color=None,
             user=False, selection_controller=None, selection_key=None):
        origin = tuple(imgui.get_cursor_screen_pos())
        cursor = tuple(imgui.get_cursor_pos())
        dl = imgui.get_window_draw_list()
        projection = self.editor.projection
        line_height = imgui.get_text_line_height()
        token_rects = []
        badge_rects = []
        hovered_item = None
        exclusions = []
        self.editor.hovered_attachment_id = ""
        width = max(1.0, self.editor._wrap_width)
        dl.push_clip_rect(origin, (origin[0] + width, origin[1] + self._height), True)
        try:
            for row, (start, end) in enumerate(self._lines):
                top = origin[1] + row * line_height
                color = (imgui.color_convert_float4_to_u32(text_color) if text_color is not None
                         else imgui.get_color_u32(imgui.Col.TEXT))
                dl.add_text((origin[0], top), color, projection.display_text[start:end])
                for token, left_offset, right_offset in self._badges_by_row.get(row, ()):
                    left = origin[0] + left_offset
                    right = min(origin[0] + width, origin[0] + right_offset)
                    pmin, pmax = (left, top), (right, top + line_height)
                    if right <= left:
                        continue
                    item = self.editor._item_for_identity(token.binding_id)
                    is_hovered = mouse_hovering_rect(pmin, pmax) and get_asset_drag(app).payload is None
                    selecting = selection_controller is not None and selection_controller.state.dragging
                    offset = self.editor._badge_offsets[token.raw_start]
                    slot_rect, text_rect = draw_attachment_badge(
                        dl, pmin, pmax, projection.display_text[token.label_start:token.label_end],
                        item.media_kind if item else "file", text_offset=offset, hovered=is_hovered and not selecting,
                        user=user)
                    # The label belongs to text selection; only its type icon
                    # initiates an asset drag in selectable conversation text.
                    hit_min, hit_max = slot_rect if selection_controller is not None else (pmin, pmax)
                    exclusions.append((hit_min, hit_max))
                    imgui.set_cursor_screen_pos(hit_min)
                    clicked = imgui.invisible_button(f"##history_ref_{key}_{token.raw_start}_{row}",
                                                    (max(1.0, hit_max[0] - hit_min[0]), max(1.0, hit_max[1] - hit_min[1])))
                    if item is not None:
                        if clicked and item.local_reference and not selecting and get_asset_drag(app).payload is None:
                            app.local_references.focus(item.local_reference)
                        if not selecting and (imgui.is_item_active() or imgui.is_item_clicked(imgui.MouseButton.LEFT)):
                            payload = pending_attachment_payload(item, source_list_id)
                            if payload is not None:
                                visual = item.preview_path or (item.path if item.media_kind == "image" else "")
                                asset_drag_source(app, payload, TexturePool.get_tex_id(visual) if visual else 0)
                        if is_hovered and not selecting:
                            hovered_item = item
                            self.editor.hovered_attachment_id = token.binding_id
                            imgui.set_mouse_cursor(imgui.MouseCursor.HAND)
                    badge_rects.append((token, slot_rect, text_rect))
                    token_rects.append((token, pmin, pmax))
        finally:
            dl.pop_clip_rect()
        self._token_rects = tuple(token_rects)
        self._badge_rects = tuple(badge_rects)
        if selection_controller is not None:
            selection_controller.interact(selection_key, self.selection, origin, width, self._height,
                                          exclusions=exclusions, enabled=get_asset_drag(app).payload is None)
            selection_controller.paint(selection_key, self.selection, origin)
        imgui.set_cursor_pos(cursor)
        imgui.dummy((width, self._height))
        if hovered_item is not None and not (selection_controller and selection_controller.state.dragging):
            if hovered_item.local_reference:
                app.local_references.hover(hovered_item.local_reference)
            if on_hover is not None:
                on_hover(app, hovered_item)
            else:
                self.editor._draw_attachment_hover(app, hovered_item)
