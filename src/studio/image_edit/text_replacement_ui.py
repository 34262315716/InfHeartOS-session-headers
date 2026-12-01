"""Inline vision text recognition and font references within Image Edit."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from ...i18n import _T
from ...utils.image_processor import ImageProcessor
from ..assets.paths import app_data_dir
from ..gui.asset_browser_chrome import draw_browser_button
from ..gui.controls import Button, IconButton
from ..gui.texture import TexturePool
from ..gui.tooltip import request_item_tooltip
from ..gui.widgets import CustomWidgets
from ..image_tools.edit_text_panel import EditTextPanel, TextEditRow
from ..model_services import reverse_selector
from ..ops import FileCallbackRegistry
from .description_input import forget_description_inputs
from .submit import reference_limit
from .text_layer import TextSpec, render_text_layout
from .text_replacement import replacement_prompt

if TYPE_CHECKING:
    from .editor_ui import ImageEditModeUI


def row_input_ident(row: TextEditRow, side: str) -> str:
    """Per-row field ident; shared idents would make every row type into one editor."""
    return f"##Text:{side}:{row.key}"


class TextReplacementPanel:
    def __init__(self, editor: ImageEditModeUI) -> None:
        self.editor = editor
        self.ocr = EditTextPanel()
        self.active = False
        self._source: tuple[str, int, str] | None = None
        self.font_path = ""
        self.style_path = ""
        self._staged_prompt = ""
        self._staged_style = ""

    def identity(self) -> tuple[str, int, str]:
        document = self.editor.document
        return (document.id if document else "", document.revision if document else 0,
                self.editor.session.image_path)

    def close(self) -> None:
        forget_description_inputs(tuple(row_input_ident(row, side) for row in self.ocr.rows
                                        for side in ("before", "after")))
        self.ocr.close()
        self._source = None
        self.font_path = self.style_path = self._staged_prompt = self._staged_style = ""

    def sync(self) -> None:
        source = self.identity()
        if source != self._source:
            self.close()
            self._source = source
            self.ocr.start_inline(source[2], lambda: self.editor.visible and self.identity() == source)

    def _font_sample(self) -> str:
        path = Path(self.font_path)
        if path.suffix.lower() not in (".ttf", ".otf") or not path.is_file():
            raise ValueError("Choose a TTF or OTF font")
        text = "\n".join(after for _, after in self.ocr.get_edit_results() if after.strip())
        text = text or "Aa Bb 0123 无限之心"
        pixels, _ = render_text_layout(TextSpec(text=text, size=48, color=(0, 0, 0, 1)), font_path=str(path))
        # An opaque paper sample remains legible to vision providers that flatten alpha to black.
        alpha = pixels[..., 3:4] / 255.0
        pixels[..., :3] = (pixels[..., :3] * alpha + 255 * (1 - alpha)).astype('uint8')
        pixels[..., 3] = 255
        root = app_data_dir() / "image-edit-font-samples"
        root.mkdir(parents=True, exist_ok=True)
        output = root / (sha256(pixels.tobytes()).hexdigest() + ".png")
        if not output.exists() and not ImageProcessor._save_straight_rgba_array(str(output), pixels):
            raise OSError("Unable to write PNG")
        return str(output)

    def choose_style(self, *, font: bool) -> None:
        editor, source = self.editor, self.identity()

        def receive(paths: list[str]) -> None:
            if not editor.visible or self.identity() != source or not paths:
                return
            previous = self.font_path, self.style_path
            try:
                if font:
                    self.font_path = paths[0]
                    self.style_path = self._font_sample()
                elif ImageProcessor.get_image_size(paths[0]):
                    self.font_path, self.style_path = "", paths[0]
                else:
                    raise ValueError("Source image is unavailable")
                editor._error = ""
            except (OSError, ValueError, RuntimeError) as error:
                self.font_path, self.style_path = previous
                editor._error = _T(str(error))

        callback = FileCallbackRegistry.register_callback(receive)
        if not callback:
            editor._error = _T("The file picker is busy. Close it and try again.")
            return
        try:
            bpy.ops.bas.file_importer("INVOKE_DEFAULT", callback_id=callback,
                filter_glob="*.ttf;*.otf" if font else "*.png;*.jpg;*.jpeg;*.webp")
        except (RuntimeError, TypeError, ValueError):
            FileCallbackRegistry.unregister_callback(callback)
            raise

    def stage(self) -> None:
        editor = self.editor
        if self._source != self.identity():
            raise ValueError("The image document changed after the request was prepared")
        if editor.session.uploadable_layers:
            raise ValueError("Disable AI regions before replacing text in the whole image")
        style = self._font_sample() if self.font_path else self.style_path
        references = [path for path in editor.session.reference_paths if path != self._staged_style]
        owns_style = bool(style and style not in references)
        if style:
            if not Path(style).is_file():
                raise ValueError("Source image is unavailable")
            if style not in references:
                references.append(style)
        if 1 + len(references) > reference_limit(editor.session.model_name):
            raise ValueError("Reference limit reached")
        prompt = replacement_prompt(self.ocr.get_edit_results(),
                                    style_reference=references.index(style) + 2 if style else 0)
        old = editor.session.global_prompt
        if self._staged_prompt and self._staged_prompt in old:
            old = old.replace(self._staged_prompt, "", 1).strip()
        editor.session.global_prompt = (old + "\n\n" + prompt).strip()
        editor.session.reference_paths[:] = references
        self._staged_prompt, self._staged_style = prompt, style if owns_style else ""
        self.style_path = style
        editor._error = ""
        editor._select_workspace_tool("ai")

    def remove_row(self, row: TextEditRow) -> None:
        self.ocr.rows[:] = [kept for kept in self.ocr.rows if kept is not row]
        forget_description_inputs((row_input_ident(row, "before"), row_input_ident(row, "after")))

    def draw(self, unit: float, width: float, height: float) -> None:
        self.sync()
        editor = self.editor
        label = "Recognizing…" if self.ocr.loading else "Recognize text"
        imgui.begin_disabled(self.ocr.loading or editor.__dict__.get("training_offline", False))
        if Button(editor._secondary_button_style(), "##RecognizeImageText").size(width, height).render(_T(label)):
            self.ocr.recognize(editor.app)
        imgui.end_disabled()
        if imgui.is_item_clicked(imgui.MouseButton.RIGHT):
            reverse_selector.request(editor.app,
                (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())),
                description="Choose the visual model used for text recognition.")
        request_item_tooltip(_T("OCR uses the selected vision model and is billed by that service") + " · " +
                             _T("Right-click to choose vision model"))
        gap = imgui.get_style().item_spacing[0]
        header = 26 * unit
        removed: TextEditRow | None = None
        for index, row in enumerate(self.ocr.rows):
            # Rows are keyed by identity: each input keeps its own editor (cursor, IME preedit, undo).
            imgui.push_id(row.key)
            if draw_browser_button("##TextEnabled", _T("Text {index}").format(index=index + 1),
                                   max(1.0, width - header - gap), unit=unit, active=row.enabled, height=26):
                row.enabled = not row.enabled
            imgui.same_line(0.0, gap)
            if IconButton(editor._secondary_icon_style(), "##TextDelete").size(header, header).render("common/actions/delete"):
                removed = row
            request_item_tooltip(_T("Delete this text"))
            imgui.text_disabled(_T("Recognized text"))
            _, row.original = editor._styled_multiline(row_input_ident(row, "before"), row.original,
                                                       (width, 50 * unit), _T("Before"))
            imgui.text_disabled(_T("Replacement text"))
            _, row.replacement = editor._styled_multiline(row_input_ident(row, "after"), row.replacement,
                                                          (width, 50 * unit), _T("After"))
            imgui.pop_id()
        if removed is not None:
            self.remove_row(removed)
        if Button(editor._secondary_button_style(), "##AddReplacement").size(width, height).render(_T("Add a new row")):
            self.ocr.rows.append(TextEditRow())
        for index, (font, label) in enumerate(((True, "Font file"), (False, "Font reference"))):
            if index:
                imgui.same_line()
            if Button(editor._secondary_button_style(), "##TextStyle:" + str(font)).size((width - gap) / 2, height).render(_T(label)):
                editor._schedule_action("text-font-reference", lambda f=font: self.choose_style(font=f))
        if self.style_path:
            texture = TexturePool.get_preview_tex_id(self.style_path)
            if texture:
                tex = TexturePool.get_tex(texture)
                if tex is not None:
                    start = imgui.get_cursor_screen_pos()
                    CustomWidgets.draw_fitted_image(imgui.get_window_draw_list(), texture, start,
                        (start[0] + width, start[1] + 80 * unit), tex.width, tex.height, 4 * unit)
                    imgui.dummy((width, 80 * unit))
            if Button(editor._secondary_button_style(), "##ClearFontReference").size(width, height).render(_T("Clear font reference")):
                self.font_path = self.style_path = ""
        imgui.begin_disabled(not self.ocr.get_edit_results())
        if draw_browser_button("##PrepareTextReplace", _T("Prepare replacement"), width, unit=unit, tone="primary"):
            try:
                self.stage()
            except (OSError, RuntimeError, ValueError) as error:
                editor._error = _T(str(error))
        imgui.end_disabled()
