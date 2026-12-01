"""Mail attachment selection and draft rows; HTTP remains with the send workers."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from slimgui import imgui

from ...utils.clipboard import ClipboardContent, read_clipboard
from ..account.feedback_attachment_upload import FeedbackAttachmentError, FeedbackSelectedFile, select_feedback_files
from ..assets.paths import app_data_dir
from ..gui.components.attachment_draft import AttachmentDraftItem, AttachmentDraftView
from ..gui.components.mail_controls import MailAttach
from ..gui.hover_media import draw_media_hover, media_from_path
from ..gui.material_symbols import material_icon
from ..gui.tooltip import HoverRect
from ...i18n import _T
from .feedback_clipboard import select_clipboard_files

if TYPE_CHECKING:
    from ..gui.components.mail_controls import MailControls
    from ..panels.app import AIStudio
    from .feedback_file_dialogs import FeedbackFileDialogs
    from .feedback_mail import FeedbackMailController


@dataclass(frozen=True)
class _AttachmentPaste:
    scope: str
    owner: tuple[str, int, str]
    content: ClipboardContent


class FeedbackAttachmentEditor:
    def __init__(self, app: AIStudio, feedback: FeedbackMailController, dialogs: FeedbackFileDialogs) -> None:
        self.app = app
        self.feedback = feedback
        self.dialogs = dialogs
        self.regions: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self._pastes: deque[_AttachmentPaste] = deque()
        self._view = AttachmentDraftView()
        self._draw_files: tuple[FeedbackSelectedFile, ...] = ()
        self._items: tuple[AttachmentDraftItem, ...] = ()

    def capture_paste(self, scope: str, input_id: str, *, enabled: bool) -> bool:
        """Mirror the Agent composer: native text paste stays native unless files win."""
        io = imgui.get_io()
        if (not enabled or imgui.get_active_id() != imgui.get_id(input_id)
                or not (io.key_ctrl or io.key_super)
                or not imgui.is_key_pressed(imgui.Key.KEY_V, repeat=False)):
            return False
        content = read_clipboard()
        if not (content.file_paths or content.image_bytes):
            return False
        self._pastes.append(_AttachmentPaste(scope, self._owner(), content))
        return True

    def _owner(self) -> tuple[str, int, str]:
        return self.feedback.owner_key, self.app.state._session_revision, self.app.state.base_url

    def apply_pastes(self) -> None:
        """Materialize only after rechecking the account and the selected draft."""
        while self._pastes:
            paste = self._pastes.popleft()
            existing = self._files(paste.scope)
            if existing is None or paste.owner != self._owner():
                continue
            directory = app_data_dir() / "feedback_mail" / "clipboard" / sha256(paste.owner[0].encode()).hexdigest()
            try:
                files = select_clipboard_files(paste.content, directory, existing)
            except (FeedbackAttachmentError, ValueError) as exc:
                self.app.push_error_message(_T(str(exc)))
                continue
            self._set_files(paste.scope, files)

    def shutdown(self) -> None:
        self._pastes.clear()
        self._view.reset()

    def _files(self, scope: str) -> tuple[FeedbackSelectedFile, ...] | None:
        form, tickets = self.feedback.form, self.feedback.tickets
        if scope == "compose:" + form.kind and not form.busy:
            return form.attachments
        if scope == "reply:" + str(tickets.selected_id) and not tickets.busy("reply"):
            return tickets.reply_files
        return None

    def _set_files(self, scope: str, files: tuple[FeedbackSelectedFile, ...]) -> None:
        if scope.startswith("compose:"):
            self.feedback.form.attachments = files
            self.feedback.form.message = ""
            self.feedback.form.failed = False
        else:
            tickets = self.feedback.tickets
            tickets.reply_attachments[tickets.selected_id] = files
            tickets.errors.pop("reply", None)
            tickets.reply_message = ""

    def choose(self, scope: str) -> None:
        if self._files(scope) is None:
            return
        owner = self.feedback.owner_key, self.app.state._session_revision, self.app.state.base_url

        def selected(paths: tuple[Path, ...]) -> None:
            existing = self._files(scope)
            if existing is None or owner != (self.feedback.owner_key, self.app.state._session_revision, self.app.state.base_url):
                return
            try:
                files = select_feedback_files(paths, existing)
            except (FeedbackAttachmentError, ValueError) as exc:
                self.app.push_error_message(_T(str(exc)))
                return
            self._set_files(scope, files)

        self.dialogs.choose(selected)

    def remove(self, scope: str, identity: str) -> None:
        files = self._files(scope)
        if files is not None:
            self._set_files(scope, tuple(item for item in files if str(item.path) != identity))

    @staticmethod
    def attach_action(scope: str, files: tuple[FeedbackSelectedFile, ...], *, enabled: bool) -> MailAttach:
        """Describe the icon-only add action the owner places before its send button."""
        label = _T("Add attachments") + (f" ({len(files)}/10)" if files else "")
        return MailAttach(scope + ":add", material_icon("mail_attach"),
                          label + "\n" + _T("Paste images or files into the message box"),
                          enabled and len(files) < 10)

    def draw(self, scope: str, files: tuple[FeedbackSelectedFile, ...], controls: MailControls, *, unit: float, enabled: bool,
             height: float | None = None) -> tuple[str, ...]:
        """Draw selected draft cards and return the keys the user removed."""
        self.regions.clear()
        width = imgui.get_content_region_avail()[0]
        if self._draw_files != files:
            self._draw_files = files
            self._items = tuple(AttachmentDraftItem(str(item.path), item.file_name, item.size_label,
                                                    media_from_path(str(item.path), title=item.file_name)) for item in files)
        shown = True
        removals: tuple[str, ...] = ()
        bounded = height is not None and bool(files)
        if bounded:
            shown = imgui.begin_child("##DraftFiles:" + scope, (width, max(1., height)),
                                     imgui.ChildFlags.NONE, imgui.WindowFlags.NO_BACKGROUND)
        try:
            if shown:
                removals = self._view.draw(self.feedback.owner_key + ":" + scope, self._items, controls,
                                           width=imgui.get_content_region_avail()[0], unit=unit, enabled=enabled,
                                           player=self.app.video_preview)
                self.regions.update(self._view.regions)
        finally:
            if bounded:
                imgui.end_child()
        hovered = self._view.hovered
        if hovered is not None:
            draw_media_hover(self.app, hovered.media, anchor=HoverRect(hovered.lo, hovered.hi))
        return removals
