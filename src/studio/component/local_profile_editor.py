"""Server-backed profile editing with background requests and guarded UI completion."""
from __future__ import annotations

from slimgui import imgui

from ...i18n import _T
from ...logger import logger
from ..account.local_profile import resolve_profile, _nickname, DEFAULT_AVATAR, default_avatar_source
from threading import Thread
from ...timer import Timer
from ..account.auth_session import update_profile, upload_avatar
from ..gui.app.themes import get_theme
from ..gui.avatar_texture import invalidate_avatar_texture
from ..gui.app.style_scopes import push_button_style, push_text_input
from ..gui.tooltip import draw_item_tooltip
from ..gui.widgets import CustomWidgets


class LocalProfileEditor:
    def __init__(self, app):
        self.app = app
        self._profile_key = ""
        self._nickname = ""
        self._message = ""
        self._failed = False
        self.control_rects = {}
        self._busy = False

    def _record(self, name):
        self.control_rects[name] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))

    @staticmethod
    def _button(label, size):
        scope = push_button_style(get_theme().controls.buttons.default)
        try:
            return CustomWidgets.button(label, size)
        finally:
            scope.pop()

    def draw(self, unit):
        self.control_rects.clear()
        profile = resolve_profile(self.app.state)
        if not profile.logged_in:
            self._profile_key = ""
            self._nickname = ""
            self._message = ""
            return
        if self._profile_key != profile.profile_key:
            self._profile_key = profile.profile_key
            self._nickname = profile.display_name
            self._message = ""

        palette = get_theme().palette
        pad = unit(28)
        origin = imgui.get_window_pos()
        width = imgui.get_window_size()[0]
        imgui.set_cursor_screen_pos((origin[0] + pad, origin[1] + unit(20)))
        self.app.font_manager.push_h2_font(max(14, unit(24)))
        imgui.text(_T("Personal profile"))
        self.app.font_manager.pop_font()
        draw_item_tooltip(self.app, _T("Nickname and avatar are synced to your account"),
                          hover_key="account:local-profile")

        self.app.font_manager.push_content_font(max(13, unit(21)))
        try:
            # Leave room for translated Save labels without squeezing the input.
            save_width = max(unit(114), imgui.calc_text_size(_T("Save"))[0] + unit(34))
            field_width = max(unit(120), width - 2 * pad - save_width - unit(16))
            gap = unit(16)
            nickname_width = field_width
            imgui.set_cursor_screen_pos((origin[0] + pad, origin[1] + unit(68)))
            imgui.text_colored(palette.text_muted, _T("Nickname"))
            imgui.set_cursor_screen_pos((origin[0] + pad, origin[1] + unit(98)))
            imgui.begin_disabled(not profile.editable or self._busy)
            scope = push_text_input()
            input_height = max(32.0, unit(48))
            imgui.push_style_var(imgui.StyleVar.FRAME_PADDING,
                                 (unit(14), max(2.0, (input_height - imgui.get_text_line_height()) * 0.5)))
            imgui.set_next_item_width(nickname_width)
            changed, value = imgui.input_text("##LocalProfileNickname", self._nickname)
            imgui.pop_style_var()
            scope.pop()
            self._record("nickname")
            input_min, input_max = self.control_rects["nickname"]
            if changed:
                self._nickname = value
                self._message = ""
            draw_item_tooltip(self.app, _T("2–16 characters: Chinese characters, English letters, digits, - and _"),
                              hover_key="account:nickname")
            imgui.set_cursor_screen_pos((origin[0] + pad + nickname_width + gap, input_min[1]))
            if self._button(_T("Save") + "##LocalProfileSave",
                                     (save_width, input_max[1] - input_min[1])):
                self._save()
            self._record("save")

            imgui.set_cursor_screen_pos((origin[0] + pad, origin[1] + unit(163)))
            if self._button(_T("Change avatar") + "##LocalProfileAvatar", (unit(165), max(32, unit(44)))):
                self._choose_avatar()
            self._record("avatar")
            draw_item_tooltip(self.app, _T("Choose an image; its center is cropped to fit the circular avatar"),
                              hover_key="account:avatar")
            imgui.same_line(spacing=unit(16))
            # A server avatar may be present without a local managed copy;
            # reset must remain available for every non-default portrait.
            has_custom_avatar = bool(profile.custom_avatar or (
                profile.avatar_ref and profile.avatar_ref != DEFAULT_AVATAR
            ))
            imgui.begin_disabled(not has_custom_avatar or self._busy)
            if self._button(_T("Reset avatar") + "##LocalProfileResetAvatar", (unit(205), max(32, unit(44)))):
                self._reset_avatar()
            self._record("reset_avatar")
            imgui.end_disabled()
            imgui.end_disabled()

            message = self._message
            if not profile.editable:
                message = "Account identity is not ready. Refresh your sign-in status and try again."
            if message:
                imgui.set_cursor_screen_pos((origin[0] + pad, origin[1] + unit(222)))
                imgui.push_text_wrap_pos(width - pad)
                imgui.text_colored(palette.danger if self._failed else palette.text_muted, _T(message))
                imgui.pop_text_wrap_pos()
        finally:
            self.app.font_manager.pop_font()

    def _available(self, profile_key):
        if self.app.is_closed() or self.app.should_exit():
            return False
        current = resolve_profile(self.app.state)
        if not current.logged_in or not current.editable or current.profile_key != profile_key:
            self.app.push_warning_message(_T("Account changed. Please choose the avatar or edit the profile again."))
            return False
        return True

    def _start(self, profile_key, *, nickname=None, avatar_path=None, reset=False):
        if self._busy or not self._available(profile_key):
            return
        if nickname is not None:
            try:
                nickname = _nickname(nickname)
                if not nickname:
                    raise ValueError("Enter a valid nickname.")
            except ValueError as error:
                self._message, self._failed = str(error), True
                return
        state = self.app.state
        origin, credential = state.base_url, state.backend_credential
        session_key, revision = credential.fingerprint, state._session_revision
        self._busy = True
        self._message, self._failed = "Saving profile...", False

        def current_session():
            # Preference-backed key / base_url properties are main-thread only;
            # a sign-out or a new key bumps the revision, which is a plain field.
            with state._session_lock:
                return state._session_revision == revision

        def finish(result, error):
            self._busy = False
            if not self._available(profile_key) or not current_session():
                self._message = ""
                return
            try:
                if error is not None:
                    raise error
                previous_avatar = resolve_profile(state).avatar_ref
                state.apply_profile_update(result, request_key=session_key, request_origin=origin,
                                           request_revision=revision)
                profile = resolve_profile(state)
                if nickname is None:
                    invalidate_avatar_texture(profile.avatar_ref, previous_avatar=previous_avatar)
                if nickname is not None:
                    self._nickname = profile.display_name
                self._message, self._failed = ("Nickname saved" if nickname is not None else "Avatar saved"), False
                self.app.push_success_message(_T(self._message))
            except Exception as exc:
                self._message, self._failed = str(exc) or "Profile update failed", True
                logger.warning("Profile update failed (%s)", type(exc).__name__)
            self.app._tag_host_redraw()

        def work():
            result, error = None, None
            try:
                if not current_session():
                    raise RuntimeError("Account changed. Please choose the avatar or edit the profile again.")
                # The endpoint validates `avatar` as an OSS object path: the
                # bundled asset key (`user_status/avatar`) and an empty value
                # are both rejected as an invalid avatar path. Resetting is
                # therefore a real upload of the bundled default portrait; the
                # account ends up pointing at a fresh copy of that image.
                source = default_avatar_source() if reset else avatar_path
                avatar = None
                if source is not None:
                    avatar = upload_avatar(origin, credential, source)
                if not current_session():
                    raise RuntimeError("Account changed. Please choose the avatar or edit the profile again.")
                result = update_profile(origin, credential, nickname=nickname, avatar=avatar)
            except Exception as exc:
                error = exc
            Timer.put(lambda: finish(result, error))

        Thread(target=work, name="ProfileUpdate", daemon=True).start()

    def _save(self):
        self._start(self._profile_key, nickname=self._nickname)

    def _reset_avatar(self):
        self._start(self._profile_key, reset=True)

    def _receive_avatar(self, paths, profile_key):
        if paths:
            self._start(profile_key, avatar_path=str(paths[0]))

    def _choose_avatar(self):
        key = self._profile_key

        def invoke(_context):
            if not self._available(key):
                return
            import bpy
            from ..ops import FileCallbackRegistry
            callback_id = FileCallbackRegistry.register_callback(
                lambda paths: self._receive_avatar(paths, key))
            if not callback_id:
                self.app.push_warning_message(_T("The file picker is busy. Close it and try again."))
                return
            try:
                result = bpy.ops.bas.file_importer(
                    "INVOKE_DEFAULT", callback_id=callback_id,
                    filter_glob="*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.gif")
                if not ({"RUNNING_MODAL", "FINISHED"} & set(result)):
                    raise RuntimeError("Unable to open the file browser")
            except Exception:
                FileCallbackRegistry.unregister_callback(callback_id)
                logger.exception("Cannot open local avatar picker")
                self.app.push_error_message(_T("Unable to open the file browser"))

        self.app.schedule_action(invoke)
