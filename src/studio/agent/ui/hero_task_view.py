"""One native task surface for a bounded card action and its hero companion."""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable
import time

from slimgui import imgui

from .hero_plan_view import HeroPlanView
from .game_chat_style import ChatMarkdownView, draw_chat_bubble
from .speaker_avatar import speaker_texture
from .slot_visuals import draw_command_slot_visual
from ..roles import active_locale
from ..roles.presentation import HeroPresentation, hero_presentation
from ...gui.app.style_scopes import push_button_selected
from ...gui.app.themes import get_theme
from ...gui.paint import draw_smooth_rect_filled
from ...gui.effects_policy import reduced_motion, animation_time
from ...gui.widgets import CustomWidgets
from ...gui.task_status_text import task_state_text
from ... import task_status
from ....i18n import _T

if TYPE_CHECKING:
    from bpy.types import Context
    from .agent_panel import AgentPanel
    from ..roles.models import TaskJob
    from ..sessions import Session


class HeroTaskView(HeroPlanView):
    def __init__(self, panel: AgentPanel) -> None:
        self.panel = panel
        self.rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self.hidden: set[str] = set()
        self._profile: HeroPresentation | None = None
        self._profile_key: tuple[str, int, str] | None = None
        self._pending_key: tuple[str, int, str] | None = None
        self._text = ChatMarkdownView()
        self._user_text = ChatMarkdownView(user=True)
        self._theme = None
        self._avatar_style = None
        self._observed: tuple[str, str] = ("", "")
        self._cast_until = 0.0
        self._init_plan_view()

    def show(self, job: TaskJob) -> None:
        self.hidden.discard(job.id)

    def _load_profile(self, job: TaskJob) -> None:
        roles = self.panel.service.role_system
        key = (job.id, roles.profile_revision(), active_locale())
        if key == self._profile_key or key == self._pending_key:
            return
        self._pending_key = key
        role_id = str(job.card_task.get("role_id", ""))
        state_id = str(job.card_task.get("role_state_id", ""))

        def load(_context: Context) -> None:
            role = roles.registry.find_role(role_id)
            state = roles.store.load_role_state(state_id) if state_id else None
            self._profile = hero_presentation(role, state, key[2]) if role is not None else None
            self._profile_key = key
            self._pending_key = None

        self.panel.app.schedule_action(load)

    def _button(self, key: str, label: str, action: Callable[[], None], *, selected: bool = False) -> None:
        scope = push_button_selected() if selected else None
        try:
            clicked = CustomWidgets.button(_T(label) + "##HeroTask_" + key, (-1.0, 0.0))
            self.rects[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        finally:
            if scope:
                scope.pop()
        if clicked:
            self.panel.app.schedule_action(lambda _context: action())

    def _bubble(self, text: str, *, user: bool = False) -> None:
        app = self.panel.app
        width = max(1.0, imgui.get_content_region_avail()[0])
        origin = tuple(imgui.get_cursor_screen_pos())
        pad = min(12.0, width * .05)
        view = self._user_text if user else self._text
        height = view.measure(app, text, max(60.0, width - pad * 2)) + pad * 2
        draw_chat_bubble(imgui.get_window_draw_list(), origin,
                         (origin[0] + width, origin[1] + height), user=user, tail=False)
        imgui.set_cursor_screen_pos((origin[0] + pad, origin[1] + pad))
        view.draw(app, text, max(60.0, width - pad * 2))
        imgui.set_cursor_screen_pos((origin[0], origin[1] + height + 8.0))
        imgui.dummy((0.0, 0.0))

    def draw(self, session: Session) -> bool:
        self.rects.clear()
        job = self.panel.hero_tasks.current(session.id)
        if job is None or not self.panel.service.session_matches_current_project(session.id):
            return False
        if job.id in self.hidden:
            self._button("reopen", "View companion task", lambda: self.show(job))
            return False
        if job.card_task.get("schema") == 2:
            return self._draw_plan(job)
        if self._observed[0] == job.id and self._observed[1] != job.status:
            if job.status in {"running", "completed"}:
                self._cast_until = time.monotonic() + .65
        self._observed = (job.id, job.status)
        self._load_profile(job)
        width = imgui.get_content_region_avail()[0]
        if width < 260.0:
            self._avatar(job, horizontal=True)
            self._body(job)
        elif imgui.begin_table("##HeroTaskAndCompanion", 2, imgui.TableFlags.SIZING_STRETCH_PROP):
            try:
                imgui.table_setup_column("Task", imgui.TableColumnFlags.WIDTH_STRETCH)
                imgui.table_setup_column("Companion", imgui.TableColumnFlags.WIDTH_FIXED, 64.0)
                imgui.table_next_column()
                self._body(job)
                imgui.table_next_column()
                self._avatar(job)
            finally:
                imgui.end_table()
        return True

    def _avatar(self, job: TaskJob, *, horizontal: bool = False) -> None:
        profile = self._profile if self._profile_key and self._profile_key[0] == job.id else None
        name = profile.name if profile else _T("Hero")
        avatar = profile.avatar if profile and profile.avatar else "illustrations/agent/avatar"
        size = 52.0
        theme = get_theme()
        if theme is not self._theme:
            self._theme = theme
            self._avatar_style = (theme.controls.buttons.default.fill.normal,
                                  theme.controls.buttons.selected.fill.normal, theme.radius.card)
        clicked = CustomWidgets.invisible_button("##HeroTaskAvatar", (size, size))
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        self.rects["hero"] = (lo, hi)
        dl = imgui.get_window_draw_list()
        normal, active, radius = self._avatar_style
        color = active if job.status == "running" else normal
        draw_smooth_rect_filled(dl, lo, hi, imgui.color_convert_float4_to_u32(color), radius, target="surfaces")
        dl.add_image_rounded(speaker_texture(avatar), (lo[0] + 5, lo[1] + 5),
                             (hi[0] - 5, hi[1] - 5), (0, 0), (1, 1), 0xFFFFFFFF, 21.0)
        if clicked:
            self.panel.app.role_window.request_role(str(job.card_task.get("role_id", "")),
                                                    state_id=str(job.card_task.get("role_state_id", "")))
        if imgui.is_item_hovered():
            imgui.set_tooltip("\n".join(part for part in (profile.title if profile else "", name) if part))
        if horizontal:
            imgui.same_line()
            imgui.text_wrapped(name)
        imgui.text_wrapped(task_state_text(task_status.HERO_STATES.get(job.status, task_status.READY)))

    def _card_row(self, job: TaskJob) -> None:
        """One finite cast accent; reduced-motion mode keeps the same result."""
        origin = tuple(imgui.get_cursor_screen_pos())
        remaining = max(0.0, self._cast_until - animation_time(time.monotonic())) if not reduced_motion() else 0.0
        offset = 8.0 * min(1.0, remaining / .65)
        size = max(28.0, imgui.get_frame_height())
        imgui.dummy((size, size + 8.0))
        draw_command_slot_visual(imgui.get_window_draw_list(), (origin[0], origin[1] + offset),
            (origin[0] + size, origin[1] + size + offset), icon="prompt/camera",
            active=remaining > 0 or job.status == "running")
        imgui.same_line()
        imgui.text_wrapped(_T("Add camera"))

    def _body(self, job: TaskJob) -> None:
        host = self.panel.hero_tasks
        data = job.card_task
        profile = self._profile if self._profile_key and self._profile_key[0] == job.id else None
        self._button("conversation", "Back to conversation", lambda: self.hidden.add(job.id))
        imgui.text_wrapped(_T("Companion task"))
        self._bubble(job.goal, user=True)
        if job.status == "completed":
            self._card_row(job)
            message = profile.completion if profile else ""
            self._bubble(message or _T("The camera is ready. Let us keep creating."))
            imgui.text_wrapped(_T("Created camera"))
            imgui.text_wrapped(_T("Completed by you" if data.get("executed_by") == "user" else "Completed by your hero"))
            for name in data.get("result_names", ()):
                imgui.text_wrapped(str(name))
            self._button("focus", "Select result", lambda: self._select_result(job))
            self._button("reverify", "Verify saved result", lambda: self._verify_result(job))
            if job.last_error:
                imgui.text_wrapped(_T(job.last_error))
            imgui.text_wrapped(_T("You can keep describing the next goal below."))
            return
        if job.status in {"blocked", "cancelled"}:
            self._bubble(_T(job.last_error or str(data.get("error", "")) or "Task cancelled"))
            if job.status == "blocked":
                self._button("retry", "Review and retry", lambda: host.retry(job.id))
                self._button("cancel", "Cancel task", lambda: host.cancel(job.id))
            return
        if job.status == "running":
            self._card_row(job)
            self._bubble(_T("Using Add camera. Waiting for the scene result."))
            return
        if job.status in {"preparing", "paused"}:
            self._bubble(_T(job.last_error or "The card is preparing."))
            self._button("retry", "Review and retry", lambda: host.retry(job.id))
            self._button("cancel", "Cancel task", lambda: host.cancel(job.id))
            return
        mode = str(data.get("mode", "auto"))
        self._button("automatic", "Complete automatically", lambda: host.set_mode(job.id, "auto"),
                     selected=mode == "auto")
        self._button("guided", "Guide me through it", lambda: host.set_mode(job.id, "guided"),
                     selected=mode == "guided")
        greeting = profile.greeting if profile else ""
        self._bubble(greeting or _T("I will help you add a camera at the 3D cursor."))
        if job.last_error:
            imgui.text_wrapped(_T(job.last_error))
        self._card_row(job)
        imgui.text_wrapped(_T("One camera at the captured 3D cursor. No credits required."))
        if mode == "guided":
            imgui.text_wrapped(_T("Use this card yourself, or add a camera in Blender and check the result."))
            self._button("use", "Use this card", lambda: host.enqueue_run(job.id, by_user=True), selected=True)
            self._button("verify", "Check my operation", lambda: host.verify_guided(job.id))
            self._button("run", "Hand over to hero", lambda: host.enqueue_run(job.id))
        else:
            self._button("run", "Start with hero", lambda: host.enqueue_run(job.id), selected=True)
        self._button("cancel", "Cancel task", lambda: host.cancel(job.id))

    def _verify_result(self, job: TaskJob) -> None:
        if self.panel.hero_tasks.verify_result(job.id):
            self._select_result(job)

    def _select_result(self, job: TaskJob) -> None:
        context = self.panel.app.context
        current = self.panel.hero_tasks.current(str(job.card_task.get("session_id", "")))
        if current is None or current.id != job.id or current.status != "completed":
            return
        reason = self.panel.hero_tasks.result_scope_reason(job.id)
        if reason:
            self.panel.app.push_warning_message(_T(reason))
            return
        if int(job.card_task.get("result_scene_uid", job.card_task.get("scene_uid", 0))) != context.scene.session_uid:
            self.panel.app.push_warning_message(_T("Return to the source scene to view this result"))
            return
        uids = set(job.card_task.get("result_uids", ()))
        objects = [obj for obj in context.view_layer.objects if obj.session_uid in uids]
        if not objects:
            self.panel.app.push_warning_message(_T("The result is no longer in this scene"))
            return
        for obj in context.selected_objects:
            obj.select_set(False)
        for obj in objects:
            obj.select_set(True)
        context.view_layer.objects.active = objects[0]
