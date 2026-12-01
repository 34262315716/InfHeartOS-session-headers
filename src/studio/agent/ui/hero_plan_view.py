"""Native projection of durable multi-step tasks; actions run on the modal queue."""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable
import time

from slimgui import imgui

from .speaker_avatar import speaker_texture
from ..runtime.companion_talk import dialogue_speech_origin
from ...component.card_library import card_icon
from .slot_visuals import draw_command_slot_visual
from ...gui.app.themes import get_theme
from ...gui.app.style_scopes import push_button_selected
from ...gui.effects_policy import reduced_motion
from ...gui.paint import draw_smooth_rect_filled
from ...gui.widgets import CustomWidgets
from ...gui.task_status_text import task_state_text
from ... import task_status
from ....i18n import _T
from ....i18n.translations.squad_modes import CONTEXT as SQUAD_MODE_TCTX

if TYPE_CHECKING:
    from bpy.types import Context
    from ..roles.models import TaskJob


# The plan page names a preparing task by what it waits for: the inputs its steps need.
_STATUS = {**task_status.HERO_STATES, "preparing": task_status.NEEDS_INPUT}


class HeroPlanView:
    def _init_plan_view(self) -> None:
        self._talk_draft = ""
        self._talk_target = ""
        self._manual_note = ""
        self._plan_job_id = ""
        self._retained: set[str] = set()
        self._expanded_dialogue = False
        self._plan_observed: tuple = ()
        self._plan_cast_until = 0.0
        self._settlement_pending: set[str] = set()
        self._squad_repair_key: tuple[str, str, str] | None = None

    def _draw_plan(self, job: TaskJob) -> bool:
        if self._plan_job_id != job.id:
            self._plan_job_id = job.id
            self._talk_draft = self._manual_note = ""
            self._talk_target = ""
        step = self.panel.hero_tasks.current_step(job.id)
        token = (job.id, step.get("execution_key"), step.get("status"))
        if self._plan_observed and self._plan_observed != token and step.get("status") in {"running", "completed"}:
            self._plan_cast_until = time.monotonic() + .6
        self._plan_observed = token
        talk = self.panel.companion_talk
        talk.busy = bool(imgui.get_io().want_text_input or imgui.is_mouse_dragging(0))
        start = tuple(imgui.get_cursor_screen_pos())
        avail = tuple(imgui.get_content_region_avail())
        self.panel.app.card_workspace.register_task_drop_target("task:" + job.id, start,
            (start[0] + avail[0], start[1] + max(80.0, avail[1])), job_id=job.id, step_id=str(step.get("id", "")))
        visible = imgui.is_rect_visible((max(1, avail[0]), max(1, min(80, avail[1]))))
        if avail[0] < 260:
            self._squad(job, horizontal=True)
            self._plan_body(job, step)
        else:
            height = max(1, avail[1])
            gap = imgui.get_style().item_spacing[0]
            imgui.begin_child("##HeroSquadTask", (max(1, avail[0] - 68 - gap), height), imgui.ChildFlags.NONE)
            try:
                self._plan_body(job, step)
            finally:
                imgui.end_child()
            imgui.same_line()
            imgui.begin_child("##HeroSquadRail", (68, height), imgui.ChildFlags.NONE)
            try:
                self._squad(job)
            finally:
                imgui.end_child()
        if (visible and job.status in {"completed", "cancelled"}
                and not job.card_task.get("settlement_notified") and job.id not in self._settlement_pending):
            self._settlement_pending.add(job.id)
            def acknowledge(_context: Context) -> None:
                if not self.panel.hero_tasks.update_metadata(job.id, "settlement_notified", True):
                    self._settlement_pending.discard(job.id)
            self.panel.app.schedule_action(acknowledge)
        return True

    def _squad(self, job: TaskJob, *, horizontal: bool = False) -> None:
        step = self.panel.hero_tasks.current_step(job.id)
        profiles = self.panel.companion_talk.profiles()
        theme = get_theme()
        if theme is not self._theme:
            self._theme = theme
            self._avatar_style = (theme.controls.buttons.default.fill.normal,
                                  theme.controls.buttons.selected.fill.normal, theme.radius.card)
        normal, active, radius = self._avatar_style
        available = imgui.get_content_region_avail()[0]
        spacing = imgui.get_style().item_spacing[0]
        columns = max(1, int((available + spacing) // (52 + spacing)))
        for index, profile in enumerate(profiles):
            if horizontal and index % columns:
                imgui.same_line()
            working = profile.state_id == step.get("role_state_id") and step.get("status") == "running"
            clicked = CustomWidgets.invisible_button("##Squad_" + profile.state_id, (52, 52))
            lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
            self.rects["hero:" + profile.state_id] = (lo, hi)
            draw = imgui.get_window_draw_list()
            draw_smooth_rect_filled(draw, lo, hi, imgui.color_convert_float4_to_u32(active if working else normal), radius, target="surfaces")
            draw.add_image_rounded(speaker_texture(profile.avatar or "illustrations/agent/avatar"),
                (lo[0]+5, lo[1]+5), (hi[0]-5, hi[1]-5), (0,0), (1,1), 0xFFFFFFFF, 21)
            self.panel.app.card_workspace.register_task_drop_target("hero:"+profile.state_id, lo, hi,
                job_id=job.id, step_id=str(step.get("id", "")), executor_hero_id=profile.role_id,
                executor_state_id=profile.state_id)
            if imgui.is_item_hovered():
                imgui.set_tooltip(profile.title + "\n" + profile.name + "\n" + _T("Click to speak; drop a card to assign it"))
            if clicked:
                self._talk_target = profile.state_id
                self._expanded_dialogue = True
            if not horizontal:
                imgui.text_wrapped(profile.name)
                if working:
                    imgui.text_wrapped(task_state_text(task_status.WORKING))
                imgui.spacing()

    def _plan_body(self, job: TaskJob, step: dict) -> None:
        host = self.panel.hero_tasks
        self._button("conversation", "Back to conversation", lambda: self.hidden.add(job.id))
        self._bubble(job.goal, user=True)
        steps = job.card_task.get("steps", ())
        done = sum(item.get("status") == "completed" for item in steps)
        imgui.text_wrapped(_T("Squad task") + f" · {done}/{len(steps)} · " + task_state_text(_STATUS.get(job.status, job.status)))
        imgui.progress_bar(done/max(1, len(steps)), (-1, 5), "")
        opened, _ = imgui.collapsing_header(_T("Steps and outputs") + "##CompanionSteps")
        if opened:
            for index, item in enumerate(steps):
                label = f"{index+1}. {_T(item['title'])} · {task_state_text(_STATUS.get(item['status'], item['status']))}"
                imgui.text_wrapped(label)
                if item.get("output", {}).get("summary"):
                    imgui.text_wrapped(str(item["output"]["summary"]))
        self._live_speech(job)
        if job.status not in {"completed", "cancelled"}:
            mode = job.card_task.get("mode", "auto")
            self._mode_controls(job, mode)
            if job.card_task.get("pending_mode"):
                imgui.text_wrapped(_T("The mode changes after the current request finishes."))
            self._plan_card(job, step)
            if job.last_error:
                imgui.text_wrapped(_T(job.last_error))
            status = job.status
            if step.get("confirmation_required") and status in {"ready", "guiding"}:
                imgui.text_wrapped(_T("This step waits for your confirmation before continuing."))
            if (step.get("kind") == "manual" or step.get("review_required")) and status == "guiding":
                imgui.text_wrapped(_T("Complete this step, then describe what you checked. This is recorded as your confirmation."))
                _, self._manual_note = imgui.input_text_multiline("##ManualNote", self._manual_note, (-1, 70), imgui.InputTextFlags.WORD_WRAP)
                if self._manual_note.strip():
                    note = self._manual_note
                    self._button("manual", "Confirm my result", lambda: host.confirm_manual(job.id, note), selected=True)
            elif status in {"ready", "guiding"}:
                user_only = step.get("kind") in {"prompt", "preset"}
                if user_only:
                    imgui.text_wrapped(_T("This card prepares your draft. Review it before sending."))
                elif mode == "guided":
                    imgui.text_wrapped(_T("Review this card and its inputs. Use it yourself, or hand this step to your hero."))
                if mode == "guided" or user_only:
                    self._button("use", "Use this card", lambda: host.enqueue_run(job.id, by_user=True), selected=True)
                if not user_only:
                    self._button("run", "Hand over to hero" if mode=="guided" else "Start with hero", lambda: host.enqueue_run(job.id), selected=mode=="auto")
                self._input_controls(job)
            elif status in {"preparing", "blocked", "partial", "failed"}:
                self._button("inputs", "Use current selection as inputs", lambda: host.supply_inputs(job.id))
                self._button("retry", "Review and retry", lambda: host.retry(job.id))
                self._button("library", "Choose a card", lambda: self.panel.app.card_workspace.open_library())
            elif status == "uncertain":
                imgui.text_wrapped(_T("The previous request is unresolved. Check its status before submitting again."))
                self._button("retry", "Check previous request", lambda: host.retry(job.id))
            elif status == "paused":
                self._button("resume", "Resume task", lambda: host.resume(job.id), selected=True)
            elif status == "approval":
                imgui.text_wrapped(_T("Review the existing cost or tool approval to continue."))
                self._button("approval", "View approval", lambda: self._open_activity(job, step))
            self._task_controls(job)
            if job.card_task.get("pause_requested"):
                imgui.text_wrapped(_T("The current request will finish; the next step will wait."))
        else:
            imgui.text_wrapped(_T("Verified results" if job.status=="completed" else "Task cancelled"))
            if job.last_error:
                imgui.text_wrapped(_T(job.last_error))
            experience = job.card_task.get("experience_awarded", 0)
            if isinstance(experience, (int, float)) and experience > 0:
                imgui.text_wrapped(_T("Experience earned: +%.0f") % experience)
                self.rects["experience"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        for index, result_id in enumerate(job.card_task.get("result_ids", ())):
            self._button("result:"+result_id, _T("View result") + f" {index+1}",
                         lambda identifier=result_id: self.panel.app.card_workspace.results_ui.open(identifier))
        if job.status == "completed":
            for state_id in job.card_task.get("temporary_hero_state_ids", ()):
                if state_id not in self._retained and state_id not in self.panel.companion_talk.retained_state_ids:
                    self._button("retain:"+state_id, "Keep this new companion", lambda state_id=state_id: self._retain(job, state_id))
        self._squad_controls(job, step)
        self._dialogue(job)

    def _mode_controls(self, job: TaskJob, mode: str) -> None:
        width = max(1, (imgui.get_content_region_avail()[0] - imgui.get_style().item_spacing[0]) * .5)
        self._compact_button("automatic", "Automatic", lambda: self.panel.hero_tasks.set_mode(job.id, "auto"), width, selected=mode=="auto")
        imgui.same_line()
        self._compact_button("guided", "Guided", lambda: self.panel.hero_tasks.set_mode(job.id, "guided"), width, selected=mode=="guided")

    def _compact_button(self, key: str, label: str, action: Callable[[], None],
                        width: float, *, selected: bool = False) -> None:
        scope = push_button_selected() if selected else None
        try:
            # Automatic / Guided read as squad modes, not the Studio's "Automatic" (自动).
            text = _T(label, SQUAD_MODE_TCTX) if key in {"automatic", "guided"} else _T(label)
            clicked = CustomWidgets.button(text + "##HeroTask_" + key, (width, 0))
            self.rects[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        finally:
            if scope:
                scope.pop()
        if clicked:
            self.panel.app.schedule_action(lambda _context: action())

    def _input_controls(self, job: TaskJob) -> None:
        opened, _ = imgui.collapsing_header(_T("Inputs and cards") + "##CompanionInputs")
        self.rects["inputs:toggle"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        if opened:
            self._button("inputs", "Use current selection as inputs", lambda: self.panel.hero_tasks.supply_inputs(job.id))
            self._button("library", "Choose a card", lambda: self.panel.app.card_workspace.open_library())

    def _task_controls(self, job: TaskJob) -> None:
        columns = 1 if job.status == "paused" else 2
        width = max(1, (imgui.get_content_region_avail()[0] - imgui.get_style().item_spacing[0] * (columns - 1)) / columns)
        if columns == 2:
            self._compact_button("pause", "Pause after step" if job.status in {"running", "pending", "approval"} else "Pause task",
                                 lambda: self.panel.hero_tasks.pause(job.id), width)
            imgui.same_line()
        self._compact_button("cancel", "Cancel task", lambda: self.panel.hero_tasks.cancel(job.id), width)

    def _open_activity(self, job: TaskJob, step: dict) -> None:
        island = self.panel.app.activity_island
        backend_id = str(step.get("backend_task_id", ""))
        if backend_id and island.reveal_card_task("action_card:" + backend_id, attention=False):
            return
        charges = self.panel.app.card_workspace._agent_charges
        for action_id in (*step.get("result_ids", ()), str(step.get("execution_key", ""))):
            if action_id in charges and island.reveal_card_charge(action_id, attention=False):
                return
        island.expanded = True

    def _plan_card(self, job: TaskJob, step: dict) -> None:
        origin = tuple(imgui.get_cursor_screen_pos())
        active = time.monotonic() < self._plan_cast_until and not reduced_motion()
        offset = 5.0 if active else 0.0
        size = 32.0
        imgui.dummy((size, size+6))
        card = self.panel.app.card_workspace.library.get_card(step.get("card_id", ""))
        icon = card_icon(card) if card is not None else "navigation/workflows"
        draw_command_slot_visual(imgui.get_window_draw_list(), (origin[0], origin[1]+offset),
            (origin[0]+size, origin[1]+size+offset), icon=icon, active=active or step.get("status")=="running")
        imgui.same_line()
        imgui.text_wrapped(_T(step.get("title", "Card")))
        preparation = step.get("preparation", {})
        if preparation.get("reason"):
            imgui.text_wrapped(_T(preparation["reason"]))
        for label in ("input_summary", "cost_label"):
            if preparation.get(label):
                imgui.text_wrapped(str(preparation[label]))

    def _retain(self, job: TaskJob, state_id: str) -> None:
        try:
            self.panel.service.role_system.retain_temporary_hero(job.id, state_id)
            self._retained.add(state_id)
        except (ValueError, OSError) as error:
            self.panel.app.push_warning_message(str(error))

    def _squad_controls(self, job: TaskJob, step: dict) -> None:
        profiles = self.panel.companion_talk.profiles()
        repair = (not profiles or not step.get("role_state_id") or job.status in {"blocked", "preparing"})
        repair_key = (job.id, str(step.get("id", "")), job.status) if repair else None
        if repair_key != self._squad_repair_key:
            self._squad_repair_key = repair_key
            if repair:
                imgui.set_next_item_open(True, imgui.Cond.ALWAYS)
        opened, _ = imgui.collapsing_header(_T("Squad members") + "##SquadMembers")
        self.rects["squad:toggle"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        if not opened:
            return
        if repair and job.status in {"ready", "guiding", "preparing", "paused", "blocked"}:
            self._candidate_controls(job)
            return
        for profile in profiles:
            self._button("profile:"+profile.state_id, profile.title + " · " + profile.name,
                lambda profile=profile: self.panel.app.role_window.request_role(profile.role_id, state_id=profile.state_id))
            if job.status in {"ready", "guiding", "preparing", "paused", "blocked"}:
                self._button("assign:"+profile.state_id, _T("Assign this step to %s") % profile.name,
                    lambda profile=profile: self.panel.hero_tasks.replace_executor(job.id, profile.role_id, profile.state_id))
        if step.get("role_id") and job.status in {"ready", "guiding", "preparing", "paused", "blocked"}:
            self._button("temporary", "Invite a new companion with these abilities",
                lambda: self.panel.hero_tasks.add_temporary_hero(job.id, step["role_id"]))

    def _candidate_controls(self, job: TaskJob) -> None:
        candidates = self.panel.hero_tasks.hero_candidates(job.id)
        choices = tuple(candidate for candidate in candidates if candidate["qualified"] or candidate["can_invite"])
        if not choices:
            imgui.text_wrapped(_T("No suitable hero is available for this step. Choose another card or check the required abilities."))
            return
        imgui.text_wrapped(_T("Choose a hero for this step. A new companion uses an existing hero's abilities."))
        invite_roles: set[str] = set()
        for candidate in choices:
            role_id, state_id = candidate["role_id"], candidate["state_id"]
            name = candidate["name"]
            imgui.text_wrapped(" · ".join(part for part in (candidate["title"], name) if part))
            if candidate["reason"]:
                imgui.text_wrapped(_T(candidate["reason"]))
            if candidate["qualified"] and candidate["available"] and state_id:
                self._button("candidate:assign:" + state_id, _T("Assign this step to %s") % name,
                    lambda role_id=role_id, state_id=state_id: self.panel.hero_tasks.replace_executor(job.id, role_id, state_id))
            if candidate["can_invite"] and role_id not in invite_roles:
                invite_roles.add(role_id)
                self._button("candidate:invite:" + role_id, _T("Invite a new companion like %s") % name,
                    lambda role_id=role_id: self.panel.hero_tasks.add_temporary_hero(job.id, role_id))

    def _live_speech(self, job: TaskJob) -> None:
        commentary = self.panel.app.activity_island._commentary
        if commentary is None:
            return
        cue = commentary.companion_line(job.id)
        if cue is None:
            return
        origin = tuple(imgui.get_cursor_screen_pos())
        width = imgui.get_content_region_avail()[0]
        imgui.text_wrapped(cue.actor_name)
        self._bubble(cue.format(_T))
        end = tuple(imgui.get_cursor_screen_pos())
        commentary.present_companion_inline(job.id, (origin[0], origin[1], width, max(1, end[1]-origin[1])))

    def _dialogue(self, job: TaskJob) -> None:
        talk = self.panel.companion_talk
        if self._expanded_dialogue:
            imgui.set_next_item_open(True, imgui.Cond.ONCE)
        opened, _ = imgui.collapsing_header(_T("Talk with the squad") + "##SquadConversation")
        self.rects["dialogue:toggle"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        if not opened:
            return
        self._expanded_dialogue = False
        profiles = talk.profiles()
        if not profiles:
            return
        profile = next((p for p in profiles if p.state_id==self._talk_target), profiles[0])
        if imgui.begin_combo("##TalkTarget", profile.name):
            try:
                for candidate in profiles:
                    chosen, _ = imgui.selectable(candidate.name+"##"+candidate.state_id, candidate.state_id==profile.state_id)
                    if chosen:
                        self._talk_target = candidate.state_id
            finally:
                imgui.end_combo()
        history = talk.history(job)[-12:]
        for line in history:
            if dialogue_speech_origin(line) in {"runtime", "authored_persona"}:
                continue
            imgui.text_wrapped(_T("You") if line.get("user") else str(line.get("name", "")))
            self._bubble(str(line.get("text", "")), user=bool(line.get("user")))
        activity = [line for line in history if dialogue_speech_origin(line) in {"runtime", "authored_persona"}]
        if activity:
            show_activity, _ = imgui.collapsing_header(_T("System activity") + "##TaskSystemActivity")
            if show_activity:
                for line in activity:
                    imgui.text_wrapped(str(line.get("text", "")))
        _, self._talk_draft = imgui.input_text_multiline("##SquadQuestion", self._talk_draft, (-1, 78), imgui.InputTextFlags.WORD_WRAP)
        if self._talk_draft.strip():
            draft = self._talk_draft
            self._button("ask", "Ask this hero", lambda: self._ask(job, profile.state_id, draft))
            self._button("decide", "Use this as our direction", lambda: self._decide(job, draft))
        self._button("discuss", "Compare approaches", lambda: talk.discuss(job.id))
        if talk.error:
            imgui.text_wrapped(_T(talk.error))
        prefs = talk.preferences(job)
        for key, label in (("quiet", "Quiet"), ("standard", "Standard"), ("lively", "Lively")):
            self._button("talk:"+key, label, lambda key=key: talk.set_preference(job.id, "chatter", key), selected=prefs["chatter"]==key)
        self._button("professional", "Professional tone for this task", lambda: talk.set_preference(job.id, "tone", "professional"), selected=prefs["tone"]=="professional")

    def _ask(self, job: TaskJob, state_id: str, draft: str) -> None:
        if self.panel.companion_talk.ask(job.id, state_id, draft) and self._talk_draft == draft:
            self._talk_draft = ""

    def _decide(self, job: TaskJob, draft: str) -> None:
        accepted = self.panel.companion_talk.decide(job.id, draft)
        if accepted and self._talk_draft == draft:
            self._talk_draft = ""
