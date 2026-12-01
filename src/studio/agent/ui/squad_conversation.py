"""One conversation projection for Agent squads and owned card tasks."""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable

from slimgui import imgui

from ...gui.display_scale import ui_unit
from ...gui.widgets import CustomWidgets
from ...gui.task_status_text import task_state_text
from ... import task_status
from ....i18n import _T
from ..frozen_send import FrozenSend
from ..companion_roster import merge_companion_roster, roster_with_turn, seat_owner
from ..roles.localization import active_locale
from ..runtime.activity_records import activity_message_id
from ..runtime.squad_state import project_squad_state
from ..speaker_identity import DEFAULT_AVATAR
from ..transcript import TextBlock

if TYPE_CHECKING:
    from bpy.types import Context
    from .agent_panel import AgentPanel
    from ..roles.models import TaskJob
    from ..sessions import Session


_TERMINAL = frozenset({"completed", "cancelled", "failed"})


def _step_records(job: TaskJob) -> tuple[dict, ...]:
    steps = job.card_task.get("steps", ())
    return tuple(step for step in steps if isinstance(step, dict)) if isinstance(steps, (list, tuple)) else ()


def _text(value: str, default: str = "") -> str:
    return str(value or default).strip()


def _fallback_hero_name(role_id: str, state_id: str) -> str:
    """Keep a member visible while a profile cache is refreshing."""
    return role_id or state_id or "Hero"


def dispatch_summary(snapshot: dict) -> str:
    """The lead's split as the squad card shows it: analysing, the split in one line, or why one hero does it."""
    if snapshot.get("dispatch_progress") == "analysing":
        return _T("Splitting the work…")
    dispatch = snapshot.get("dispatch") or {}
    shares = dispatch.get("shares") or ()
    if not shares:
        return ""
    count = sum(1 for share in shares if not share.get("first"))
    line = _T("Split for {count} heroes").format(count=count) if count >= 2 else _T("One hero does this")
    detail = _text(dispatch.get("summary") or "")
    reason = _text(dispatch.get("reason") or "")
    return " · ".join(part for part in (line, detail, reason) if part)


def squad_assignment_summary(heroes: tuple[dict, ...]) -> str:
    """A compact responsibility line shared by ordinary and card squads."""
    parts = []
    for hero in heroes:
        name = _text(hero.get("name", ""))
        assignment = _text(hero.get("assignment_label") or hero.get("assignment") or "")
        if name:
            parts.append(name + (" · " + _T(assignment) if assignment else ""))
    return "　".join(parts)


class SquadConversation:
    def __init__(self, panel: AgentPanel) -> None:
        self.panel = panel
        self.expanded = False
        self.target_state_id = ""
        self.target_name = ""
        self.target_session_id = ""
        self.rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self._last_task_id = ""
        self._manual_note = ""
        self._waiting_cards: dict[str, tuple[str, tuple, FrozenSend, str, str]] = {}
        self._sending_target: tuple[str, str, str] | None = None
        self._settlement_pending: set[str] = set()
        self._summary_metric_key: tuple = ()
        self._summary_display = ""
        self._title_metric_key: tuple = ()
        self._title_display = ""
        self._rail_fallback: tuple[str, str, str] | None = None
        self._roster_sync_key: tuple[str, str, int] = ()

    def waiting_for_card(self, session_id: str) -> bool:
        return session_id in self._waiting_cards

    def has_active_card(self, session_id: str) -> bool:
        job = self.panel.hero_tasks.current(session_id)
        return job is not None and job.status not in _TERMINAL

    def defer_for_card(self, session: Session, transaction: FrozenSend) -> bool:
        """Serialize composer intent behind the real card owner, not the rail winner."""
        job = self.panel.hero_tasks.current(session.id)
        if job is None or job.status in _TERMINAL or job.status == "paused":
            return False
        if job.status not in {"running", "pending"}:
            self.panel.app.push_warning_message(_T("Resolve or pause the current card task before sending. Your draft is kept."))
            return True
        transaction.reason = "Waiting for the current card task"
        self._waiting_cards[session.id] = (job.id, self.panel.service.project_snapshot(), transaction,
                                          self.send_target(session.id, transaction.text),
                                          self.panel.app.card_workspace._agent_account_key())
        self.panel._frozen_sends[session.id] = transaction
        self.panel._advance_focus_draft_epoch(session.id)
        self.panel._input_text = ""
        self.panel._pending_attachments.pop(session.id, None)
        self.panel._capture_placeholders.pop(session.id, None)
        self.panel._attachment_mention_editors.pop(session.id, None)
        self.panel._persist_capture_draft(session.id)
        self.panel._persist_local_send(session.id)
        self.panel.app._tag_host_redraw()
        return True

    def poll(self) -> None:
        panel = self.panel
        # A saved card may load before its conversation is hydrated. Adopt its
        # identities once that session is opened; the draw snapshot stays pure.
        current = panel.hero_tasks.current(panel._session_id)
        session = panel.service.get_session(panel._session_id)
        if current is not None and session is not None:
            key = panel._session_id, current.id, id(session)
            remember = getattr(panel.service, "remember_companion_card_team", None)
            if key != self._roster_sync_key and callable(remember) and remember(current):
                self._roster_sync_key = key
        for session_id, (job_id, project, transaction, target, account) in tuple(self._waiting_cards.items()):
            if panel._frozen_sends.get(session_id) is not transaction or transaction.state != "waiting":
                self._waiting_cards.pop(session_id, None)
                continue
            job = panel.hero_tasks.current(session_id)
            if (session_id != panel._session_id or project != panel.service.project_snapshot()
                    or account != panel.app.card_workspace._agent_account_key()
                    or job is None or job.id != job_id):
                panel.cancel_local_send(session_id, "The task or workspace changed; review the retained draft")
                self._waiting_cards.pop(session_id, None)
            elif job.status in {"completed", "paused"} and transaction.ready:
                if panel.service.is_running(session_id):
                    continue
                self._waiting_cards.pop(session_id, None)
                session = panel.service.get_session(session_id)
                if session is not None:
                    self._sending_target = session_id, transaction.text, target
                    try:
                        panel._try_send(session, frozen=transaction)
                    finally:
                        self._sending_target = None
            elif job.status in {"failed", "cancelled", "uncertain", "partial", "blocked"}:
                panel.cancel_local_send(session_id, "The card task needs review; your next message has been kept")
                self._waiting_cards.pop(session_id, None)

    def snapshot(self, session_id: str) -> dict:
        service = self.panel.service
        if not session_id or not service.session_matches_current_project(session_id):
            return {}
        ordinary = service.companion_snapshot(session_id)
        session = service.get_session(session_id)
        roster = session.__dict__.get("companion_roster", {}) if session is not None else {}
        host = self.panel.hero_tasks
        job = host.current(session_id)
        if job is None:
            return ordinary
        if ordinary and float(ordinary.get("created_at", 0)) >= job.created_at:
            return ordinary
        step = host.current_step(job.id)
        # The task's persisted team is the source of truth.  CompanionTalk is
        # a presentation cache and can be empty while it refreshes (or after a
        # profile was removed); filtering the team through that cache used to
        # make a multi-hero task look like a one-person task.
        assignments = tuple(job.team.assignments)
        profile_by_key = {
            (_text(profile.role_id), _text(profile.state_id)): profile
            for profile in self.panel.companion_talk.profiles()
            if _text(profile.role_id) and _text(profile.state_id)
        }
        steps = _step_records(job)
        step_by_id = {_text(item.get("id", "")): item for item in steps if _text(item.get("id", ""))}
        stage_index = max(0, int(job.__dict__.get("current_stage_index", 0) or 0))
        stage_count = len(steps)
        current_step_id = _text(step.get("id", ""))
        current_state_id = _text(step.get("role_state_id", ""))
        current_role_id = _text(step.get("role_id", ""))
        speaker = self.panel.companion_talk.rail_speech
        if speaker.get("task_id") != job.id:
            speaker = {}
        heroes = []
        hero_indexes: dict[tuple[str, str], int] = {}
        current_heroes: set[tuple[str, str]] = set()
        status_priority = {"working": 4, "running": 4, "speaking": 4,
                           "preparing": 3, "pending": 3, "queued": 2, "waiting": 2,
                           "completed": 1}
        for assignment in assignments:
            role_id = _text(assignment.role_id)
            state_id = _text(assignment.role_state_id)
            identity = role_id, state_id
            if not role_id or not state_id:
                continue
            profile = profile_by_key.get(identity)
            stage_id = _text(assignment.stage_id)
            is_current = (identity == (current_role_id, current_state_id)
                          and (not stage_id or stage_id == current_step_id))
            assigned_step = step_by_id.get(stage_id, {})
            name = _text(profile.name) if profile is not None else ""
            title = _text(profile.title) if profile is not None else ""
            avatar = _text(profile.avatar) if profile is not None else ""
            if not name:
                name = _fallback_hero_name(role_id, state_id)
            if not title:
                title = role_id or "Hero"
            if not avatar:
                avatar = DEFAULT_AVATAR
            stage_status = _text(assigned_step.get("status", ""))
            if stage_status == "running":
                stage_status = "working"
            if job.status in _TERMINAL:
                hero_status = "completed" if job.status == "completed" else job.status
            elif stage_status == "completed":
                hero_status = "completed"
            elif is_current:
                hero_status = "working" if job.status == "running" else "queued" if job.status == "pending" else job.status
            else:
                hero_status = stage_status or "queued"
            assignment_title = _text(assigned_step.get("title", ""))
            if not assignment_title and ((not stage_id) or stage_id == current_step_id):
                assignment_title = _text(step.get("title", ""))
            existing_index = hero_indexes.get(identity)
            if existing_index is not None:
                existing = heroes[existing_index]
                titles = list(filter(None, existing["assignment"].split(" / ")))
                if assignment_title:
                    if is_current:
                        titles = [assignment_title] + [title for title in titles if title != assignment_title]
                    elif assignment_title not in titles:
                        titles.append(assignment_title)
                existing["assignment"] = " / ".join(titles)
                existing["assignment_count"] += 1
                # The live stage owns this hero's status, including attention
                # states that must not lose to completed or queued stages.
                if is_current or (identity not in current_heroes and
                        status_priority.get(hero_status, 0) > status_priority.get(existing["status"], 0)):
                    existing["status"] = hero_status
                if is_current:
                    current_heroes.add(identity)
                continue
            hero_indexes[identity] = len(heroes)
            if is_current:
                current_heroes.add(identity)
            heroes.append(dict(role_id=role_id, state_id=state_id, name=name, title=title,
                               avatar=avatar, status=hero_status, assignment=assignment_title,
                               assignment_count=1))
        # A single follow-up card changes its executor, not the user's team.
        # Keep other members nearby, but clear stale work claims so the card
        # never credits standby companions with its execution or result.
        prior_roster = merge_companion_roster(roster, ordinary.get("heroes", ()), session_id=session_id)
        for previous in prior_roster.get("members", ()):
            identity = _text(previous.get("role_id", "")), _text(previous.get("state_id", ""))
            if not all(identity) or identity in hero_indexes:
                continue
            hero_indexes[identity] = len(heroes)
            heroes.append(dict(previous, status="standby", turn_assigned=False,
                               assignment="", assignment_label="On standby", execution_mode="read_only",
                               purpose="", progress="", contribution="", evidence=[], record_message_id="", assignment_count=0))
        heroes = roster_with_turn(prior_roster, heroes, chinese=active_locale().startswith("zh"))
        snapshot = dict(id=job.id, job_id=job.id, session_id=session_id, goal=job.goal,
                    status=job.status, title=str(step.get("title") or job.goal),
                    created_at=job.created_at, heroes=heroes, step_id=str(step.get("id", "")),
                    stage_index=stage_index, stage_count=stage_count,
                    completed=job.status == "completed", run_id="", error=job.last_error,
                    speech=dict(id=str(speaker.get("id", "")), state_id=str(speaker.get("state_id", "")),
                                text=str(speaker.get("text", "")), created_at=float(speaker.get("created_at", 0)),
                                kind=str(speaker.get("kind", "")), origin=str(speaker.get("origin", ""))),
                    outputs=list(job.card_task.get("result_names", ())),
                    card=dict(id=str(step.get("card_id", "")), title=str(step.get("title", "")),
                              execution_key=str(step.get("execution_key", "")), status=str(step.get("status", "")),
                              role_id=str(step.get("role_id", "")), state_id=str(step.get("role_state_id", ""))))
        projection = project_squad_state(dict(snapshot, source="card", card_job_id=job.id, card_steps=list(steps),
                                              chinese=active_locale().startswith("zh")))
        snapshot.update({key: value for key, value in projection.items() if key != "heroes"})
        for hero in heroes:
            hero.update(projection["heroes"].get(hero["state_id"], {}))
        return snapshot

    def mention(self, role_id: str, state_id: str) -> None:
        snapshot = self.snapshot(self.panel._session_id)
        hero = next((item for item in snapshot.get("heroes", ())
                     if item["role_id"] == role_id and item["state_id"] == state_id), None)
        if hero is None:
            return
        self.target_state_id, self.target_name = state_id, hero["name"]
        self.target_session_id = self.panel._session_id
        prefix = "@" + self.target_name + " "
        if not self.panel._input_text.startswith(prefix):
            self.panel._input_text = prefix + self.panel._input_text
        self.panel._focus_input = True

    def reveal_record(self, role_id: str, state_id: str, message_id: str = "") -> bool:
        """Reveal this hero's current work without selecting or executing a task."""
        session_id = self.panel._session_id
        snapshot = self.snapshot(session_id)
        hero = next((item for item in snapshot.get("heroes", ())
                     if item["role_id"] == role_id and item["state_id"] == state_id), None)
        session = self.panel.service.get_session(session_id)
        if hero is None or session is None:
            return False
        self.expanded, self._last_task_id = True, str(snapshot.get("id", ""))
        run_id, job_id = str(snapshot.get("run_id", "")), str(snapshot.get("job_id", ""))
        target = message_id or str(hero.get("record_message_id", ""))
        with session.transcript.lock:
            candidates = []
            for message in reversed(session.transcript.messages):
                speaker = message.speaker
                if (message.role not in {"assistant", "companion"} or speaker.get("role_id") != role_id
                        or speaker.get("role_state_id") != state_id):
                    continue
                scoped = (message.message_id.startswith("companion:" + job_id + ":") if job_id else
                          bool(run_id and message.run_id == run_id))
                if scoped:
                    candidates.append(message)
            selected = next((item for item in candidates if item.message_id == target
                             or activity_message_id(item) == target), None) if target else next(iter(candidates), None)
            if selected is not None:
                identifier = activity_message_id(selected, create=True)
            else:
                identifier = ""
        if identifier:
            return self.panel.reveal_activity_message(session_id, identifier)
        # An unrecorded or historical seat can still be inspected, but never
        # scrolls to another hero or borrows work from a previous run.
        self._rail_fallback = session_id, str(snapshot.get("id", "")), state_id
        self.panel._view.jump_to_latest()
        return True

    def open_profile(self, role_id: str, state_id: str) -> bool:
        snapshot = self.snapshot(self.panel._session_id)
        if not any(item["role_id"] == role_id and item["state_id"] == state_id
                   for item in snapshot.get("heroes", ())):
            return False
        # A hero's extra seat in a crew ("Hertz·2", squad_runtime.clone_identity) opens the hero's own profile.
        self.panel.app.role_window.request_role(role_id, state_id=seat_owner(state_id))
        return True

    def request_rail_fallback(self, role_id: str, state_id: str, reason: str, *, reveal: bool = False) -> None:
        """Keep cramped-viewport details in the existing scrollable transcript.

        They follow the latest message, so a conversation that follows it
        shows them. ``reveal`` also jumps there for a namecard the user asked
        for; a hero's speech never moves the reader.
        """
        if not reason:
            self._rail_fallback = None
            return
        session_id = self.panel._session_id
        snapshot = self.snapshot(session_id)
        if not any(item["role_id"] == role_id and item["state_id"] == state_id
                   for item in snapshot.get("heroes", ())):
            return
        self._rail_fallback = session_id, str(snapshot.get("id", "")), state_id
        self.expanded, self._last_task_id = True, str(snapshot.get("id", ""))
        if reveal:
            self.panel._view.jump_to_latest()

    def draw_rail_fallback(self, session: Session, snapshot: dict) -> None:
        """Draw after the newest message, where the rail sends the reader."""
        pending = self._rail_fallback
        if pending is None or not snapshot:
            return
        if pending[:2] != (session.id, str(snapshot.get("id", ""))):
            self._rail_fallback = None
            return
        hero = next((item for item in snapshot.get("heroes", ()) if item["state_id"] == pending[2]), None)
        if hero is None:
            self._rail_fallback = None
            return
        imgui.text_wrapped(str(hero.get("name", "")))
        for label, value in (("Current responsibility", hero.get("assignment_label") or hero.get("assignment")),
                             ("Current progress", hero.get("display_progress")),
                             ("This turn's result", hero.get("result_summary"))):
            if value:
                imgui.text_wrapped(_T(label) + " · " + _T(str(value)))
        role_id, state_id = str(hero["role_id"]), str(hero["state_id"])
        self._button("rail_record", "View hero record", lambda: self.reveal_record(role_id, state_id))
        self._button("rail_profile", "Hero profile", lambda: self.open_profile(role_id, state_id))

    def send_target(self, session_id: str, text: str) -> str:
        if self._sending_target is not None and self._sending_target[:2] == (session_id, text):
            return self._sending_target[2]
        return (self.target_state_id if self.target_session_id == session_id
                and text.startswith("@" + self.target_name + " ") else "")

    def record_goal(self, job: TaskJob, text: str) -> None:
        session = self.panel.service.get_session(str(job.card_task["session_id"]))
        identifier = "companion-goal:" + job.id
        with session.transcript.lock:
            if any(message.message_id == identifier for message in session.transcript.messages):
                return
            message = session.transcript.add_message("user", speaker=self.panel.service._capture_user_speaker(session))
            message.message_id, message.host_only = identifier, True
            message.blocks.append(TextBlock(text))
            session.transcript.touch()
        self.panel.service.store.save(session)

    def local_input(self, session: Session, text: str) -> bool:
        snapshot = self.snapshot(session.id)
        job_id = str(snapshot.get("job_id", ""))
        if not job_id or snapshot.get("status") in _TERMINAL:
            return False
        host = self.panel.hero_tasks
        value = text.strip().rstrip("。.!！").casefold()
        actions: dict[str, Callable[[], bool]] = {
            "暂停": lambda: host.pause(job_id), "暂停一下": lambda: host.pause(job_id),
            "继续": lambda: host.resume(job_id), "继续执行": lambda: host.resume(job_id),
            "pause": lambda: host.pause(job_id), "resume": lambda: host.resume(job_id),
        }
        action = actions.get(value)
        step = host.current_step(job_id)
        if action is None and (step.get("kind") in {"generation", "agent"} and not step.get("submitted")
                               and snapshot["status"] not in {"running", "pending", "approval", "uncertain"}
                               and any(word in value for word in ("改", "再", "更", "保持", "instead", "make it"))):
            action = lambda: host.apply_direction(job_id, text)
        if action is None:
            return False
        def apply(_context: Context) -> None:
            if self.panel._session_id != session.id or self.panel._input_text.strip() != text:
                return
            if action():
                self.panel._input_text = ""
                self.panel._composer_workflow.mark(session.id)
        self.panel.app.schedule_action(apply)
        return True

    def _button(self, key: str, label: str, action: Callable[[], None]) -> None:
        if CustomWidgets.button(_T(label) + "##SquadConversation_" + key, (-1, 0)):
            self.panel.app.schedule_action(lambda _context: action())
        self.rects[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))

    def draw_header(self, session: Session) -> dict:
        """Keep the task and at most two duty lines outside transcript scroll."""
        self.rects.clear()
        snapshot = self.snapshot(session.id)
        if not snapshot:
            return snapshot
        key = str(snapshot["id"])
        if key != self._last_task_id:
            self._last_task_id, self.expanded = key, False
        status = str(snapshot.get("status", ""))
        title = str(snapshot.get("title") or snapshot.get("goal") or "Squad task")
        display_title = _T(title)
        if len(display_title) > 42:
            display_title = display_title[:41] + "…"
        label = task_state_text(str(snapshot.get("display_label") or task_status.HERO_STATES.get(status, status))) + " · " + display_title
        title_width = max(1.0, imgui.get_content_region_avail()[0] - imgui.get_style().frame_padding[0] * 2)
        title_key = label, title_width, imgui.get_font(), imgui.get_font_size()
        if title_key != self._title_metric_key:
            self._title_metric_key = title_key
            self._title_display = label
            if imgui.calc_text_size(label)[0] > title_width:
                lo, hi = 0, len(label)
                while lo < hi:
                    middle = (lo + hi + 1) // 2
                    if imgui.calc_text_size(label[:middle].rstrip() + "…")[0] <= title_width:
                        lo = middle
                    else:
                        hi = middle - 1
                self._title_display = label[:lo].rstrip() + "…"
        if CustomWidgets.button(self._title_display + "##SquadProgress", (-1, 0)):
            self.expanded = not self.expanded
        if imgui.is_item_hovered():
            imgui.set_tooltip(_T(title))
        self.rects["progress"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        heroes = tuple(snapshot.get("heroes", ()))
        summary = dispatch_summary(snapshot) or squad_assignment_summary(heroes)
        if summary:
            # Duties belong to the task, not another set of boxed hero cards.
            font = imgui.get_font()
            font_size = 10 * ui_unit(self.panel.app.screen_scale)
            width = max(1.0, imgui.get_content_region_avail()[0])
            imgui.push_font(font, font_size)
            imgui.push_style_color(imgui.Col.TEXT, imgui.get_style_color_vec4(imgui.Col.TEXT_DISABLED))
            try:
                metric_key = summary, font, font_size, width
                if metric_key != self._summary_metric_key:
                    self._summary_metric_key = metric_key
                    self._summary_display = summary
                    max_height = imgui.get_text_line_height() * 2 + .5
                    if imgui.calc_text_size(summary, wrap_width=width)[1] > max_height:
                        lo, hi = 0, len(summary)
                        while lo < hi:
                            middle = (lo + hi + 1) // 2
                            candidate = summary[:middle].rstrip() + "…"
                            if imgui.calc_text_size(candidate, wrap_width=width)[1] <= max_height:
                                lo = middle
                            else:
                                hi = middle - 1
                        self._summary_display = summary[:lo].rstrip() + "…"
                imgui.text_wrapped(self._summary_display)
                self.rects["assignments"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            finally:
                imgui.pop_style_color()
                imgui.pop_font()
        return snapshot

    def draw_details(self, session: Session, snapshot: dict) -> None:
        """Long reports and controls remain in the scrollable conversation."""
        if not snapshot:
            return
        status = str(snapshot.get("status", ""))
        heroes = tuple(snapshot.get("heroes", ()))
        if (snapshot.get("matching") or {}).get("unmet"):
            imgui.text_wrapped(_T("Some requested seats are unavailable"))
        display_status = str(snapshot.get("display_status", status))
        if display_status in {"verified", "verified_unchecked", "replied", "plan_delivered"}:
            imgui.text_wrapped(_T("The squad has finished. You can keep describing changes below."))
        elif snapshot.get("result_summary"):
            imgui.text_wrapped(_T(str(snapshot["result_summary"])))
        if snapshot.get("error"):
            imgui.text_wrapped(_T(str(snapshot["error"])))
        if not snapshot.get("job_id"):
            if self.expanded:
                for hero in heroes:
                    detail = str(hero.get("display_progress") or hero.get("assignment") or "").strip()
                    if detail:
                        imgui.text_wrapped(str(hero.get("name", "")) + " · " + _T(detail))
            if self.expanded:
                for contribution in snapshot.get("contributions", ()):
                    detail = " ".join(str(contribution.get("summary") or "").split())
                    if detail:
                        limit = 400
                        if len(detail) > limit:
                            detail = detail[:limit - 1].rstrip() + "…"
                        imgui.text_wrapped(str(contribution.get("name", "")) + " · " + _T("Hero report") + "\n" + detail)
            return
        job = self.panel.hero_tasks.current(session.id)
        if job is not None and job.id == snapshot["job_id"]:
            self._draw_card_controls(job)
            if (job.status in {"completed", "cancelled"} and not job.card_task.get("settlement_notified")
                    and job.id not in self._settlement_pending):
                self._settlement_pending.add(job.id)
                def acknowledge(_context: Context) -> None:
                    if not self.panel.hero_tasks.update_metadata(job.id, "settlement_notified", True):
                        self._settlement_pending.discard(job.id)
                self.panel.app.schedule_action(acknowledge)

    def draw(self, session: Session) -> None:
        self.draw_details(session, self.draw_header(session))

    def _draw_card_controls(self, job: TaskJob) -> None:
        host, view = self.panel.hero_tasks, self.panel._hero_task_view
        step = host.current_step(job.id)
        status, mode = job.status, job.card_task.get("mode", "auto")
        if status == "approval":
            self._button("approval", "View approval", lambda: view._open_activity(job, step))
        elif status == "paused":
            self._button("resume", "Resume task", lambda: host.resume(job.id))
        elif status == "uncertain":
            self._button("query", "Check previous request", lambda: host.retry(job.id))
        elif status in {"guiding", "ready"} and (mode == "guided" or step.get("confirmation_required")):
            if step.get("kind") == "manual" or step.get("review_required"):
                _, self._manual_note = imgui.input_text_multiline("##SquadManualNote", self._manual_note,
                    (-1, 60), imgui.InputTextFlags.WORD_WRAP)
                note = self._manual_note.strip()
                if note:
                    self._button("confirm", "Confirm my result", lambda: host.confirm_manual(job.id, note))
            else:
                self._button("use", "Use this card", lambda: host.enqueue_run(job.id, by_user=True))
                if mode == "guided":
                    self._button("automatic", "Hand over to hero", lambda: self._hand_over(job.id))
        elif status in {"preparing", "blocked", "partial", "failed"}:
            if step.get("status") == "review":
                self._button("verify", "Verify saved result", lambda: host.verify_result(job.id))
            elif any(word in job.last_error.casefold() for word in ("input", "select", "source", "object")):
                self._button("inputs", "Use current selection as inputs", lambda: host.supply_inputs(job.id))
            elif status in {"blocked", "partial", "failed"}:
                self._button("retry", "Review and retry", lambda: host.retry(job.id))
        if status == "completed":
            experience = job.card_task.get("experience_awarded", 0)
            if isinstance(experience, (int, float)) and experience > 0:
                imgui.text_wrapped(_T("Experience earned: +%.0f") % experience)
            for state_id in job.card_task.get("temporary_hero_state_ids", ()):
                if state_id not in view._retained and state_id not in self.panel.companion_talk.retained_state_ids:
                    self._button("retain:" + state_id, "Keep this new companion",
                                 lambda state_id=state_id: view._retain(job, state_id))
        if not self.expanded:
            return
        for index, item in enumerate(job.card_task.get("steps", ())):
            imgui.text_wrapped(f"{index+1}. " + _T(str(item.get("title", ""))) + " · "
                              + task_state_text(task_status.HERO_STATES.get(str(item.get("status", "")), str(item.get("status", "")))))
        for identifier in job.card_task.get("result_ids", ()):
            self._button("result:" + identifier, "View result",
                         lambda result_id=identifier: self.panel.app.card_workspace.results_ui.open(result_id))
        if job.card_task.get("schema") == 1 and status == "completed":
            self._button("select", "Select result", lambda: view._select_result(job))
        if status not in _TERMINAL:
            if status != "paused":
                self._button("pause", "Pause after step", lambda: host.pause(job.id))
            self._button("cancel", "Cancel task", lambda: host.cancel(job.id))

    def _hand_over(self, job_id: str) -> None:
        host = self.panel.hero_tasks
        if host.set_mode(job_id, "auto"):
            host.enqueue_run(job_id)
