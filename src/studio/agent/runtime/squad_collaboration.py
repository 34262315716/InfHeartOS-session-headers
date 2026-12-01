"""Bounded parallel hero work, isolated from chat state: observations, and heroes building at once.

The ordinary Agent loop owns inference, metering and cancellation.  A fork keeps
its parent's project/account/model identity, but has independent messages. An
observer's fork has a strict read-only tool router; a builder's fork (several
heroes each building their own copy) has the ordinary tools, and the territory
on the stage keeps each to its own objects. Only the parent worker imports
completed work.

Builders ask the model service together through one ``RequestLane``: at most a
few requests at a time, and one at a time once a request fails (the service is
busy, limits parallel requests or cannot take them).
"""
from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager, nullcontext
from copy import deepcopy
import json
import re
import threading
import time
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

from ..mcp import MCPToolResult
from ..sessions import Session
from ..teammate_observations import feedback_message
from ..transcript import ErrorBlock, TextBlock, ToolCallBlock
from .activity_records import activity_run_id

if TYPE_CHECKING:
    from ..llm import ToolCallDraft
    from ..tools.router import AgentToolRouter, AgentToolTurn


SCENE_OBSERVATION_TOOLS = frozenset({
    "get_objects_summary", "get_object_detail_summary", "get_scene_settings",
    "get_animation_summary", "get_keyframes", "get_node_graph",
    "search_scene_entities", "get_scene_entity_relations", "verify_scene_contract",
    "get_clean_view3d_as_image", "inspect_local_images", "verify_image_crop",
})
ATTACHMENT_OBSERVATION_TOOLS = frozenset({
    "inspect_attachment", "read_attachment", "search_attachment", "list_attachment",
})


class LinkedCancellation(threading.Event):
    """A unique stream key with local deadlines and inherited cancellation."""

    def __init__(self, parent: threading.Event, stop: threading.Event, guard: Callable[[], bool]) -> None:
        super().__init__()
        self._parent = parent
        self._stop = stop
        self._guard = guard

    def is_set(self) -> bool:
        return super().is_set() or self._parent.is_set() or self._stop.is_set() or not self._guard()

    def wait(self, timeout: float | None = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        while not self.is_set():
            remaining = 0.05 if deadline is None else min(0.05, deadline - time.monotonic())
            if remaining <= 0:
                return self.is_set()
            super().wait(remaining)
        return True


# A session's request lane (heroes building at once share one).
REQUEST_LANE_KEY = "_request_lane"


# The service could not hold credits for a request ("预扣小货币失败"): the balance cannot cover several requests
# at once, so asking together again would only fail again.
_CREDIT_HOLD = re.compile(r"预扣|pre-?deduct|pre-?hold|credit hold|hold (?:the )?credits?|reserve (?:the )?credits?",
                          re.IGNORECASE)


def credit_hold_failed(message: str) -> bool:
    """A model request failed because the service could not hold credits for it (a server error, not a quota)."""
    return bool(_CREDIT_HOLD.search(str(message or "")))


class RequestLane:
    """Heroes building at once ask the model service together, at most ``limit`` requests at a time.

    Once a request fails in a way worth retrying (busy, rate limited, a server error such as a failed
    credit hold, a dropped connection), they take turns: one request at a time, and ``on_turns`` says so.
    A service that cannot take parallel requests then still finishes the work. After ``RECOVER`` requests in a
    row went through while taking turns, they ask together again (``on_together``), so one slow moment does
    not slow the rest of the task. A failure that will come back (``lasting``: the credits could not be held for
    requests at once) or a second failure after asking together again keeps them taking turns for good.
    """

    RECOVER = 4

    def __init__(self, limit: int, on_turns: Callable[[], None] | None = None,
                 on_together: Callable[[], None] | None = None) -> None:
        self._limit = max(1, int(limit))
        self._active = 0
        self._condition = threading.Condition()
        self._on_turns = on_turns
        self._on_together = on_together
        self._calm = 0
        self.taking_turns = False
        # Taking turns for the rest of the task: the service failed again after they asked together, or could
        # not hold credits for requests at once.
        self.settled = False
        self._recovered = False

    @property
    def limit(self) -> int:
        return self._limit

    @contextmanager
    def turn(self, cancel: threading.Event) -> Iterator[None]:
        with self._condition:
            while self._active >= (1 if self.taking_turns else self._limit) and not cancel.is_set():
                self._condition.wait(.05)
            self._active += 1
        failed = True
        try:
            yield
            failed = False
        finally:
            together = False
            with self._condition:
                self._active -= 1
                if self.taking_turns and not failed and not self.settled:
                    self._calm += 1
                    if self._calm >= self.RECOVER:
                        self.taking_turns, self._calm, together = False, 0, True
                        self._recovered = True
                self._condition.notify_all()
            if together and self._on_together is not None:
                self._on_together()

    def busy(self, lasting: bool = False) -> None:
        """A request failed and will be retried: take turns from now on (for good when ``lasting`` or when they
        had already gone back to asking together once)."""
        with self._condition:
            self._calm = 0
            self.settled = self.settled or lasting or self._recovered
            if self.taking_turns:
                return
            self.taking_turns = True
        if self._on_turns is not None:
            self._on_turns()


def request_turn(session: Session, cancel: threading.Event) -> AbstractContextManager[None]:
    """A model request's place in the session's lane (none for an ordinary session)."""
    lane = session.__dict__.get(REQUEST_LANE_KEY)
    return lane.turn(cancel) if isinstance(lane, RequestLane) else nullcontext()


def report_service_busy(session: Session, reason: str = "") -> None:
    """A model request failed and will be retried: heroes sharing the session's lane take turns from now on, for
    the rest of the task when ``reason`` says the credits could not be held for requests at once."""
    lane = session.__dict__.get(REQUEST_LANE_KEY)
    if isinstance(lane, RequestLane):
        lane.busy(lasting=credit_hold_failed(reason))


# What a hero building its own copy leaves alone unless the user asked for generated assets: slow, paid per hero
# and not shown on the stage.
BUILDER_HIDDEN_TOOLS = frozenset({"create_3d_assets", "generate_image", "generate_video", "generate_model",
                                  "import_generated_model", "create_scene_from_reference"})


class BuilderTurn:
    """A builder's turn: the ordinary tools without AI generation."""

    def __init__(self, turn: AgentToolTurn, hidden: frozenset[str]) -> None:
        self._turn = turn
        self._hidden = hidden

    @property
    def cancelled(self) -> bool:
        return self._turn.cancelled

    @property
    def has_pending_subagents(self) -> bool:
        return self._turn.has_pending_subagents

    def completion_barrier_call(self) -> ToolCallDraft | None:
        return self._turn.completion_barrier_call()

    def get_openai_tools(self) -> list[dict]:
        return [schema for schema in self._turn.get_openai_tools()
                if schema.get("function", {}).get("name") not in self._hidden]

    def is_concurrent_safe(self, tool_name: str) -> bool:
        return self._turn.is_concurrent_safe(tool_name)

    def call(self, tool_name: str, arguments_json: str, *, timeout: float | None = 120.0) -> MCPToolResult:
        if tool_name in self._hidden:
            return MCPToolResult("Heroes building at once model their copies themselves with the scene tools; AI "
                                 "generation is off for this task because the user did not ask for it.", is_error=True)
        return self._turn.call(tool_name, arguments_json, timeout=timeout)


class BuilderRouter:
    """The ordinary router for a hero building its own copy, without AI generation."""

    def __init__(self, router: AgentToolRouter, hidden: frozenset[str] = BUILDER_HIDDEN_TOOLS) -> None:
        self._base = router
        self._hidden = hidden

    def start_turn(self, session: Session, cancel: threading.Event) -> BuilderTurn:
        return BuilderTurn(self._base.start_turn(session, cancel), self._hidden)


class ObservationTurn:
    def __init__(self, router: ObservationRouter, session: Session, cancel: threading.Event) -> None:
        self._router = router
        self._session = session
        self._cancel = cancel
        self._calls = 0

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    @property
    def has_pending_subagents(self) -> bool:
        return False

    def completion_barrier_call(self) -> None:
        return None

    def get_openai_tools(self) -> list[dict]:
        return self._router.get_openai_tools(self._session) if self._calls < 8 else []

    def is_concurrent_safe(self, tool_name: str) -> bool:
        # Blender's dispatcher serializes reads with scene edits. A snapshot
        # request must not start a second parallel batch on another thread.
        return False

    def call(self, tool_name: str, arguments_json: str, *, timeout: float | None = 120.0) -> MCPToolResult:
        self._calls += 1
        if self._calls > 8:
            return MCPToolResult("Observation budget reached; report only the evidence already obtained.", is_error=True)
        return self._router.call(self._session, tool_name, arguments_json, self._cancel, timeout=timeout)


class ObservationRouter:
    """Advertise trusted builtins only; enforce that same boundary at dispatch."""

    def __init__(self, router: AgentToolRouter, guard: Callable[[], bool]) -> None:
        self._base = router
        self._guard = guard

    def start_turn(self, session: Session, cancel: threading.Event) -> ObservationTurn:
        return ObservationTurn(self, session, cancel)

    def get_openai_tools(self, session: Session) -> list[dict]:
        if self._base is None:
            return []
        result = []
        for key, allowed in (("_blender_scene", SCENE_OBSERVATION_TOOLS),
                             ("_attachments", ATTACHMENT_OBSERVATION_TOOLS)):
            provider = self._base.__dict__.get(key)
            if provider is not None:
                result.extend(schema for schema in provider.get_openai_tools(session)
                              if schema.get("function", {}).get("name") in allowed)
        return result

    def call(self, session: Session, tool_name: str, arguments_json: str,
             cancel: threading.Event, *, timeout: float | None = 120.0) -> MCPToolResult:
        if cancel.is_set() or not self._guard():
            return MCPToolResult("The parent task was cancelled or its Blender project changed.", is_error=True)
        allowed = {schema.get("function", {}).get("name") for schema in self.get_openai_tools(session)}
        if tool_name not in allowed:
            return MCPToolResult("This hero reviews while a teammate edits the scene, so scene edits, Python, "
                                 "external tools, generation, delegation and approvals are unavailable to it this "
                                 "turn. The editing teammate makes changes; with Team off in the composer's mode "
                                 "menu, one hero does the whole task.", is_error=True)
        # Dispatch only through the actual trusted provider, so a same-named
        # external MCP entry can never impersonate an allowed read operation.
        error = self._base._project_error(session)
        if error:
            return MCPToolResult(error, is_error=True)
        if tool_name in SCENE_OBSERVATION_TOOLS:
            provider = self._base.__dict__.get("_blender_scene")
            if provider is None or not provider.handles(tool_name):
                return MCPToolResult("The built-in scene observation is unavailable.", is_error=True)
            return self._base._call_coding_provider(provider, session, tool_name, arguments_json, cancel, timeout=timeout)
        provider = self._base.__dict__.get("_attachments")
        if provider is None or not provider.handles(tool_name):
            return MCPToolResult("The built-in attachment observation is unavailable.", is_error=True)
        return provider.call(session, tool_name, arguments_json, cancel, timeout=timeout)


def fork_observation(parent: Session, hero: dict, phase: str, prompt: str) -> tuple[Session, int]:
    """Copy all mutable state; reuse the parent's identity for guards/metering.

    This fork is never registered or saved as a standalone conversation. Its
    parent owns every source, attachment, model request and imported message.
    """
    with parent.transcript.lock:
        fork = Session.from_dict(deepcopy(parent.to_dict()))
        fork.search_account = parent.search_account
        fork.memory_prompt = parent.memory_prompt
        fork.scene_prompt = parent.scene_prompt
    fork.kind = "subagent"
    fork.spawn_depth = 100
    fork.parent_session_id = parent.id
    fork.root_session_id = parent.root_session_id or parent.id
    fork.companion_squad = {}
    fork.queued_messages = []
    # A reader only looks: it never demonstrates, so it does not hear the Demo switch either.
    fork.demo_mode = False
    fork.todos = []
    fork.role_id = hero["role_id"]
    fork.role_state_id = hero["state_id"]
    fork.agent_name = hero["runtime_profile"]
    fork.agent_system_prompt = hero["base_prompt"] + "\n\n" + prompt
    fork.__dict__["_squad_phase"] = phase
    fork.__dict__["_squad_parent_run_id"] = activity_run_id(parent)
    return fork, len(fork.transcript.messages)


def fork_builder(parent: Session, hero: dict, prompt: str, lane: RequestLane) -> tuple[Session, int]:
    """A conversation of its own for one of several heroes building at once.

    Like an observer's fork it is never registered or saved; unlike it, it keeps the ordinary tools and the
    Demo switch, so its scene changes go on stage under the conversation's id with this hero's pointer.
    """
    fork, start = fork_observation(parent, hero, "build", prompt)
    fork.demo_mode = parent.demo_mode
    fork.__dict__[REQUEST_LANE_KEY] = lane
    return fork, start


def observation_result(fork: Session, start: int) -> dict:
    """Return actual assistant/tool output, never infer success from a greeting."""
    with fork.transcript.lock:
        messages = fork.transcript.messages[start:]
        text = "\n".join(block.text for message in messages if message.role == "assistant"
                         for block in message.blocks if isinstance(block, TextBlock)).strip()[-6000:]
        evidence = [{"id": message.message_id + ":" + block.call_id,
                     "tool": block.tool_name, "status": block.status,
                     "summary": str(block.result or "")[:1600]}
                    for message in messages for block in message.blocks
                    if isinstance(block, ToolCallBlock) and block.finished_at is not None][-16:]
        errors = [block.message for message in messages for block in message.blocks
                  if isinstance(block, ErrorBlock)]
    # Streaming models commonly preface a tool call with "let me check".
    # Parse the final JSON value, not the concatenation of every earlier utterance.
    report: dict = {}
    decoder = json.JSONDecoder()
    for offset in range(len(text) - 1, -1, -1):
        if text[offset] != "{":
            continue
        try:
            parsed, end = decoder.raw_decode(text[offset:])
        except ValueError:
            continue
        trailing = text[offset + end:].strip().strip("`").strip()
        if (not trailing and isinstance(parsed, dict) and isinstance(parsed.get("message"), str)
                and type(parsed.get("needs_changes")) is bool):
            report = parsed
            break
    verified = any(item["tool"] in SCENE_OBSERVATION_TOOLS and item["status"] == "success" for item in evidence)
    unavailable = not text and not evidence and not errors
    return {"text": text, "summary": str(report.get("message", text))[:2400],
            "needs_changes": report.get("needs_changes") if type(report.get("needs_changes")) is bool else None,
            "issues": report.get("issues", []) if isinstance(report.get("issues", []), list) else [],
            "verified_observation": verified,
            "evidence": evidence, "error": "\n".join(errors)[:2000],
            "unavailable": unavailable,
            "warning": "The teammate returned no usable observation" if unavailable else ""}


def consume_feedback(session: Session, response_input: list[dict] | None = None) -> bool:
    """Import bounded teammate observations at a provider-safe round boundary.

    The durable queue is part of the squad checkpoint. Each run/id pair enters
    provider memory once, in both protocols, as sourced external observations.
    """
    changed = False
    with session.transcript.lock:
        squad = session.__dict__.get("companion_squad", {})
        if not squad or squad.get("run_id") != activity_run_id(session):
            return False
        seen = set(squad.get("feedback_consumed", []))
        for entry in squad.get("feedback_queue", ()):
            key = str(entry.get("id", ""))
            if not key or key in seen or entry.get("run_id") != squad["run_id"]:
                continue
            text = str(entry.get("text", ""))[:8000]
            if not text:
                continue
            payload = feedback_message(entry)
            session.api_messages.append(payload)
            if response_input is not None:
                response_input.append(deepcopy(payload))
            seen.add(key)
            changed = True
        squad["feedback_consumed"] = list(seen)[-48:]
        squad["feedback_queue"] = [entry for entry in squad.get("feedback_queue", ())
                                   if entry.get("id") not in seen][-16:]
    return changed
