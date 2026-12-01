"""Trusted, bounded scene actions available only inside Genesis training.

The model chooses an exercise action, never a scene, file path, script or owner.
All Blender work and the final permission recheck happen on the main thread.
"""
from __future__ import annotations

from collections.abc import Callable
import json
import math
import threading
from typing import Protocol
from uuid import uuid4

from ..mcp import MCPToolResult
from ..sessions import Session
from ..project_context import capture_guard
from ...training import tool_scope
from ...training.primitive_geometry import SHAPES, Vector3, vector3
from .main_thread import Dispatcher, MainThreadRunner, STATUS_DONE


class SceneBackend(Protocol):
    def inspect_scene(self, owner_id: str, attempt_id: str, scene_id: str) -> dict: ...
    def create_blocks(self, owner_id: str, attempt_id: str, scene_id: str,
                      stage: str = "blockout") -> dict: ...
    def adjust_sign(self, owner_id: str, attempt_id: str, scene_id: str,
                    scale: float = .68, target_object_id: str = "") -> dict: ...
    def create_primitive(self, owner_id: str, attempt_id: str, scene_id: str, *,
                         shape: str, name: str, dimensions: Vector3, location: Vector3,
                         request_id: str) -> dict: ...
    def transform_object(self, owner_id: str, attempt_id: str, scene_id: str, *,
                         target_object_id: str, location: Vector3, rotation: Vector3,
                         scale: Vector3) -> dict: ...


def _backend() -> SceneBackend:
    # Resolve only on Blender's main thread: journey_scene imports bpy and
    # shares scene ownership helpers with the training host (cycle boundary).
    from ...training import journey_scene
    return journey_scene


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": required, "additionalProperties": False}}}


_REQUEST = {"type": "string", "description": "Stable ID for this edit. Reuse only when retrying the exact same edit.", "minLength": 1, "maxLength": 128}


def _vector_schema(lower: float, upper: float) -> dict:
    return {"type": "array", "items": {"type": "number", "minimum": lower, "maximum": upper},
            "minItems": 3, "maxItems": 3}


_SCHEMAS = (
    _schema(tool_scope.INSPECT_TOOL,
            "Inspect only this training attempt's practice scene. Returns owned object IDs, roles and dimensions. Available in Plan Mode.", {}, []),
    _schema(tool_scope.CREATE_TOOL,
            "After plan approval, create the practice storefront blockout (body, awning, sign). Never generates media or edits other scenes. Idempotent for the same request ID.",
            {"request_id": _REQUEST}, ["request_id"]),
    _schema(tool_scope.ADJUST_TOOL,
            "After plan approval, set the training sign's final size relative to its standard dimensions. Only the owned sign can change; inspect to obtain its exact object ID. Other objects and data stay unchanged.",
            {"request_id": _REQUEST, "object_id": {"type": "string", "minLength": 1, "maxLength": 128},
             "scale": {"type": "number", "minimum": .35, "maximum": 1.75}},
            ["request_id", "object_id", "scale"]),
    _schema(tool_scope.PRIMITIVE_TOOL,
            "After plan approval, create one small owned cube, cylinder or sphere in the practice scene. At most 32 primitives. Inspect the returned object ID. No arbitrary geometry or scripts.",
            {"request_id": _REQUEST, "shape": {"type": "string", "enum": sorted(SHAPES)},
             "name": {"type": "string", "minLength": 1, "maxLength": 64},
             "dimensions": _vector_schema(.05, 20), "location": _vector_schema(-50, 50)},
            ["request_id", "shape", "name", "dimensions", "location"]),
    _schema(tool_scope.TRANSFORM_TOOL,
            "After plan approval, set an inspected owned mesh object's absolute position, Euler rotation in radians and scale. Never changes camera, lights, geometry, materials or other objects. Repeat the same absolute transform for safe retries.",
            {"request_id": _REQUEST, "object_id": {"type": "string", "minLength": 1, "maxLength": 128},
             "location": _vector_schema(-50, 50), "rotation": _vector_schema(-math.tau, math.tau),
             "scale": _vector_schema(.1, 10)},
            ["request_id", "object_id", "location", "rotation", "scale"]),
)


class TrainingTools:
    def __init__(self, dispatcher: Dispatcher | None = None,
                 backend: Callable[[], SceneBackend] = _backend) -> None:
        self._runner = MainThreadRunner(dispatcher)
        self._backend = backend

    @staticmethod
    def handles(tool_name: str) -> bool:
        return tool_name in tool_scope.READ_TOOLS | tool_scope.WRITE_TOOLS

    def get_openai_tools(self, session: Session) -> list[dict]:
        if tool_scope.scope(session).get("kind") != tool_scope.TRAINING_SCOPE:
            return []
        allowed = tool_scope.allowed_scene_tools(session)
        return [schema for schema in _SCHEMAS if schema["function"]["name"] in allowed]

    def call(self, session: Session, tool_name: str, arguments_json: str,
             cancel: threading.Event, *, timeout: float | None = 120.0) -> MCPToolResult:
        error = tool_scope.check_call(session, tool_name, arguments_json)
        if error or not self.handles(tool_name):
            return MCPToolResult(error or "Unknown training tool", is_error=True)
        arguments = json.loads(arguments_json)
        expected = ({"request_id"} if tool_name == tool_scope.CREATE_TOOL else
                    {"request_id", "object_id", "scale"} if tool_name == tool_scope.ADJUST_TOOL else
                    {"request_id", "shape", "name", "dimensions", "location"} if tool_name == tool_scope.PRIMITIVE_TOOL else
                    {"request_id", "object_id", "location", "rotation", "scale"} if tool_name == tool_scope.TRANSFORM_TOOL else set())
        if set(arguments) != expected:
            return MCPToolResult("Invalid training action arguments", is_error=True)
        if tool_name in tool_scope.WRITE_TOOLS:
            if any(not isinstance(arguments[key], str) or not arguments[key].strip() or len(arguments[key]) > 128
                   for key in expected - {"scale", "dimensions", "location", "rotation"}):
                return MCPToolResult("Invalid training action identity", is_error=True)
        if tool_name == tool_scope.ADJUST_TOOL:
            scale = arguments["scale"]
            if type(scale) not in (int, float) or not math.isfinite(scale) or not .35 <= scale <= 1.75:
                return MCPToolResult("Sign scale must be a finite number between 0.35 and 1.75", is_error=True)
        try:
            if tool_name == tool_scope.PRIMITIVE_TOOL:
                if arguments["shape"] not in SHAPES or len(arguments["name"]) > 64 or any(ord(char) < 32 for char in arguments["name"]):
                    raise ValueError("Choose a supported primitive and a short display name")
                vector3(arguments["dimensions"], .05, 20)
                vector3(arguments["location"], -50, 50)
            elif tool_name == tool_scope.TRANSFORM_TOOL:
                vector3(arguments["location"], -50, 50)
                vector3(arguments["rotation"], -math.tau, math.tau)
                vector3(arguments["scale"], .1, 10)
        except ValueError as exc:
            return MCPToolResult(str(exc), is_error=True)
        frozen_scope = tool_scope.scope(session)
        request_fingerprint = json.dumps([tool_name, arguments], sort_keys=True)
        guard = capture_guard()

        def execute() -> MCPToolResult:
            if not guard() or cancel.is_set():
                return MCPToolResult("The practice action was cancelled or its Blender file changed", is_error=True)
            try:
                with tool_scope.write_lease(session, tool_name, arguments_json) as value:
                    if any(value[key] != frozen_scope[key] for key in tool_scope.IDENTITY_FIELDS):
                        raise ValueError("The active practice attempt changed before dispatch")
                    backend = self._backend()
                    identity = (value["owner_id"], value["attempt_id"], value["scene_id"])
                    # Validation happens for reads and retries as well as writes.
                    before = backend.inspect_scene(*identity)
                    if tool_name == tool_scope.INSPECT_TOOL:
                        return MCPToolResult(json.dumps(before, ensure_ascii=False))
                    request_id = arguments["request_id"]
                    receipts = value.get("receipts", {})
                    if not isinstance(receipts, dict):
                        raise ValueError("Invalid persisted training action receipts")
                    if request_id in receipts:
                        previous = receipts[request_id]
                        if not isinstance(previous, dict) or previous.get("fingerprint") != request_fingerprint:
                            raise ValueError("This request ID already belongs to a different practice edit")
                        return MCPToolResult(json.dumps(previous["result"], ensure_ascii=False))
                    if len(receipts) >= 64:
                        raise ValueError("This practice attempt reached its edit limit; start a new attempt")
                    if tool_name == tool_scope.CREATE_TOOL:
                        result = backend.create_blocks(*identity, stage="blockout")
                    elif tool_name == tool_scope.ADJUST_TOOL:
                        result = backend.adjust_sign(*identity, scale=float(arguments["scale"]),
                                                     target_object_id=arguments["object_id"])
                    elif tool_name == tool_scope.PRIMITIVE_TOOL:
                        result = backend.create_primitive(*identity, shape=arguments["shape"], name=arguments["name"],
                            dimensions=tuple(arguments["dimensions"]), location=tuple(arguments["location"]),
                            request_id=request_id)
                    else:
                        result = backend.transform_object(*identity, target_object_id=arguments["object_id"],
                            location=tuple(arguments["location"]), rotation=tuple(arguments["rotation"]),
                            scale=tuple(arguments["scale"]))
                    for key in ("owner_id", "attempt_id", "scene_id"):
                        if result.get(key) != value[key]:
                            raise ValueError("The practice result did not match its ownership")
                    envelope = {"schema": 1, "training_action": tool_name,
                                "event_id": uuid4().hex, "session_id": session.id,
                                "request_id": request_id, "plan_call_id": tool_scope.approved_plan_id(session),
                                "arguments": dict(arguments), "before": before,
                                **{key: value[key] for key in tool_scope.IDENTITY_FIELDS}, "scene": result}
                    with session.transcript.lock:
                        current = tool_scope.scope(session)
                        current_receipts = dict(current.get("receipts", {}))
                        current_receipts[request_id] = {"fingerprint": request_fingerprint, "result": envelope}
                        session.tool_scope = dict(current, receipts=current_receipts)
                        session.mark_updated()
                    return MCPToolResult(json.dumps(envelope, ensure_ascii=False))
            except (ValueError, RuntimeError, KeyError, TypeError) as exc:
                return MCPToolResult(str(exc), is_error=True)

        status, payload = self._runner.run(execute, cancel, 120.0 if timeout is None else min(120.0, max(0.0, timeout)), context_guard=guard)
        if status != STATUS_DONE or not isinstance(payload, MCPToolResult):
            return MCPToolResult("Training action did not finish: " + status + ". Inspect the existing attempt before retrying; never submit a new generation automatically.", is_error=True)
        return payload
