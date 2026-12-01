"""Cached capability readiness and a cancellable, frozen preparation batch.

The UI only reads snapshots. A single coordinator observes existing worker
snapshots; explicit refresh requests run local diagnostics, and only explicit
prepare requests may install a dependency or reconnect an enabled MCP server.
No Blender data, provider requests, desktop sessions or permission prompts are
accessed here. Installation does not authorize computer actions.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from copy import deepcopy
import ntpath
import os
import threading
import time

from ...logger import logger
from .mcp.errors import UIMessage, UIMessageLines, message_from_exception


_POLL_SECONDS = 0.2
_STEP_TIMEOUT = 1200.0
_CHECK_TIMEOUT = 60.0
_RESOLVED = {"ready", "configured", "optional"}
_BUSY = {"busy", "installing", "checking"}


def _item(identifier, label, state, detail="", action="none", required=False, **extra):
    return {
        "id": identifier, "label": label, "state": state, "detail": detail,
        "action": action, "required": bool(required), "progress": None, **extra,
    }


def _progress(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return max(0.0, min(1.0, float(value)))
    return None


def _windows_path(value: str) -> str:
    """Normalize a saved Windows path without touching the filesystem."""

    value = os.path.expandvars(str(value or "").strip())
    if not value:
        return ""
    return ntpath.normcase(ntpath.abspath(value))


def _is_cleanup_prone_history_path(
    path: str,
    *,
    environment: Mapping[str, str] | None = None,
) -> bool:
    """Return whether *path* is inside a C-drive temporary directory."""

    normalized = _windows_path(path)
    if not normalized or ntpath.splitdrive(normalized)[0] != "c:":
        return False
    environment = os.environ if environment is None else environment
    roots = {_windows_path(r"C:\Temp")}
    roots.update(
        _windows_path(environment.get(name, ""))
        for name in ("TEMP", "TMP")
    )
    for root in roots:
        if not root or ntpath.splitdrive(root)[0] != "c:":
            continue
        try:
            if ntpath.commonpath((normalized, root)) == root:
                return True
        except ValueError:
            continue
    return False


class ComponentReadinessService:
    """One service owned by AgentService; close it before stopping dependencies.

    Construction and snapshot() do no work. Call refresh() once after the Agent
    service has finished initialization, and after configuration changes. The
    coordinator then keeps connection/installer states current without rerunning
    executable probes. It never starts an unconfigured or disabled extension.
    """

    def __init__(self, agent_service, cua_manager):
        self._agent = agent_service
        self._cua = cua_manager
        self._lock = threading.RLock()
        self._dispatch_lock = threading.Lock()
        self._wake = threading.Event()
        self._closed = threading.Event()
        self._cancelled = threading.Event()
        self._thread = None
        self._refresh_requested = False
        self._checking = False
        self._check_started = 0.0
        self._queue = deque()
        self._active = None
        self._active_started = 0.0
        self._batch_running = False
        self._total = 0
        self._completed = 0
        self._computer_requested = False
        self._error = None
        self._notice = None
        # Blender preferences are main-thread-owned. The component-center UI
        # copies this plain value through update_generation_history_path().
        self._generation_history_path = ""
        self._snapshot = {
            "revision": 0,
            "state": "checking", "items": [], "busy": False,
            "checking": True, "can_prepare": False, "pending": 0,
            "progress": None, "completed": 0, "total": 0,
            "detail": UIMessage("Checking components…"), "can_cancel": False,
        }

    def snapshot(self) -> dict:
        """Return isolated cached values; never inspect files or start workers."""
        with self._lock:
            return deepcopy(self._snapshot)

    @property
    def revision(self) -> int:
        """Cheap change token: snapshot() differs only after this advances."""
        with self._lock:
            return self._snapshot["revision"]

    def _ensure_worker(self):
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._worker, name="InfHeartOSComponents", daemon=True,
            )
            self._thread.start()
        self._wake.set()

    def refresh(self) -> bool:
        """Queue local runtime/native-load checks; no network or desktop call."""
        with self._lock:
            if self._closed.is_set():
                return False
            self._refresh_requested = True
            self._error = None
            self._notice = None
            self._snapshot["checking"] = True
            self._snapshot["revision"] += 1
            if not self._batch_running:
                self._snapshot["state"] = "checking"
                self._snapshot["can_prepare"] = False
            self._ensure_worker()
        return True

    def update_generation_history_path(self, path: str) -> bool:
        """Accept a main-thread preference snapshot for background diagnosis."""

        with self._lock:
            if self._closed.is_set():
                return False
            value = str(path or "")
            changed = value != self._generation_history_path
            self._generation_history_path = value
            if changed:
                self._wake.set()
        return changed

    def prepare(self, include_computer: bool = False) -> bool:
        """Freeze the currently required steps, then execute them serially.

        Optional computer preparation must be explicitly requested. Existing
        snapshots determine the batch, so configuration changes cannot silently
        append new work while an installation is in progress.
        """
        with self._lock:
            if (self._closed.is_set() or self._batch_running
                    or self._snapshot.get("checking")):
                return False
            items = self._snapshot["items"]
            tasks = []
            for item in items:
                if (item["id"] in {"uv", "node"} and item["required"]
                        and item["action"] in {"prepare", "retry"}):
                    tasks.append(("runtime", item["id"]))
            computer = next((i for i in items if i["id"] == "computer"), None)
            if computer is not None and (include_computer or computer["required"]):
                self._computer_requested = True
                if computer["action"] in {"prepare", "retry"}:
                    tasks.append(("computer", "computer"))
            for item in items:
                if (item["id"].startswith("mcp:") and item["required"]
                        and item.get("retryable") and item["state"] != "ready"):
                    tasks.append(("mcp", item["name"]))
            if not tasks:
                return False
            self._queue = deque(tasks)
            self._active = None
            self._total = len(tasks)
            self._completed = 0
            self._batch_running = True
            self._cancelled.clear()
            self._error = None
            self._notice = None
            self._snapshot.update(
                state="busy", busy=True, can_prepare=False, can_cancel=True,
                progress=0.0, completed=0, total=self._total,
                revision=self._snapshot["revision"] + 1,
            )
            self._ensure_worker()
        return True

    def cancel(self) -> bool:
        """Stop the active owned step and discard every not-yet-started step."""
        with self._lock:
            if not self._batch_running:
                return False
            self._cancelled.set()
            self._queue.clear()
            active = self._active
            self._notice = UIMessage("Preparation cancelled; completed components are kept")
        # Do not hold our lock while calling another service's cancellation.
        self._cancel_step(active)
        self._wake.set()
        return True

    def close(self) -> None:
        self._closed.set()
        self.cancel()
        self._wake.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=0.75)

    def _cancel_step(self, step):
        if step is None:
            return
        kind, identifier = step
        try:
            if kind == "runtime":
                installer = self._agent.runtime_installer
                if installer is not None:
                    installer.cancel(identifier)
            elif kind == "computer":
                self._cua.cancel()
            elif kind == "mcp":
                self._agent.mcp.stop(identifier)
        except Exception:
            logger.exception("[Components] cancelling %s failed", identifier)

    def _start_refresh(self):
        self._checking = True
        self._check_started = time.monotonic()
        self._agent.run_mcp_doctor(include_network=False)
        self._cua.refresh_async()

    def _sources(self):
        doctor = self._agent.mcp_doctor.snapshot()
        installer = self._agent.runtime_installer
        installs = installer.snapshot() if installer is not None else {}
        connections = {entry["name"]: entry for entry in self._agent.mcp.snapshot()}
        return doctor, installs, connections, self._cua.snapshot()

    def _worker(self):
        while not self._closed.is_set():
            self._wake.wait(_POLL_SECONDS)
            self._wake.clear()
            if self._closed.is_set():
                break
            try:
                with self._lock:
                    refresh = self._refresh_requested
                    self._refresh_requested = False
                if refresh:
                    self._start_refresh()
                sources = self._sources()
                doctor, _installs, _connections, cua = sources
                if self._checking:
                    if not doctor.get("running") and cua.get("state") != "checking":
                        self._checking = False
                    elif time.monotonic() - self._check_started > _CHECK_TIMEOUT:
                        self._checking = False
                        self._error = UIMessage("Component checks timed out; try checking again")
                self._advance_batch(sources)
                self._publish(*sources)
            except Exception as exc:
                logger.exception("[Components] background coordination failed")
                with self._lock:
                    self._error = message_from_exception(exc)
                    self._queue.clear()
                    active, self._active = self._active, None
                    self._batch_running = False
                    self._checking = False
                    self._snapshot.update(
                        state="error", busy=False, checking=False,
                        can_prepare=False, can_cancel=False, detail=self._error,
                        revision=self._snapshot["revision"] + 1,
                    )
                self._cancel_step(active)
                return

    def _advance_batch(self, sources):
        doctor, installs, connections, cua = sources
        with self._lock:
            if not self._batch_running:
                return
            active = self._active
            cancelled = self._cancelled.is_set() or self._closed.is_set()
            if active is not None:
                kind, identifier = active
                state = (installs.get(identifier, {}) if kind == "runtime"
                         else cua if kind == "computer"
                         else connections.get(identifier, {}))
                status = str(state.get("state" if kind != "mcp" else "status", ""))
                busy = status in {"installing", "checking", "starting"}
                if busy:
                    if time.monotonic() - self._active_started > _STEP_TIMEOUT:
                        self._cancel_step(active)
                        self._error = UIMessage("Component preparation timed out")
                        self._queue.clear()
                    else:
                        return
                success = status in {"installed", "ready"}
                if not success and not cancelled:
                    detail = (state.get("error") or state.get("detail")
                              or UIMessage("Component needs attention before continuing"))
                    if status in {"permissions", "restart_required"}:
                        self._notice = detail
                    else:
                        self._error = detail
                    self._queue.clear()
                self._active = None
                if success:
                    self._completed += 1
            if cancelled:
                self._queue.clear()
            if not self._queue:
                self._batch_running = False
                # A final local check establishes usability after installation.
                self._refresh_requested = not self._closed.is_set()
                return
            if cancelled or self._closed.is_set():
                return
            step = self._queue.popleft()
            kind, identifier = step
            # A server disabled/removed while preparing must never be restarted.
            if kind == "mcp":
                entry = connections.get(identifier)
                if (entry is None or not entry.get("enabled", True)
                        or entry.get("user_stopped")):
                    self._error = UIMessage("Extension configuration changed; check components again")
                    self._queue.clear()
                    return
                if entry.get("status") == "ready":
                    self._completed += 1
                    return
                # Do not retry a connection with unmanaged dependencies missing.
                report = doctor.get("report") or {}
                diagnosis = next((s for s in report.get("servers", [])
                                  if s["name"] == identifier), None)
                if diagnosis and any(key not in {"uv", "node"}
                                     for key in diagnosis.get("missing", [])):
                    self._error = UIMessage("Configure the missing dependency before connecting")
                    self._queue.clear()
                    return
            self._active = step
            self._active_started = time.monotonic()
        # Calls into MCP can stop a child process. Never hold the snapshot lock
        # across them: the UI must remain responsive throughout preparation.
        with self._dispatch_lock:
            if self._cancelled.is_set() or self._closed.is_set():
                return
            if kind == "runtime":
                started = self._agent.install_managed_runtime(identifier, restart_errors=False)
            elif kind == "computer":
                started = self._cua.install_async(runtime=self._agent.mcp.runtime)
            else:
                self._agent.mcp.restart(identifier)
                started = True
            # If cancellation arrived during dispatch, immediately cancel the
            # operation we just started. No following step may be dispatched.
            if self._cancelled.is_set() or self._closed.is_set():
                self._cancel_step(step)
            if not started:
                with self._lock:
                    self._active = None
                    self._queue.clear()
                    self._error = UIMessage("Component is already busy; try again when it finishes")

    def _publish(self, doctor, installs, connections, cua):
        report = doctor.get("report") or {}
        probes = report.get("probes") or {}
        config = self._agent.config
        configs = config.mcp_server_configs()
        diagnoses = {entry["name"]: entry for entry in report.get("servers", [])}
        required_keys = {
            requirement["key"]
            for name, diagnosis in diagnoses.items()
            if name in configs and configs[name].get("enabled", True)
            for requirement in diagnosis.get("requirements", [])
        }
        requirements = {r["key"]: r for d in diagnoses.values()
                        for r in d.get("requirements", [])}
        blender_enabled = config.blender_tools_enabled()
        items = [_item(
            "blender", "Blender Scene Tools", "ready" if blender_enabled else "optional",
            UIMessage("Built in; no extra runtime needed") if blender_enabled
            else UIMessage("Built-in scene tools are disabled"),
            "none" if blender_enabled else "configure", blender_enabled,
        )]
        with self._lock:
            path = self._generation_history_path
        in_temp = _is_cleanup_prone_history_path(path)
        detail = (
            UIMessage(
                "The current path is a temporary directory. Generation history "
                "may be removed by cleanup software; "
                "please change the generation history path"
            )
            if in_temp else UIMessage("Generation history is stored in a custom folder")
        )
        items.append(_item(
            "history_path", "Generation history path",
            "attention" if in_temp else "ready", detail,
            "configure" if in_temp else "none", in_temp, path=path,
        ))
        for key in dict.fromkeys(["uv", "node", *requirements]):
            required = key in required_keys
            probe = probes.get(key) or {}
            install = installs.get(key) or {}
            label = {"uv": "Python Extensions", "node": "JavaScript Extensions"}.get(
                key, str((requirements.get(key) or {}).get("label", key)))
            usable = bool(probe.get("usable", probe.get("found") and not probe.get("error")))
            managed = key in {"uv", "node"}
            installable = managed and not (probe.get("selected") and not usable)
            if install.get("state") == "installing":
                state, detail, action = "busy", install.get("progress"), "none"
            elif usable:
                state, detail, action = "ready", UIMessage("Available"), "none"
                if probe.get("selection_missing"):
                    state, detail, action = "attention", probe.get("error"), "configure"
            elif self._checking or not report:
                state, detail, action = "checking", UIMessage("Checking…"), "none"
            else:
                error = install.get("error") or probe.get("error")
                state = "error" if install.get("state") == "error" or probe.get("found") else "missing"
                detail = error or UIMessage("Not installed")
                action = ("retry" if state == "error" else "prepare") if installable else "configure"
            if not required and state not in {"ready", "busy", "checking"}:
                state, action = "optional", "none"
                detail = UIMessage("Not needed by enabled extensions")
            items.append(_item(key, label, state, detail, action, required,
                               progress=_progress(install.get("fraction")) if state == "busy" else None))
        by_id = {item["id"]: item for item in items}
        for name, entry in configs.items():
            enabled = bool(entry.get("enabled", True))
            connection = connections.get(name) or {}
            diagnosis = diagnoses.get(name)
            dependencies = [by_id[r["key"]] for r in (diagnosis or {}).get("requirements", [])]
            missing_keys = set((diagnosis or {}).get("missing", []))
            missing = [item for item in dependencies if item["id"] in missing_keys]
            status = connection.get("status", "stopped")
            retryable = enabled and not connection.get("user_stopped")
            if not enabled:
                state, detail, action = "optional", UIMessage("Extension is disabled"), "configure"
            elif self._checking or diagnosis is None:
                state, detail, action = "checking", UIMessage("Checking…"), "none"
            elif missing:
                state = "missing"
                detail = UIMessage("Required components: {components}", {
                    "components": UIMessageLines(tuple(UIMessage(item["label"]) for item in missing)),
                })
                action = "prepare" if any(i["action"] in {"prepare", "retry"} for i in missing) else "configure"
                retryable = retryable and all(i["action"] in {"prepare", "retry"} or i["state"] in _BUSY for i in missing)
            elif status == "ready":
                state, detail, action = "ready", UIMessage("Connected"), "none"
            elif status == "starting":
                state, detail, action = "busy", connection.get("progress") or UIMessage("Connecting…"), "none"
            elif status == "error":
                state, detail, action = "error", connection.get("error") or UIMessage("Connection failed"), "retry"
            else:
                state, detail = "attention", UIMessage("Extension is stopped")
                action = "retry" if retryable else "configure"
            items.append(_item("mcp:" + name, name, state, detail, action, enabled,
                               name=name, retryable=retryable))
        computer_state = str(cua.get("state", "checking"))
        computer_required = self._computer_requested or bool(cua.get("installed"))
        computer_action = {
            "missing": "prepare", "error": "retry", "cancelled": "prepare",
            "permissions": "permissions", "restart_required": "configure",
        }.get(computer_state, "none")
        computer_detail = cua.get("detail") or UIMessage("Optional desktop control")
        if computer_state in {"missing", "cancelled"} and not computer_required:
            computer_state = "optional"
        items.append(_item(
            "computer", "Computer Use", computer_state, computer_detail,
            computer_action, computer_required,
            progress=_progress(cua.get("progress")),
        ))
        model_key = config.default_model_key
        model = config.resolve_model(model_key) if model_key else None
        configured = bool(model and str(getattr(model, "base_url", "")).strip())
        items.append(_item(
            "model_service", "AI Model Service", "configured" if configured else "not_configured",
            UIMessage("Model configured; connection not checked") if configured
            else UIMessage("Choose a model service in Agent settings"),
            "configure", False,
        ))
        with self._lock:
            pending_items = [i for i in items if i["required"] and i["state"] not in _RESOLVED]
            busy = self._batch_running or any(i["state"] in {"busy", "installing"} for i in items)
            pending = sum(i["state"] not in _BUSY for i in pending_items)
            checking = self._checking
            if busy:
                state = "busy"
            elif checking:
                state = "checking"
            elif self._error or doctor.get("error") or any(i["state"] == "error" for i in pending_items):
                state = "error"
            elif any(i["state"] in {"permissions", "restart_required", "attention"} for i in pending_items):
                state = "attention"
            elif pending_items:
                state = "missing"
            else:
                state = "ready"
            active_fraction = 0.0
            if self._active:
                kind, identifier = self._active
                raw = installs.get(identifier, {}).get("fraction") if kind == "runtime" else cua.get("progress") if kind == "computer" else None
                active_fraction = _progress(raw)
            progress = ((self._completed + active_fraction) / self._total
                        if self._batch_running and self._total and active_fraction is not None else None)
            can_prepare = not busy and not checking and any(
                i["required"] and i["action"] in {"prepare", "retry"}
                for i in items
            )
            snapshot = {
                "state": state, "items": items, "busy": busy, "checking": checking,
                "can_prepare": can_prepare, "pending": pending, "progress": progress,
                "completed": self._completed, "total": self._total,
                "can_cancel": self._batch_running and not self._cancelled.is_set(),
                "detail": self._error or doctor.get("error") or self._notice or "",
            }
            previous = {k: v for k, v in self._snapshot.items() if k != "revision"}
            snapshot["revision"] = self._snapshot["revision"] + int(snapshot != previous)
            self._snapshot = snapshot


__all__ = ["ComponentReadinessService"]
