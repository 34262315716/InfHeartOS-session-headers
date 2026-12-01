"""Private, cancellable Computer Use installation and cached readiness.

Discovery never opens a desktop session or asks for OS permissions. A driver
is ready only after its version, Python/native import and 0.20 API are checked.
Installs use immutable ABI-specific directories and an atomic active pointer;
an interrupted installation cannot replace the last working copy.
"""
from __future__ import annotations

import importlib
import ctypes
from collections import deque
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import platform
import tempfile
import threading
import time
import uuid

from ..logger import logger

CUA_DRIVER_PIP_PACKAGE = "cua-driver"
CUA_DRIVER_IMPORT_NAME = "cua_driver"
CUA_DRIVER_VERSION = "0.20.0"
_API_NAMES = ("CuaDriver", "ConfiguredDriverOptions", "RuntimeAuthorizationOptions",
              "SessionPermissionMode", "create_trusted_session", "TrustedSessionOptions",
              "CaptureScope", "StartSessionInput", "EscalateSessionInput", "EscalationReason")
_API_MEMBERS = (("CuaDriver", "create_configured"), ("SessionPermissionMode", "STANDARD"),
                ("CaptureScope", "WINDOW"), ("CaptureScope", "DESKTOP"),
                ("EscalationReason", "OTHER"))

# Bootstrap pip from Blender's bundled ensurepip wheel if needed. No ensurepip
# install, user-site write, or pip invocation in Blender's own process.
_PIP_BOOTSTRAP = """import importlib.util, pathlib, runpy, sys
if importlib.util.find_spec('pip') is None:
    import ensurepip
    bundled = pathlib.Path(ensurepip.__file__).parent / '_bundled'
    wheels = sorted(bundled.glob('pip-*.whl'))
    if not wheels:
        raise RuntimeError('The bundled Python does not contain pip')
    sys.path.insert(0, str(wheels[-1]))
if '--progress-bar' in sys.argv:
    # Blender 4.2 ships pip with only on/off; newer pip exposes raw bytes.
    # Query this child interpreter's parser instead of guessing by Blender version.
    try:
        from pip._internal.commands import create_command
        choices = create_command('install').parser.get_option('--progress-bar').choices
    except Exception:
        choices = ()
    sys.argv[sys.argv.index('--progress-bar') + 1] = 'raw' if 'raw' in choices else 'off'
sys.argv = ['pip'] + sys.argv[1:]
runpy.run_module('pip', run_name='__main__')
"""

_VERIFY_INSTALL = """import importlib, importlib.metadata, json, pathlib, sys
root = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
module = importlib.import_module('cua_driver')
if not pathlib.Path(module.__file__).resolve().is_relative_to(root):
    raise RuntimeError('Wrong driver origin')
if importlib.metadata.version('cua-driver') != sys.argv[2]:
    raise RuntimeError('Wrong driver version')
for name in json.loads(sys.argv[3]):
    if not hasattr(module, name):
        raise RuntimeError('Missing driver API: ' + name)
for owner, name in json.loads(sys.argv[4]):
    if not hasattr(getattr(module, owner), name):
        raise RuntimeError('Missing driver API: ' + owner + '.' + name)
print('CUA_COMPONENT_VERIFIED')
"""

# Native package imports are isolated even for discovery. Importing arbitrary
# optional wheels while Blender changes scenes is not a safe startup operation.
# Write presence before importing, so a native subprocess crash still preserves
# the distinction between a missing component and a broken installed component.
_PROBE_DRIVER = """import importlib, importlib.metadata, importlib.util, json, pathlib, sys
candidate, search_path, result_path, required, names, members = sys.argv[1:]
sys.path[:0] = json.loads(search_path)
if candidate:
    sys.path.insert(0, candidate)
result = {'installed': False, 'version': '', 'path': '', 'ready': False, 'detail': ''}
def write():
    pathlib.Path(result_path).write_text(json.dumps(result), encoding='utf-8')
try:
    spec = importlib.util.find_spec('cua_driver')
    result['installed'] = spec is not None or bool(candidate)
    result['path'] = spec.origin if spec is not None else candidate
    write()
    if spec is not None:
        module = importlib.import_module('cua_driver')
        version = importlib.metadata.version('cua-driver')
        result['version'] = version
        if candidate and not pathlib.Path(module.__file__).resolve().is_relative_to(pathlib.Path(candidate).resolve()):
            raise RuntimeError('Wrong driver origin')
        if version != required:
            result.update(msgid='Computer Use requires cua-driver {required}; found {actual}', kwargs={'required': required, 'actual': version})
        else:
            missing = next((name for name in json.loads(names) if not hasattr(module, name)), '')
            if not missing:
                missing = next((owner + '.' + name for owner, name in json.loads(members) if not hasattr(getattr(module, owner), name)), '')
            if missing:
                result.update(msgid='Incompatible Computer Use driver API: {name}', kwargs={'name': missing})
            else:
                result['ready'] = True
except Exception as error:
    result['detail'] = str(error)
write()
"""


def _component_root():
    from ..studio.agent.config import default_data_dir
    abi = sys.implementation.cache_tag or f"python-{sys.version_info.major}{sys.version_info.minor}"
    target = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{abi}-{sysconfig.get_platform()}")
    return default_data_dir() / "components" / "cua" / target


COMPLETE_SENTINEL = ".complete.json"


def cua_driver_runtime_tag():
    """Retain the published legacy ABI key for installations made on master."""
    tag = sys.implementation.cache_tag or f"py{sys.version_info.major}{sys.version_info.minor}"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", f"{tag}-{sys.platform}-{platform.machine().lower() or 'unknown'}")


def cua_driver_target(runtime_root=None):
    root = Path(runtime_root) if runtime_root is not None else Path.home() / ".blender_ai_studio" / "agent" / "runtime"
    return root / "python" / CUA_DRIVER_PIP_PACKAGE / cua_driver_runtime_tag()


def _completed_legacy_target(runtime_root=None):
    """Only marker/path reads here; native and metadata validation remains isolated."""
    target = cua_driver_target(runtime_root)
    marker = target / COMPLETE_SENTINEL
    if not marker.is_file():
        return None
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        if (isinstance(data, dict) and data.get("runtime_tag") == cua_driver_runtime_tag()
                and data.get("package", CUA_DRIVER_PIP_PACKAGE) == CUA_DRIVER_PIP_PACKAGE
                and data.get("version")):
            return target.resolve()
    except (ValueError, OSError):
        pass
    return None


def _default_runtime():
    from ..studio.agent.config import AgentConfig
    from ..studio.agent.mcp.runtime_env import MCPRuntime
    config = AgentConfig()
    return MCPRuntime(root=config.mcp_runtime_dir, settings=config.mcp_runtime_settings())


def _hidden_process_options():
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


def _detail(error):
    # pip failures may contain authenticated proxy or index URLs.
    text = re.sub(r"(?i)(https?://)[^/@\s]+:[^/@\s]+@", r"\1***@", str(error))
    return text[-1200:]


def _message(msgid, **kwargs):
    # Lazy import keeps optional component discovery out of package startup.
    from ..studio.agent.mcp.errors import UIMessage
    return UIMessage(msgid, kwargs)


class _ComponentError(Exception):
    def __init__(self, msgid, **kwargs):
        self.message = _message(msgid, **kwargs)
        super().__init__(str(self.message))


def _error_detail(error, *, install=False):
    if isinstance(error, _ComponentError):
        return error.message
    msgid = "Computer Use component installation failed: {detail}" if install else "Computer Use component check failed: {detail}"
    return _message(msgid, detail=_detail(error))


def _host_permissions():
    """Read the host process's macOS grants without displaying a prompt."""
    accessibility = ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
    graphics = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    accessibility.AXIsProcessTrusted.restype = ctypes.c_bool
    graphics.CGPreflightScreenCaptureAccess.restype = ctypes.c_bool
    return bool(accessibility.AXIsProcessTrusted()), bool(graphics.CGPreflightScreenCaptureAccess())


class _Cancelled(Exception):
    pass


class CuaComponentManager:
    def __init__(self, root=None, *, cache_root=None, popen=None, pip_runner=None, importer=None, probe=None,
                 permission_reader=None, runtime_factory=None, platform_name=None):
        self.root = Path(root) if root is not None else _component_root()
        self._default_cache = cache_root is None
        self._cache_root = Path(cache_root) if cache_root is not None else self.root / "cache"
        self._popen = popen or subprocess.Popen
        self._pip_runner = pip_runner
        # Resolve our own installer module on the caller thread, before any
        # background work starts. Optional third-party imports remain isolated.
        from . import cua_driver_pip
        self._pip = cua_driver_pip
        self._legacy_runtime_root = None
        self._discover_legacy = root is None
        self._importer = importer or importlib.import_module
        self._probe = probe or self._probe_subprocess
        self._permission_reader = permission_reader or _host_permissions
        self._search_path = list(sys.path)
        self._probe_env = dict(os.environ)
        self._python = str(sys.executable)
        self._runtime_factory = runtime_factory or _default_runtime
        self._platform = platform_name or sys.platform
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._worker = None
        self._process = None
        self._closed = False
        self._activated_path = None
        self._logs = deque(maxlen=24)
        self._state = dict(state="checking", version="", detail=_message("Checking Computer Use component"),
                           stage="discovery", progress=None, installed=False, path="", can_cancel=False,
                           received=0, total=0, logs=())

    def snapshot(self):
        """Cheap, detached values; callers may read this on every UI frame."""
        with self._lock:
            return dict(self._state)

    def _publish(self, **values):
        if isinstance(values.get("detail"), str) and values["detail"]:
            values["detail"] = _message(values["detail"])
        with self._lock:
            self._state.update(values)

    def _start(self, state, stage, function):
        with self._lock:
            if self._closed or (self._worker is not None and self._worker.is_alive()):
                return False
            self._cancel.clear()
            if state == "installing":
                self._logs.clear()
                self._state.update(received=0, total=0, logs=())
            self._state.update(state=state, stage=stage, progress=None, detail="", can_cancel=state == "installing")
            self._worker = threading.Thread(target=function, name="InfHeartOS-CUA-component", daemon=True)
            self._worker.start()
            return True

    def _active_path(self):
        marker = self.root / "active.json"
        if not marker.is_file():
            if not self._discover_legacy:
                return None
            legacy = cua_driver_target(self._legacy_runtime_root)
            if not legacy.is_dir():
                return None
            self._publish(installed=True)
            target = _completed_legacy_target(self._legacy_runtime_root)
            if target is None:
                raise _ComponentError("Computer Use component files are missing")
            return target
        value = json.loads(marker.read_text(encoding="utf-8"))
        name = value.get("directory", "")
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise _ComponentError("Invalid Computer Use component directory")
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root.resolve()) or not path.is_dir():
            raise _ComponentError("Computer Use component files are missing")
        return path

    def _attach(self, path):
        if path is None:
            return True
        loaded = sys.modules.get(CUA_DRIVER_IMPORT_NAME)
        origin = getattr(loaded, "__file__", "")
        if loaded is not None and (not origin or not Path(origin).resolve().is_relative_to(path)):
            return False
        text = str(path)
        if self._activated_path and self._activated_path != text and self._activated_path in sys.path:
            sys.path.remove(self._activated_path)
        if text not in sys.path:
            sys.path.insert(0, text)
        self._activated_path = text
        importlib.invalidate_caches()
        return True

    def refresh_async(self):
        return self._start("checking", "discovery", self._refresh)

    def _probe_subprocess(self, path):
        if "python" not in Path(self._python).name.lower():
            raise _ComponentError("Blender's Python interpreter is unavailable")
        with tempfile.TemporaryDirectory(prefix="infheartos-cua-check-") as temporary:
            result = Path(temporary) / "result.json"
            try:
                self._run([self._python, "-c", _PROBE_DRIVER, str(path or ""),
                           json.dumps(self._search_path), str(result), CUA_DRIVER_VERSION,
                           json.dumps(_API_NAMES), json.dumps(_API_MEMBERS)], self._probe_env,
                          Path(temporary) / "probe.log", timeout=45)
            except Exception:
                if result.is_file():
                    self._publish(installed=bool(json.loads(result.read_text(encoding="utf-8")).get("installed")))
                raise
            return json.loads(result.read_text(encoding="utf-8"))

    def _refresh(self):
        try:
            self._publish(installed=(self.root / "active.json").is_file())
            path = self._active_path()
            loaded = sys.modules.get(CUA_DRIVER_IMPORT_NAME)
            origin = getattr(loaded, "__file__", "")
            if path and loaded is not None and (not origin or not Path(origin).resolve().is_relative_to(path)):
                self._publish(state="restart_required", stage="complete", installed=True,
                              detail="Restart Blender to load the prepared Computer Use component", path=str(path))
                return
            if self._cancel.is_set():
                raise _Cancelled()
            self._publish(stage="import", detail="Checking Computer Use driver compatibility")
            result = self._probe(path)
            version = result.get("version", "")
            self._publish(installed=bool(result.get("installed")), version=version,
                          path=str(path or result.get("path", "")))
            if not result.get("installed"):
                self._publish(state="missing", stage="complete", detail="Computer Use component is not installed")
                return
            if not result.get("ready"):
                if result.get("msgid"):
                    raise _ComponentError(result["msgid"], **result.get("kwargs", {}))
                raise _ComponentError("Computer Use component check failed: {detail}", detail=_detail(result.get("detail")))
            if self._cancel.is_set():
                raise _Cancelled()
            if self._platform == "darwin":
                accessibility, screen_recording = self._permission_reader()
                if not (accessibility and screen_recording):
                    self._publish(state="permissions", installed=True, version=version, stage="permissions",
                                  detail="Allow Accessibility and Screen Recording for Blender in System Settings")
                    return
            self._publish(state="ready", installed=True, version=version, progress=1.0, stage="complete",
                          detail="Computer Use component is ready")
        except _Cancelled:
            self._publish(state="cancelled", stage="complete", detail="Component check cancelled")
        except Exception as exc:
            self._publish(state="error", stage="check", detail=_error_detail(exc))
            logger.warning("Computer Use component check failed: %s", _detail(exc))
        finally:
            self._publish(can_cancel=False)

    def load_driver(self):
        """First actual tool invocation loads SDK on Blender's main thread."""
        if threading.current_thread() is not threading.main_thread():
            from ..timer import Timer
            return Timer.wait_run(self.load_driver)()
        if self.snapshot()["state"] not in {"ready", "permissions"}:
            raise _ComponentError("Computer Use component is not ready")
        try:
            if not self._attach(self._active_path()):
                self._publish(state="restart_required", detail="Restart Blender to load the prepared Computer Use component")
                raise _ComponentError("Restart Blender to load the prepared Computer Use component")
            return self._importer(CUA_DRIVER_IMPORT_NAME)
        except Exception as exc:
            if self.snapshot()["state"] != "restart_required":
                self._publish(state="error", detail=_error_detail(exc))
            raise

    def install_async(self, runtime=None):
        # Capture settings on the caller's thread; no bpy access inside workers.
        with self._lock:
            if self._closed or (self._worker is not None and self._worker.is_alive()):
                return False
        try:
            runtime = runtime if runtime is not None else self._runtime_factory()
            self._legacy_runtime_root = getattr(runtime, "root", None)
            if self._discover_legacy and self._legacy_runtime_root is not None:
                # The old installer accepts a runtime root explicitly. Preserve
                # that ownership when it differs from the default Agent data dir.
                self.root = Path(self._legacy_runtime_root).parent / "components" / "cua" / self.root.name
                if self._default_cache:
                    self._cache_root = self.root / "cache"
            env = runtime.build_env()
            python = str(runtime.python_executable or sys.executable)
            if "python" not in Path(python).name.lower():
                raise _ComponentError("Blender's Python interpreter is unavailable")
        except Exception as exc:
            self._publish(state="error", detail=_error_detail(exc, install=True), stage="prepare", can_cancel=False)
            return False
        return self._start("installing", "prepare", lambda: self._install(python, env))

    def _record_line(self, raw_line):
        line = _detail(raw_line).strip()
        if not line:
            return
        logger.info("[cua-driver pip] %s", line)
        with self._lock:
            self._logs.append(line)
            self._state["logs"] = tuple(self._logs)
            progress = self._pip.parse_pip_progress(line, self._state["progress"] or 0.0)
            if progress is not None and not self._cancel.is_set():
                self._state.update(detail=_message(progress.message), progress=progress.fraction,
                                   received=progress.received, total=progress.total)

    def _run(self, command, env, log_path, *, timeout=900):
        if self._cancel.is_set():
            raise _Cancelled()
        with open(log_path, "wb") as output:
            process = self._popen(command, env=env, stdin=subprocess.DEVNULL, stdout=output,
                                  stderr=subprocess.STDOUT, **_hidden_process_options())
            with self._lock:
                self._process = process
            started = time.monotonic()
            try:
                while process.poll() is None:
                    if self._cancel.wait(.1):
                        self._stop_process(process)
                        raise _Cancelled()
                    if time.monotonic() - started > timeout:
                        self._stop_process(process)
                        raise _ComponentError("Computer Use component installation timed out")
                if self._cancel.is_set():
                    raise _Cancelled()
                if process.returncode:
                    output.flush()
                    tail = Path(log_path).read_bytes()[-4000:].decode("utf-8", "replace")
                    raise _ComponentError("Computer Use component preparation failed: {detail}", detail=_detail(tail))
            finally:
                with self._lock:
                    if self._process is process:
                        self._process = None

    @staticmethod
    def _stop_process(process):
        if process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)

    def _install(self, python, env):
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            self._publish(stage="waiting", detail="Waiting for another cua-driver installation")
            with self._pip.installation_lock(self.root / ".install.lock", self._cancel):
                self._install_locked(python, env)
        except self._pip.CuaDriverInstallCancelled:
            self._publish(state="cancelled", stage="complete", detail="Component installation cancelled", can_cancel=False)
        except Exception as exc:
            self._publish(state="error", stage="install", detail=_error_detail(exc, install=True), can_cancel=False)

    def _install_locked(self, python, env):
        staging = final = None
        activated = False
        previous_marker = None
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            pointer = self.root / "active.json"
            previous_marker = pointer.read_bytes() if pointer.is_file() else None
            staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=self.root))
            package = staging / "packages"
            env = dict(self._pip.pip_environment(env), PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INPUT="1",
                       PYTHONNOUSERSITE="1", PIP_CACHE_DIR=str(self._cache_root))
            self._publish(stage="download", progress=None, detail="Downloading and installing Computer Use component")
            result = (self._pip_runner or self._pip.run_pip_process)(self._pip.pip_command(package, Path(python)), env,
                    self._cancel, self._record_line, timeout=900)
            if result.returncode:
                raise _ComponentError("Computer Use component preparation failed: {detail}", detail=_detail(self._pip.pip_failure_message(result)))
            self._publish(stage="validate", detail="Checking downloaded Computer Use component", progress=.96)
            self._run([python, "-c", _VERIFY_INSTALL, str(package), CUA_DRIVER_VERSION,
                       json.dumps(_API_NAMES), json.dumps(_API_MEMBERS)], env, staging / "verify.log", timeout=45)
            if self._cancel.is_set():
                raise _Cancelled()
            final = self.root / f"{CUA_DRIVER_VERSION}-{uuid.uuid4().hex[:12]}"
            package.rename(final)
            marker = staging / "active.json"
            marker.write_text(json.dumps({"version": CUA_DRIVER_VERSION, "directory": final.name}), encoding="utf-8")
            with self._lock:
                if self._cancel.is_set():
                    raise _Cancelled()
                self._state.update(stage="activate", can_cancel=False, version=CUA_DRIVER_VERSION)
                os.replace(marker, self.root / "active.json")
                activated = True
            self._refresh()
            if self.snapshot()["state"] == "error":
                # The second isolated check validates the final installed path.
                # Restore the previous pointer if that check fails; the worker
                # never changes the host interpreter's import search path.
                if previous_marker is None:
                    pointer.unlink()
                else:
                    marker.write_bytes(previous_marker)
                    os.replace(marker, pointer)
        except (_Cancelled, self._pip.CuaDriverInstallCancelled):
            self._publish(state="cancelled", stage="complete", detail="Component installation cancelled")
        except Exception as exc:
            self._publish(state="error", stage="install", detail=_error_detail(exc, install=True))
            logger.warning("Computer Use component installation failed: %s", _detail(exc))
        finally:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
            if final is not None and not activated:
                shutil.rmtree(final, ignore_errors=True)
            self._publish(can_cancel=False)

    def cancel(self):
        with self._lock:
            if self._closed or not self._state["can_cancel"]:
                return False
            self._cancel.set()
            self._state.update(detail=_message("Cancelling component installation"), can_cancel=False)
            return True

    def close(self):
        with self._lock:
            self._closed = True
            self._cancel.set()
            worker = self._worker
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=5)


_manager = None
_manager_lock = threading.Lock()


def get_cua_component_manager():
    global _manager
    with _manager_lock:
        if _manager is None or _manager._closed:
            _manager = CuaComponentManager()
            _manager.refresh_async()
        return _manager


def cua_driver_status() -> tuple[bool, str]:
    snapshot = get_cua_component_manager().snapshot()
    return snapshot["state"] in {"ready", "permissions"}, snapshot["version"]


def is_cua_driver_installing() -> bool:
    return get_cua_component_manager().snapshot()["state"] == "installing"


def begin_cua_driver_install() -> bool:
    """Compatibility wrapper for old callers; the manager owns the job."""
    return get_cua_component_manager().install_async()


def finish_cua_driver_install() -> None:
    """Kept for old imports; only the actual worker can complete installation."""
