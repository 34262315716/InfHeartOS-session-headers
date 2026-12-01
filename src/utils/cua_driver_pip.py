"""Pip command, output parsing, and process cancellation for cua-driver."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import threading
import time
import shutil
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TextIO
from contextlib import contextmanager

from .computer_use_deps import CUA_DRIVER_PIP_PACKAGE, CUA_DRIVER_VERSION, _PIP_BOOTSTRAP


PROCESS_POLL_SECONDS = 0.05
PROCESS_KILL_GRACE_SECONDS = 2.0
_RAW_PROGRESS_RE = re.compile(r"^Progress\s+(\d+)\s+of\s+(\d+)$")


class CuaDriverInstallError(RuntimeError):
    """cua-driver could not be installed into its private runtime directory."""


class CuaDriverInstallCancelled(CuaDriverInstallError):
    """The active cua-driver pip process was cancelled by the user."""


@dataclass(frozen=True)
class PipProgress:
    message: str
    fraction: float
    received: int = 0
    total: int = 0


def parse_pip_progress(line: str, current_fraction: float) -> PipProgress | None:
    """Map one pip output line to a monotonic, approximate install stage."""
    text = line.strip()
    raw_progress = _RAW_PROGRESS_RE.fullmatch(text)
    if raw_progress is not None:
        received = int(raw_progress.group(1))
        total = int(raw_progress.group(2))
        ratio = received / total if total > 0 else 0.0
        return PipProgress(
            "Downloading cua-driver…",
            max(current_fraction, 0.15 + 0.6 * max(0.0, min(1.0, ratio))),
            received,
            total,
        )

    lower = text.lower()
    stages = (
        (
            ("collecting ", "looking in indexes:"),
            "Resolving cua-driver dependencies…",
            0.08,
        ),
        (("downloading ", "using cached "), "Downloading cua-driver…", 0.15),
        (("installing collected packages:",), "Installing cua-driver…", 0.85),
        (
            ("successfully installed ",),
            "Verifying cua-driver installation…",
            0.95,
        ),
    )
    for prefixes, message, fraction in stages:
        if lower.startswith(prefixes):
            return PipProgress(message, max(current_fraction, fraction))
    return None


def raise_if_cancelled(cancel: threading.Event) -> None:
    if cancel.is_set():
        raise CuaDriverInstallCancelled("cua-driver installation cancelled")


@contextmanager
def installation_lock(lock_dir: Path, cancel: threading.Event, *, timeout=120.0):
    """Serialize ABI-specific installation transactions across Blender processes."""
    deadline = time.monotonic() + timeout
    while True:
        raise_if_cancelled(cancel)
        try:
            lock_dir.mkdir()
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise CuaDriverInstallError("Timed out waiting for another cua-driver installation")
            cancel.wait(PROCESS_POLL_SECONDS)
    try:
        yield
    finally:
        shutil.rmtree(lock_dir, ignore_errors=True)


def pip_command(
    staging: Path,
    python_executable: Path | None,
) -> list[str]:
    executable = (
        str(python_executable)
        if python_executable is not None
        else str(sys.executable)
    )
    if not executable:
        raise CuaDriverInstallError("Cannot locate the Blender Python executable")
    return [
        executable,
        "-c",
        _PIP_BOOTSTRAP,
        "install",
        f"{CUA_DRIVER_PIP_PACKAGE}=={CUA_DRIVER_VERSION}",
        "--target",
        str(staging),
        "--only-binary=:all:",
        "--progress-bar",
        "raw",
        "--disable-pip-version-check",
        "--no-input",
        "--no-warn-script-location",
    ]


def pip_environment(
    environment: Mapping[str, str] | None,
) -> dict[str, str]:
    child_env = dict(os.environ if environment is None else environment)
    child_env.pop("PIP_USER", None)
    child_env.pop("PIP_TARGET", None)
    child_env.pop("PIP_PREFIX", None)
    child_env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    child_env["PIP_NO_INPUT"] = "1"
    return child_env


def pip_failure_message(result: subprocess.CompletedProcess[str]) -> str:
    output = "\n".join(
        part.strip()
        for part in (result.stdout, result.stderr)
        if part and part.strip()
    )
    if len(output) > 2000:
        output = "…" + output[-1999:]
    detail = output or "pip produced no diagnostic output"
    return f"pip exited with code {result.returncode}:\n{detail}"


def _terminate_process_tree(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            try:
                process.terminate()
            except OSError:
                pass
    else:
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except OSError:
            try:
                process.kill()
            except OSError:
                pass

    try:
        process.wait(timeout=PROCESS_KILL_GRACE_SECONDS)
        return
    except subprocess.TimeoutExpired:
        pass
    if os.name == "posix":
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    else:
        try:
            process.kill()
        except OSError:
            pass
    try:
        process.wait(timeout=PROCESS_KILL_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass


def _read_process_output(
    stream: TextIO,
    output: deque[str],
    on_line: Callable[[str], None],
) -> None:
    try:
        for raw_line in stream:
            line = raw_line.rstrip("\r\n")
            if line:
                output.append(line)
                on_line(line)
    except (OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def run_pip_process(
    command: list[str],
    environment: Mapping[str, str],
    cancel: threading.Event,
    on_line: Callable[[str], None],
    *,
    timeout: float = 900.0,
) -> subprocess.CompletedProcess[str]:
    """Run pip with live merged output and terminate its process tree on cancel."""
    raise_if_cancelled(cancel)
    creationflags = 0
    if sys.platform == "win32":
        creationflags = (
            subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    on_line("Starting pip install for cua-driver")
    process = subprocess.Popen(
        command,
        env=dict(environment),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
        creationflags=creationflags,
        start_new_session=os.name == "posix",
    )
    if process.stdout is None:
        _terminate_process_tree(process)
        raise CuaDriverInstallError("Cannot read output from the pip process")

    output: deque[str] = deque(maxlen=200)
    reader = threading.Thread(
        target=_read_process_output,
        args=(process.stdout, output, on_line),
        name="CuaDriverPipOutput",
        daemon=True,
    )
    reader.start()
    started = time.monotonic()
    try:
        while process.poll() is None:
            if cancel.wait(PROCESS_POLL_SECONDS):
                on_line("Cancellation requested; terminating pip")
                _terminate_process_tree(process)
                raise CuaDriverInstallCancelled(
                    "cua-driver installation cancelled"
                )
            if time.monotonic() - started > timeout:
                _terminate_process_tree(process)
                raise CuaDriverInstallError("Computer Use component installation timed out")
        reader.join(timeout=PROCESS_KILL_GRACE_SECONDS)
        raise_if_cancelled(cancel)
        return subprocess.CompletedProcess(
            command,
            process.returncode,
            "\n".join(output),
            "",
        )
    finally:
        if process.poll() is None:
            _terminate_process_tree(process)
        reader.join(timeout=PROCESS_KILL_GRACE_SECONDS)
