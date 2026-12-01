"""Native Windows Job Object ownership for MCP process trees.

The stdio transport often starts package runners such as ``uvx`` or ``npx``.
Those launch the actual MCP server as a child process, so terminating only the
runner can leave descendants alive with inherited pipe handles.  A Job Object
gives the add-on explicit ownership of the complete process tree.
"""

from __future__ import annotations

import ctypes
import sys
import threading
from ctypes import wintypes
from typing import NoReturn


_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_PROCESS_TERMINATE = 0x0001
_PROCESS_SET_QUOTA = 0x0100


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


_KERNEL32 = (
    ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    if sys.platform == "win32"
    else None
)

if _KERNEL32 is not None:
    _KERNEL32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _KERNEL32.CreateJobObjectW.restype = wintypes.HANDLE
    _KERNEL32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    _KERNEL32.SetInformationJobObject.restype = wintypes.BOOL
    _KERNEL32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _KERNEL32.OpenProcess.restype = wintypes.HANDLE
    _KERNEL32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _KERNEL32.AssignProcessToJobObject.restype = wintypes.BOOL
    _KERNEL32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _KERNEL32.TerminateJobObject.restype = wintypes.BOOL
    _KERNEL32.CloseHandle.argtypes = [wintypes.HANDLE]
    _KERNEL32.CloseHandle.restype = wintypes.BOOL


def _raise_last_error(action: str) -> NoReturn:
    error_code = ctypes.get_last_error()  # type: ignore[attr-defined]
    detail = ctypes.FormatError(error_code)  # type: ignore[attr-defined]
    raise OSError(error_code, f"{action}: {detail}")


class WindowsJob:
    """Own one Windows process tree and kill it when the handle closes."""

    def __init__(self, handle: int) -> None:
        self._handle: int | None = handle
        self._lock = threading.Lock()

    @classmethod
    def attach(cls, process_id: int) -> "WindowsJob | None":
        """Create a kill-on-close job and assign ``process_id`` to it.

        Non-Windows callers receive ``None`` so the transport can use this
        helper without platform-specific imports or branches.
        """

        kernel32 = _KERNEL32
        if kernel32 is None:
            return None

        raw_job = kernel32.CreateJobObjectW(None, None)
        if not raw_job:
            _raise_last_error("CreateJobObjectW failed")
        job_handle = int(raw_job)
        try:
            limits = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            limits.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not kernel32.SetInformationJobObject(
                wintypes.HANDLE(job_handle),
                _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                ctypes.byref(limits),
                ctypes.sizeof(limits),
            ):
                _raise_last_error("SetInformationJobObject failed")

            raw_process = kernel32.OpenProcess(
                _PROCESS_TERMINATE | _PROCESS_SET_QUOTA,
                False,
                process_id,
            )
            if not raw_process:
                _raise_last_error("OpenProcess failed")
            process_handle = int(raw_process)
            try:
                if not kernel32.AssignProcessToJobObject(
                    wintypes.HANDLE(job_handle),
                    wintypes.HANDLE(process_handle),
                ):
                    _raise_last_error("AssignProcessToJobObject failed")
            finally:
                kernel32.CloseHandle(wintypes.HANDLE(process_handle))
        except BaseException:
            kernel32.CloseHandle(wintypes.HANDLE(job_handle))
            raise
        return cls(job_handle)

    def terminate(self, exit_code: int = 1) -> None:
        """Force every process in the job to exit."""

        kernel32 = _KERNEL32
        if kernel32 is None:
            return
        with self._lock:
            handle = self._handle
            if handle is None:
                return
            if not kernel32.TerminateJobObject(wintypes.HANDLE(handle), exit_code):
                _raise_last_error("TerminateJobObject failed")

    def close(self) -> None:
        """Close the job handle; kill-on-close removes lingering descendants."""

        kernel32 = _KERNEL32
        if kernel32 is None:
            return
        with self._lock:
            handle, self._handle = self._handle, None
        if handle is not None and not kernel32.CloseHandle(wintypes.HANDLE(handle)):
            _raise_last_error("CloseHandle failed")
