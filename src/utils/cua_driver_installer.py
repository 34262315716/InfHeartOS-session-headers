"""Compatibility facade for the shared Computer Use component manager.

This preserves the published preferences/operator API without a second worker,
installation lock or cancellation owner.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from .computer_use_deps import get_cua_component_manager
from .cua_driver_pip import CuaDriverInstallError


@dataclass(frozen=True)
class CuaDriverInstallSnapshot:
    state: str
    message: object
    fraction: float
    received: int
    total: int
    logs: tuple[str, ...]
    error: object

    @property
    def installing(self):
        return self.state in {"installing", "cancelling"}

    @property
    def cancel_requested(self):
        return self.state == "cancelling"


class CuaDriverInstaller:
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def snapshot(self):
        manager = get_cua_component_manager()
        value = manager.snapshot()
        state = value["state"]
        if state in {"ready", "permissions", "restart_required"}:
            state = "installed"
        elif state == "installing" and manager._cancel.is_set():
            state = "cancelling"
        return CuaDriverInstallSnapshot(state, value["detail"], value["progress"] or 0.0,
            value["received"], value["total"], tuple(value["logs"]),
            value["detail"] if state == "error" else "")

    def install_async(self, runtime_root, *, environment=None, python_executable=None):
        import os
        runtime = SimpleNamespace(root=Path(runtime_root), python_executable=python_executable,
                                  build_env=lambda: dict(os.environ if environment is None else environment))
        return get_cua_component_manager().install_async(runtime)

    def install(self, runtime_root, *, environment=None, python_executable=None):
        if not self.install_async(runtime_root, environment=environment, python_executable=python_executable):
            raise CuaDriverInstallError("cua-driver installation already in progress")
        manager = get_cua_component_manager()
        manager._worker.join()
        value = manager.snapshot()
        if value["state"] not in {"ready", "permissions", "restart_required"}:
            raise CuaDriverInstallError(str(value["detail"]))
        return Path(value["path"])

    def cancel(self):
        return get_cua_component_manager().cancel()
