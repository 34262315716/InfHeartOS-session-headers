"""On-disk layout and activation of the downloaded local image AI components."""

from __future__ import annotations

import importlib
import os
import platform
import re
import sys
import sysconfig
from pathlib import Path
from types import ModuleType

from ...agent.config import default_data_dir
from ....logger import logger
from .catalog import Artifact, ModelSpec, RuntimeSpec, select_runtime

COMPLETE_SENTINEL = ".complete.json"
_RUNTIME_PACKAGE = "onnxruntime"


def default_root() -> Path:
    return default_data_dir() / "components" / "local_ai"


def current_runtime() -> RuntimeSpec | None:
    return select_runtime(sys.version_info.minor if sys.version_info.major == 3 else -1,
                          sys.platform, platform.machine())


def _abi_tag() -> str:
    abi = sys.implementation.cache_tag or f"python-{sys.version_info.major}{sys.version_info.minor}"
    return re.sub(r"[^A-Za-z0-9_.-]", "_", f"{abi}-{sysconfig.get_platform()}")


class LocalAIStore:
    """Content-addressed component directories; every path embeds its SHA-256."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or default_root()

    @property
    def downloads_dir(self) -> Path:
        return self.root / "downloads"

    def runtime_dir(self, spec: RuntimeSpec) -> Path:
        return self.root / "runtime" / _abi_tag() / spec.artifact.sha256[:16]

    def model_path(self, spec: ModelSpec) -> Path:
        artifact = spec.artifact
        return self.root / "models" / spec.id / artifact.sha256[:16] / artifact.filename

    def runtime_ready(self, spec: RuntimeSpec) -> bool:
        target = self.runtime_dir(spec)
        return (target / COMPLETE_SENTINEL).is_file() and (target / _RUNTIME_PACKAGE / "__init__.py").is_file()

    def model_ready(self, spec: ModelSpec) -> bool:
        """Size check only: the SHA-256 was verified before the file was moved in."""
        try:
            return self.model_path(spec).stat().st_size == spec.artifact.size
        except OSError:
            return False

    def missing(self, runtime: RuntimeSpec, models: tuple[ModelSpec, ...]) -> tuple[Artifact, ...]:
        pending = [] if self.runtime_ready(runtime) else [runtime.artifact]
        pending += [spec.artifact for spec in models if not self.model_ready(spec)]
        return tuple(pending)


def _module_dir(module: ModuleType) -> str:
    path = module.__spec__.origin if module.__spec__ is not None else None
    return os.path.dirname(path) if path else ""


def activate_runtime(store: LocalAIStore, spec: RuntimeSpec) -> ModuleType:
    """Import the installed onnxruntime, evicting any copy loaded from elsewhere."""
    target = store.runtime_dir(spec)
    if not store.runtime_ready(spec):
        raise RuntimeError("The local AI runtime is not installed")
    target_str = str(target)
    loaded = sys.modules.get(_RUNTIME_PACKAGE)
    if loaded is not None and _module_dir(loaded).startswith(target_str):
        return loaded
    stale = [name for name in sys.modules if name == _RUNTIME_PACKAGE or name.startswith(_RUNTIME_PACKAGE + ".")]
    for name in stale:
        del sys.modules[name]
    if stale:
        logger.info("Local AI evicted %d onnxruntime module(s) loaded from another path", len(stale))
    if target_str in sys.path:
        sys.path.remove(target_str)
    sys.path.insert(0, target_str)
    importlib.invalidate_caches()
    module = importlib.import_module(_RUNTIME_PACKAGE)
    logger.info("Local AI runtime onnxruntime %s loaded from %s", module.__version__, target_str)
    return module
