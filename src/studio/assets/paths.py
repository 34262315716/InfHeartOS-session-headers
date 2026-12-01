from __future__ import annotations

import json
import os
import platform
import tempfile
from pathlib import Path
from typing import Mapping
from uuid import uuid4


ASSET_ROOT_ENV = "BLENDER_AI_STUDIO_ASSET_ROOT"
APP_DIR_NAME = "BlenderAIStudio"
LOCATOR_FILE_NAME = "library_location.json"


class AssetLibraryPathError(RuntimeError):
    pass


def user_data_base(
    *,
    platform_name: str | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> Path:
    system = platform_name or platform.system()
    env = os.environ if environ is None else environ
    user_home = Path.home() if home is None else Path(home)
    if system == "Windows":
        raw = env.get("LOCALAPPDATA") or env.get("APPDATA")
        return Path(raw) if raw else user_home / "AppData" / "Local"
    if system == "Darwin":
        return user_home / "Library" / "Application Support"
    raw = env.get("XDG_DATA_HOME")
    return Path(raw) if raw else user_home / ".local" / "share"


def app_data_dir(**kwargs) -> Path:
    return user_data_base(**kwargs) / APP_DIR_NAME


def _purpose_segment(purpose: str) -> str:
    name = purpose.strip()
    if not name or name in {".", ".."} or any(sep in name for sep in ("/", "\\", ":")):
        raise ValueError(f"Storage purpose must be one folder name: {purpose!r}")
    return name


def app_cache_dir(purpose: str, **kwargs) -> Path:
    """Rebuildable data (thumbnails, downloads, derived files) for one feature.

    Deleting it loses nothing the user made; the feature recreates it on demand.
    """
    return app_data_dir(**kwargs) / "cache" / _purpose_segment(purpose)


def app_temp_dir(purpose: str, *, temp_root: Path | None = None) -> Path:
    """Short-lived files for one feature, under the system temp folder.

    Use only for files nothing needs after the current operation or session.
    """
    base = Path(tempfile.gettempdir()) if temp_root is None else Path(temp_root)
    return base / APP_DIR_NAME / _purpose_segment(purpose)


def locator_path(**kwargs) -> Path:
    return app_data_dir(**kwargs) / LOCATOR_FILE_NAME


def _normalize_path(raw: str, *, home: Path | None = None) -> Path:
    if not raw.strip():
        raise AssetLibraryPathError("Asset library path is empty")
    user_home = Path.home() if home is None else Path(home)
    expanded = os.path.expandvars(raw.strip())
    if expanded.startswith("~"):
        expanded = str(user_home) + expanded[1:]
    return Path(expanded).resolve(strict=False)


def resolve_asset_root(
    *,
    platform_name: str | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> Path:
    env = os.environ if environ is None else environ
    if env.get(ASSET_ROOT_ENV):
        return _normalize_path(env[ASSET_ROOT_ENV], home=home)

    kwargs = {"platform_name": platform_name, "environ": env, "home": home}
    pointer = locator_path(**kwargs)
    if pointer.exists():
        try:
            data = json.loads(pointer.read_text(encoding="utf-8"))
            return _normalize_path(str(data.get("asset_root") or ""), home=home)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            raise AssetLibraryPathError(f"Invalid asset library locator: {pointer}") from exc
    return app_data_dir(**kwargs) / "assets"


def write_asset_root_locator(asset_root: Path, **kwargs) -> Path:
    pointer = locator_path(**kwargs)
    pointer.parent.mkdir(parents=True, exist_ok=True)
    tmp = pointer.with_name(f".{pointer.name}.{uuid4().hex}.tmp")
    payload = {"asset_root": str(Path(asset_root).resolve(strict=False))}
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        json.loads(tmp.read_text(encoding="utf-8"))
        os.replace(tmp, pointer)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return pointer
