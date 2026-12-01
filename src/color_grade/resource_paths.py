from __future__ import annotations

from pathlib import Path


def default_blend_candidates(resource_root: str | Path, language: str) -> tuple[Path, ...]:
    root = Path(resource_root)
    english = root / "EN" / "Default" / "default.blend"
    if str(language or "").casefold().startswith("zh"):
        return root / "CN" / "default" / "default.blend", english
    return (english,)


def resolve_default_blend_path(resource_root: str | Path, language: str) -> Path:
    candidates = default_blend_candidates(resource_root, language)
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return candidates[0]
