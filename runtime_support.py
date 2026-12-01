"""Dependency-free installation checks, before any Studio or native imports."""

from __future__ import annotations

import platform
import sys


# Versions verified for this build; others still install, with a console note.
TESTED_BLENDER = frozenset({(5, 0), (5, 1), (5, 2), (5, 3)})
MIN_MACOS_MAJOR = 11
PLATFORM_REQUIREMENTS = f"Windows x64 or macOS {MIN_MACOS_MAJOR}+ on Apple Silicon"


def runtime_problem(
    blender_version: tuple[int, ...],
    system: str,
    machine: str,
    mac_version: str,
) -> str:
    """Return an actionable diagnosis without importing host-only modules.

    Only missing native platform builds block startup; the Blender version never does.
    """
    del blender_version
    architecture = machine.lower()
    if system == "win32" and architecture in {"amd64", "x86_64"}:
        return ""
    if system == "darwin" and architecture == "arm64":
        try:
            major = int(mac_version.split(".")[0])
        except (ValueError, IndexError):
            return (
                "InfHeartOS could not determine your macOS version. "
                f"This build requires macOS {MIN_MACOS_MAJOR} or newer on Apple Silicon."
            )
        if major >= MIN_MACOS_MAJOR:
            return ""
        return (
            f"This InfHeartOS build requires macOS {MIN_MACOS_MAJOR}+; found macOS {mac_version}. "
            "Use a build with native dependencies for your macOS version, or update macOS."
        )
    return (
        f"This InfHeartOS build includes native dependencies for {PLATFORM_REQUIREMENTS}; "
        f"found {system}/{machine}. Linux, Intel Mac and Windows ARM are not included. "
        "Use a package built for your operating system and CPU."
    )


def untested_blender_note(blender_version: tuple[int, ...]) -> str:
    if blender_version[:2] in TESTED_BLENDER:
        return ""
    version = ".".join(str(part) for part in blender_version)
    return (
        f"InfHeartOS has been tested on Blender 5.0–5.3; found {version}. "
        "Continuing to load; report any problem you hit."
    )


def check_runtime(blender_version: tuple[int, ...]) -> None:
    note = untested_blender_note(blender_version)
    if note:
        print(note, file=sys.stderr)
    problem = runtime_problem(
        blender_version, sys.platform, platform.machine(), platform.mac_ver()[0]
    )
    if problem:
        raise RuntimeError(problem)
