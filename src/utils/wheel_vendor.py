"""
多版本兼容设计:
- vendor 落点在 `<tempfile.gettempdir()>/blender_ai_studio_vendor/<package>/<wheel_id>/`,
  插件目录与 vendor 解耦, 卸载插件无残留;
- 每个 wheel 一个版本目录(`<ver>-<py>-<abi>-<plat>`), 不覆盖被锁文件;
- 解压走跨进程 lock + `.<pid>.tmp` 中转 + 原子 rename, 多 Blender 进程并发安全;
- 旧版本目录尝试清理, 锁定中失败则静默忽略。
"""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import time
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

VENDOR_NAMESPACE = "blender_ai_studio_vendor"
COMPLETE_SENTINEL = ".complete.json"
LOCK_TIMEOUT_SECONDS = 120.0
LOCK_POLL_SECONDS = 0.1


@dataclass(frozen=True)
class VendorSpec:
    distribution: str
    import_name: str
    wheels_dir_name: tuple[str, ...]


SLIMGUI_VENDOR = VendorSpec(
    distribution="slimgui",
    import_name="slimgui",
    wheels_dir_name=("External", "slimgui_wheels"),
)
FRAGFX_VENDOR = VendorSpec(
    distribution="fragfx",
    import_name="fragfx",
    wheels_dir_name=("External", "fragfx_wheels"),
)
PYPINYIN_VENDOR = VendorSpec(
    distribution="pypinyin",
    import_name="pypinyin",
    wheels_dir_name=("External", "pypinyin_wheels"),
)
VTRACER_VENDOR = VendorSpec(
    distribution="vtracer",
    import_name="vtracer",
    wheels_dir_name=("External", "vtracer_wheels"),
)
BUNDLED_VENDORS = (SLIMGUI_VENDOR, FRAGFX_VENDOR, PYPINYIN_VENDOR, VTRACER_VENDOR)

# wheel 文件名规范: {distribution}-{version}(-{build_tag})?-{python_tag}-{abi_tag}-{platform_tag}.whl
# https://peps.python.org/pep-0427/#file-name-convention
_WHEEL_RE = re.compile(
    r"^(?P<name>[^-]+)-(?P<ver>[^-]+?)"
    r"(?:-(?P<build>\d[^-]*))?"
    r"-(?P<py>[^-]+)-(?P<abi>[^-]+)-(?P<plat>[^-]+)\.whl$"
)

_CP_MINOR_RE = re.compile(r"^cp3(\d{1,2})$")


def _normalize_distribution_name(name: str) -> str:
    """wheel 文件名里的 distribution 会把 `-_.` 归一化；这里按 PEP 503 规则比较。"""
    return re.sub(r"[-_.]+", "-", name).lower()


def _parse_cp_minor(py_tag: str) -> int | None:
    """从 wheel 的 python tag (如 `cp311`, `cp312`) 解析 minor 版本号."""
    m = _CP_MINOR_RE.match(py_tag)
    if not m:
        return None
    return int(m.group(1))


def _python_tag_compatible_with_runtime(py_tag: str) -> bool:
    if py_tag == "py3":
        return True
    if py_tag.startswith("py3") and py_tag[3:].isdigit():
        return int(py_tag[3:]) <= sys.version_info.minor
    return False


def _single_wheel_abi_compatible_with_runtime(py_tag: str, abi_tag: str) -> bool:
    """当前解释器是否能加载该 wheel tag 对应的代码.

    - ``cp{N}-cp{N}``: 仅匹配同一 minor (私有 ABI).
    - ``cp{N}-abi3``: Limited API / stable ABI wheel; 文件名里的 ``cp{N}`` 表示**最低** CPython minor,
      运行时在 ``minor >= N`` 上均应接受 (例如 ``*-cp312-abi3-*`` 可用于 Blender Python 3.13).
    - ``py3-none``: 纯 Python wheel, Python 3 运行时均可接受。
    - ``abi3.xxx`` (如未来的 ``abi3.abi3t``): 仍按 ``base_abi == abi3`` 规则处理前半段.
    """
    if abi_tag == "none":
        return _python_tag_compatible_with_runtime(py_tag)

    minor_rt = sys.version_info.minor
    wheel_minor = _parse_cp_minor(py_tag)
    if wheel_minor is None:
        return False

    if abi_tag == py_tag:
        return wheel_minor == minor_rt

    base_abi = abi_tag.split(".")[0]
    if base_abi == "abi3":
        return minor_rt >= wheel_minor

    return False


def _wheel_abi_compatible_with_runtime(py_tag: str, abi_tag: str) -> bool:
    for py in py_tag.split("."):
        for abi in abi_tag.split("."):
            if _single_wheel_abi_compatible_with_runtime(py, abi):
                return True
    return False


def _platform_tag_candidates() -> list[str]:
    """返回当前解释器可接受的 wheel platform tag 候选(精确度从高到低)。"""
    sysname = sys.platform
    machine = platform.machine().lower()
    cands: list[str] = []
    if sysname == "win32":
        if machine in ("amd64", "x86_64"):
            cands.append("win_amd64")
    elif sysname == "darwin":
        # 仅支持 Apple Silicon (macOS 11+); Intel Mac 不在分发目标内。
        # 候选格式 `macosx_X_0_arm64`, X 从当前系统 major 往下穷举到 11
        # (PEP 425 规定 wheel tag 标记的是最低可运行版本)。
        if machine != "arm64":
            return cands
        try:
            cur_major = int(platform.mac_ver()[0].split(".")[0])
        except (ValueError, IndexError):
            cur_major = 11
        cur_major = max(cur_major, 11)
        for m in range(cur_major, 10, -1):
            cands.append(f"macosx_{m}_0_arm64")
    return cands


def _platform_rank(plat_tag: str, plat_rank: dict[str, int]) -> int | None:
    any_rank = len(plat_rank) + 100
    best: int | None = None
    for plat in plat_tag.split("."):
        if plat == "any":
            rank = any_rank
        else:
            rank = plat_rank.get(plat)
            if rank is None:
                continue
        if best is None or rank < best:
            best = rank
    return best


def _version_sort_key(ver: str) -> tuple[int, ...]:
    """越小越优先; 对 semver 数字段取负, 使较高版本胜出."""
    parts: list[int] = []
    for segment in ver.split("."):
        digits = ""
        for ch in segment:
            if ch.isdigit():
                digits += ch
            else:
                break
        parts.append(-int(digits) if digits else 0)
    return tuple(parts)


def _single_wheel_sort_key(plat_idx: int, py_tag: str, abi_tag: str) -> tuple[int, int, int]:
    """越小越优先。兼容列表见 `_wheel_abi_compatible_with_runtime`.

    优先级(同平台内): ``cp{N}-cp{N}`` (私有 ABI, 仅当前 minor) >
    ``cp{N}-abi3`` 且 ``N == runtime_minor`` > 更低 ``N`` 的 ``cp{N}-abi3``
    (仍满足 ``runtime_minor >= N``; 同档取 **更大的 N** 更接近运行时)。
    """
    minor_rt = sys.version_info.minor
    if abi_tag == "none" and _python_tag_compatible_with_runtime(py_tag):
        specificity = 0
        if py_tag.startswith("py3") and py_tag[3:].isdigit():
            specificity = int(py_tag[3:])
        return (plat_idx, 10, -specificity)

    wm = _parse_cp_minor(py_tag)
    if wm is None:
        return (plat_idx, 99, 0)

    if abi_tag == py_tag:
        # 仅在 ``wm == minor_rt`` 时能通过兼容检查。
        return (plat_idx, 0, -wm)

    base_abi = abi_tag.split(".")[0]
    if base_abi == "abi3":
        if wm == minor_rt:
            return (plat_idx, 1, -wm)
        # wm < minor_rt: 优先较新的 abi3 wheel (更接近当前解释器)。
        return (plat_idx, 2, -wm)

    return (plat_idx, 99, 0)


def _wheel_sort_key(plat_idx: int, py_tag: str, abi_tag: str) -> tuple[int, int, int]:
    best: tuple[int, int, int] | None = None
    for py in py_tag.split("."):
        for abi in abi_tag.split("."):
            if not _single_wheel_abi_compatible_with_runtime(py, abi):
                continue
            key = _single_wheel_sort_key(plat_idx, py, abi)
            if best is None or key < best:
                best = key
    return best if best is not None else (plat_idx, 99, 0)


def _pick_wheel(wheels_dir: Path, distribution: str) -> Path | None:
    if not wheels_dir.is_dir():
        return None
    plat_cands = _platform_tag_candidates()
    plat_rank = {p: i for i, p in enumerate(plat_cands)}
    best: tuple[tuple[int, ...], Path] | None = None
    normalized_distribution = _normalize_distribution_name(distribution)
    for whl in sorted(wheels_dir.glob("*.whl")):
        m = _WHEEL_RE.match(whl.name)
        if not m or _normalize_distribution_name(m["name"]) != normalized_distribution:
            continue
        plat_idx = _platform_rank(m["plat"], plat_rank)
        if plat_idx is None:
            continue
        py_tag, abi_tag = m["py"], m["abi"]
        if not _wheel_abi_compatible_with_runtime(py_tag, abi_tag):
            continue
        key = (*_wheel_sort_key(plat_idx, py_tag, abi_tag), *_version_sort_key(m["ver"]))
        if best is None or key < best[0]:
            best = (key, whl)
    return best[1] if best else None


def _wheel_id(whl_path: Path) -> str:
    """vendor 子目录名: `<ver>-<py>-<abi>-<plat>`。"""
    m = _WHEEL_RE.match(whl_path.name)
    if not m:
        raise ValueError(f"invalid wheel filename: {whl_path.name}")
    return f"{m['ver']}-{m['py']}-{m['abi']}-{m['plat']}"


def _validate_record(target: Path) -> tuple[bool, str]:
    records = list(target.glob("*.dist-info/RECORD"))
    if not records:
        return False, "missing *.dist-info/RECORD"

    record = records[0]
    try:
        with record.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
    except OSError as e:
        return False, f"cannot read RECORD: {e}"

    for row in rows:
        if not row:
            continue
        rel = row[0]
        if not rel or rel.startswith("/") or ".." in Path(rel).parts:
            return False, f"invalid RECORD path: {rel!r}"
        file_path = target / rel
        if not file_path.is_file():
            return False, f"missing RECORD file: {rel}"

        expected_hash = row[1] if len(row) > 1 else ""
        expected_size = row[2] if len(row) > 2 else ""
        if expected_size:
            try:
                if file_path.stat().st_size != int(expected_size):
                    return False, f"size mismatch: {rel}"
            except (OSError, ValueError) as e:
                return False, f"cannot validate size for {rel}: {e}"
        if expected_hash:
            algorithm, sep, encoded_digest = expected_hash.partition("=")
            if sep != "=" or algorithm != "sha256":
                return False, f"unsupported RECORD hash for {rel}: {expected_hash!r}"
            try:
                digest = hashlib.sha256(file_path.read_bytes()).digest()
                expected_digest = base64.urlsafe_b64decode(encoded_digest + "=" * (-len(encoded_digest) % 4))
            except (OSError, ValueError) as e:
                return False, f"cannot validate hash for {rel}: {e}"
            if digest != expected_digest:
                return False, f"hash mismatch: {rel}"

    return True, ""


def _validate_vendor(target: Path, spec: VendorSpec) -> tuple[bool, str]:
    if not target.is_dir():
        return False, "target is not a directory"
    if not (target / COMPLETE_SENTINEL).is_file():
        return False, f"missing {COMPLETE_SENTINEL}"
    return _validate_vendor_contents(target, spec)


def _installed_wheel_name(target: Path) -> str | None:
    sentinel = target / COMPLETE_SENTINEL
    if not sentinel.is_file():
        return None
    try:
        payload = json.loads(sentinel.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    wheel = payload.get("wheel")
    return wheel if isinstance(wheel, str) else None


def _write_complete_sentinel(target: Path, whl_path: Path, spec: VendorSpec) -> None:
    sentinel = target / COMPLETE_SENTINEL
    payload = {
        "package": spec.distribution,
        "wheel": whl_path.name,
        "installed_at": time.time(),
    }
    sentinel.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _extract_atomic(whl_path: Path, target: Path, spec: VendorSpec) -> None:
    """解压 wheel 到 target; 用 `.<pid>.tmp` 中转后 rename。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        shutil.rmtree(target, ignore_errors=True)
        with zipfile.ZipFile(whl_path) as z:
            z.extractall(tmp)
        ok, reason = _validate_vendor_without_sentinel(tmp, spec)
        if not ok:
            raise RuntimeError(f"extracted vendor validation failed: {reason}")
        _write_complete_sentinel(tmp, whl_path, spec)
        ok, reason = _validate_vendor(tmp, spec)
        if not ok:
            raise RuntimeError(f"completed vendor validation failed: {reason}")
        os.replace(tmp, target)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _validate_vendor_without_sentinel(target: Path, spec: VendorSpec) -> tuple[bool, str]:
    return _validate_vendor_contents(target, spec)


def _validate_vendor_contents(target: Path, spec: VendorSpec) -> tuple[bool, str]:
    if not target.is_dir():
        return False, "target is not a directory"
    import_root = spec.import_name.split(".", 1)[0]
    pkg_dir = target / import_root
    module_file = target / f"{import_root}.py"
    if not (pkg_dir / "__init__.py").is_file() and not module_file.is_file():
        return False, f"missing {import_root}/__init__.py or {import_root}.py"

    return _validate_record(target)


@contextmanager
def _install_lock(lock_dir: Path):
    deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
    while True:
        try:
            lock_dir.mkdir(parents=True)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for install lock: {lock_dir}")
            time.sleep(LOCK_POLL_SECONDS)
    try:
        yield
    finally:
        shutil.rmtree(lock_dir, ignore_errors=True)


def _cleanup_other_versions(parent: Path, keep: str) -> None:
    if not parent.is_dir():
        return
    for sub in parent.iterdir():
        if sub.name == keep or sub.name.startswith("."):
            continue
        try:
            shutil.rmtree(sub)
        except OSError:
            pass


def _vendor_root(spec: VendorSpec) -> Path:
    return Path(tempfile.gettempdir()) / VENDOR_NAMESPACE / spec.distribution


def _module_location(module: object) -> str:
    cur_path = getattr(module, "__path__", None)
    if cur_path:
        try:
            return str(cur_path[0])
        except (IndexError, TypeError):
            return ""
    return getattr(module, "__file__", "") or ""


def _clear_stale_modules(spec: VendorSpec, target_str: str) -> None:
    root_name = spec.import_name.split(".", 1)[0]
    cur = sys.modules.get(root_name)
    if cur is not None and _module_location(cur).startswith(target_str):
        return

    stale = [n for n in sys.modules if n == root_name or n.startswith(f"{root_name}.")]
    for name in stale:
        del sys.modules[name]
    if stale:
        print(
            f"[blender_ai_studio] cleared {len(stale)} stale {root_name} module(s) "
            f"from sys.modules"
        )


def ensure_vendor(plugin_root: Path, spec: VendorSpec) -> Path | None:
    """选 wheel → 校验/解压到 temp/<wheel_id> → 注入 sys.path → 返回该路径。

    Args:
        plugin_root: 插件根目录(顶层 `__init__.py` 所在目录)。
        spec: vendor wheel 配置。
    Returns:
        成功时返回 vendor 目录的 `Path`, 没有匹配 wheel 或解压失败时返回 `None`。
    """
    wheels_dir = plugin_root.joinpath(*spec.wheels_dir_name)
    whl = _pick_wheel(wheels_dir, spec.distribution)
    if whl is None:
        print(
            f"[blender_ai_studio] no {spec.distribution} wheel matches "
            f"sys.platform={sys.platform!r} machine={platform.machine()!r} "
            f"python=cp3{sys.version_info.minor} (looked in {wheels_dir})"
        )
        return None
    target = _vendor_root(spec) / _wheel_id(whl)
    ok, reason = _validate_vendor(target, spec)
    installed_wheel = _installed_wheel_name(target) if ok else None
    if ok and installed_wheel is not None and installed_wheel != whl.name:
        ok = False
        reason = f"installed wheel {installed_wheel!r} != selected {whl.name!r}"
    if not ok:
        lock_dir = target.parent / f".{target.name}.lock"
        try:
            with _install_lock(lock_dir):
                ok, reason = _validate_vendor(target, spec)
                if not ok:
                    legacy_ok, _ = _validate_vendor_without_sentinel(target, spec)
                    if legacy_ok:
                        _write_complete_sentinel(target, whl, spec)
                    else:
                        print(
                            f"[blender_ai_studio] {spec.distribution} vendor invalid, reinstalling: "
                            f"wheel={whl.name} target={target} reason={reason}"
                        )
                        _extract_atomic(whl, target, spec)
        except Exception as e:
            print(
                f"[blender_ai_studio] {spec.distribution} vendor install failed: "
                f"wheel={whl.name} target={target} error={e}"
            )
            return None

    ok, reason = _validate_vendor(target, spec)
    if not ok:
        print(
            f"[blender_ai_studio] {spec.distribution} vendor validation failed after install: "
            f"wheel={whl.name} target={target} reason={reason}"
        )
        return None

    _cleanup_other_versions(target.parent, target.name)
    target_str = str(target)
    if target_str not in sys.path:
        sys.path.insert(0, target_str)

    # add-on 二次加载（disable→enable / Reload Scripts）会再次跑到这里。slimgui 是 nanobind C 扩展，
    # 已从当前 target 加载时不能 del sys.modules，否则后续重新 PyInit 可能触发 native crash。
    _clear_stale_modules(spec, target_str)
    return target


def ensure_bundled_vendors(
    plugin_root: Path, *, required: bool = False
) -> dict[str, Path | None]:
    installed = {spec.distribution: ensure_vendor(plugin_root, spec) for spec in BUNDLED_VENDORS}
    missing = [name for name, path in installed.items() if path is None]
    if required and missing:
        raise RuntimeError(
            "InfHeartOS could not prepare bundled dependencies: " + ", ".join(missing) + ". "
            "Install the complete InfHeartOS release ZIP for your platform (not a source archive), "
            "check that the temporary directory is writable, then restart Blender. "
            "The system console contains the dependency installation details."
        )
    return installed
