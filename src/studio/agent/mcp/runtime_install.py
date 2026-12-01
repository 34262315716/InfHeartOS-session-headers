"""托管运行时下载: 在插件私有目录里放一份 uv / Node, 不碰系统 PATH。

为什么不引导用户自己装: 官方安装脚本在国内常被墙, 装完还要重启 Blender 才能
刷新 PATH(见 client._resolve_executable 里的补丁)。这里直接把官方发布的
二进制归档下载到 ``<agent data>/runtime/`` 下, 校验 sha256 后解包, 之后由
MCPRuntime 把该目录排在子进程 PATH 最前面即可生效, 无需管理员权限。

下载源按网络预设排序, 每个源都自带校验方式; 一个源失败就换下一个:
  uv   GitHub Releases(``uv-<target>.tar.gz|zip`` + ``.sha256``)
       PyPI simple index 上的 uv wheel(``#sha256=`` 片段, 国内镜像可用)
  node nodejs.org/dist 与 npmmirror 的 ``node-v<ver>-<plat>.tar.gz|zip``
       + 同目录 ``SHASUMS256.txt``
商业分发方可以把同名归档与校验文件放到自家 CDN, 通过 ``download_base_url``
指向它, 它会排在所有公共源之前。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import urljoin

try:
    from ....logger import logger
except (ImportError, ValueError):  # Allow isolated loading in tests/tools.
    logger = logging.getLogger(__name__)

from .errors import (
    RuntimeInstallCancelled,
    RuntimeInstallError,
    UIMessage,
    UIMessageLines,
    message_from_exception,
)
from .http_session import HttpSession, SessionFactory, failover_session_factory
from .runtime_env import MCPRuntime

UV_VERSION = "0.12.9"
NODE_VERSION = "24.20.0"
MANAGED_TOOLS = ("uv", "node")
RUNTIME_USER_AGENT = "BlenderAIStudio/MCPRuntimeInstaller"
# 下载源内部标签 -> 面向用户的名字(msgid, UI 侧翻译); 进度与错误里显示的是后者。
SOURCE_DISPLAY_NAMES: dict[str, str] = {
    "github": "GitHub Releases",
    "pypi": "PyPI",
    "pypi-mirror": "PyPI mirror",
    "pypi-tuna": "TUNA PyPI mirror",
    "pypi-aliyun": "Aliyun PyPI mirror",
    "pypi-ustc": "USTC PyPI mirror",
    "pypi-tencent": "Tencent Cloud PyPI mirror",
    "custom": "custom download server",
    "nodejs.org": "nodejs.org",
    "npmmirror": "npmmirror",
}

_PYPI_OFFICIAL_INDEX = "https://pypi.org/simple"
_CHINA_PYPI_MIRRORS: tuple[tuple[str, str], ...] = (
    ("pypi-tuna", "https://pypi.tuna.tsinghua.edu.cn/simple"),
    ("pypi-aliyun", "https://mirrors.aliyun.com/pypi/simple"),
    ("pypi-ustc", "https://mirrors.ustc.edu.cn/pypi/simple"),
    ("pypi-tencent", "https://mirrors.cloud.tencent.com/pypi/simple"),
)
_REQUEST_HEADERS = {"User-Agent": RUNTIME_USER_AGENT}
_METADATA_TIMEOUT = (8, 20)
_DOWNLOAD_TIMEOUT = (10, 60)
_DOWNLOAD_CHUNK = 256 * 1024
_VERSION_PROBE_TIMEOUT = 20.0
_MAX_ARCHIVE_MEMBERS = 20000
_WHEEL_HREF = re.compile(r'href="([^"]+)"')


# ---------------------------------------------------------------------------
# 平台识别
def _machine() -> str:
    machine = platform.machine().lower()
    if machine in ("amd64", "x86_64", "x64"):
        return "x86_64"
    if machine in ("arm64", "aarch64"):
        return "aarch64"
    return machine


def uv_target_triple(system: str = sys.platform, machine: str | None = None) -> str:
    arch = machine or _machine()
    if system == "darwin":
        return f"{arch}-apple-darwin"
    if system == "win32":
        return f"{arch}-pc-windows-msvc"
    libc = "musl" if platform.libc_ver()[0] not in ("glibc", "") else "gnu"
    return f"{arch}-unknown-linux-{libc}"


def uv_wheel_tag_pattern(system: str = sys.platform, machine: str | None = None) -> re.Pattern[str]:
    """匹配当前平台 uv wheel 文件名的平台标签(PyPI 上 manylinux 标签会变动)。"""
    arch = machine or _machine()
    if system == "darwin":
        mac_arch = "arm64" if arch == "aarch64" else "x86_64"
        return re.compile(rf"macosx_[0-9_]+_{mac_arch}\.whl$")
    if system == "win32":
        win_arch = "win_arm64" if arch == "aarch64" else "win_amd64"
        return re.compile(rf"{win_arch}\.whl$")
    return re.compile(rf"manylinux[_0-9]+_{arch}[^/]*\.whl$")


def node_platform(system: str = sys.platform, machine: str | None = None) -> tuple[str, str]:
    """返回 (nodejs.org 平台后缀, 归档扩展名)。"""
    arch = machine or _machine()
    node_arch = "arm64" if arch == "aarch64" else "x64"
    if system == "darwin":
        return f"darwin-{node_arch}", "tar.gz"
    if system == "win32":
        return f"win-{node_arch}", "zip"
    return f"linux-{node_arch}", "tar.gz"


# ---------------------------------------------------------------------------
# 下载候选
@dataclass(frozen=True)
class DownloadCandidate:
    label: str
    url: str
    # 三种校验来源之一: 直接给出 sha256 / 单文件 .sha256 URL / SHASUMS256.txt URL
    sha256: str = ""
    sha256_url: str = ""
    shasums_url: str = ""
    # PyPI simple index 需要先解析索引页再得到真正的 URL + sha256。
    simple_index_url: str = ""

    def needs_index_resolution(self) -> bool:
        return bool(self.simple_index_url)


def _pypi_source_label(index_url: str) -> str:
    normalized = index_url.rstrip("/").lower()
    if normalized == _PYPI_OFFICIAL_INDEX:
        return "pypi"
    for label, mirror_url in _CHINA_PYPI_MIRRORS:
        if normalized == mirror_url.lower():
            return label
    return "pypi-mirror"


def _pypi_candidate(index_url: str) -> DownloadCandidate:
    index = index_url.rstrip("/")
    return DownloadCandidate(
        _pypi_source_label(index),
        "",
        simple_index_url=f"{index}/uv/",
    )


def _asset_name(tool: str, version: str) -> str:
    if tool == "uv":
        target = uv_target_triple()
        return f"uv-{target}.{'zip' if sys.platform == 'win32' else 'tar.gz'}"
    plat, ext = node_platform()
    return f"node-v{version}-{plat}.{ext}"


def download_candidates(
    tool: str,
    version: str,
    *,
    resolved_preset: str,
    pypi_index_url: str,
    npm_registry: str,
    download_base_url: str,
) -> list[DownloadCandidate]:
    """按预设排序的下载源。自定义 CDN 永远最先, 国内预设把镜像排到官方源前。"""
    asset = _asset_name(tool, version)
    candidates: list[DownloadCandidate] = []
    base = download_base_url.rstrip("/")
    if tool == "uv":
        if base:
            url = f"{base}/uv/{version}/{asset}"
            candidates.append(DownloadCandidate("custom", url, sha256_url=url + ".sha256"))
        github = f"https://github.com/astral-sh/uv/releases/download/{version}/{asset}"
        github_candidate = DownloadCandidate("github", github, sha256_url=github + ".sha256")
        index = (pypi_index_url or _PYPI_OFFICIAL_INDEX).rstrip("/")
        indexes: list[str] = []

        def append_index(index_url: str) -> None:
            normalized = index_url.rstrip("/")
            if normalized.lower() in {item.lower() for item in indexes}:
                return
            indexes.append(normalized)
            candidates.append(_pypi_candidate(normalized))

        if resolved_preset == "china":
            append_index(index)
            for _label, mirror_url in _CHINA_PYPI_MIRRORS:
                append_index(mirror_url)
            candidates.append(github_candidate)
        else:
            candidates.append(github_candidate)
            append_index(index)
        append_index(_PYPI_OFFICIAL_INDEX)
        return candidates

    if base:
        url = f"{base}/node/v{version}/{asset}"
        candidates.append(
            DownloadCandidate("custom", url, shasums_url=f"{base}/node/v{version}/SHASUMS256.txt")
        )
    official_dir = f"https://nodejs.org/dist/v{version}/"
    official = DownloadCandidate(
        "nodejs.org", official_dir + asset, shasums_url=official_dir + "SHASUMS256.txt"
    )
    mirror_dir = f"https://registry.npmmirror.com/-/binary/node/v{version}/"
    mirror = DownloadCandidate(
        "npmmirror", mirror_dir + asset, shasums_url=mirror_dir + "SHASUMS256.txt"
    )
    if resolved_preset == "china" or "npmmirror" in npm_registry:
        candidates.extend([mirror, official])
    else:
        candidates.extend([official, mirror])
    return candidates


def parse_simple_index(html: str, index_url: str, version: str, tag_pattern: re.Pattern[str]) -> tuple[str, str]:
    """从 PEP 503 索引页挑出当前平台指定版本的 wheel, 返回 (url, sha256)。"""
    prefix = f"uv-{version}-"
    for href in _WHEEL_HREF.findall(html):
        url, _, fragment = href.partition("#")
        filename = url.rsplit("/", 1)[-1]
        if not filename.startswith(prefix) or not tag_pattern.search(filename):
            continue
        sha256 = ""
        if fragment.startswith("sha256="):
            sha256 = fragment[len("sha256="):].strip().lower()
        return urljoin(index_url, url), sha256
    raise RuntimeInstallError(
        "No uv {version} wheel for this platform in {index_url}",
        version=version,
        index_url=index_url,
    )


def parse_sha256_sidecar(text: str) -> str:
    token = text.strip().split()[0] if text.strip() else ""
    if not re.fullmatch(r"[0-9a-fA-F]{64}", token):
        raise RuntimeInstallError("Checksum file is malformed")
    return token.lower()


def parse_shasums(text: str, filename: str) -> str:
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].lstrip("*") == filename:
            return parts[0].lower()
    raise RuntimeInstallError(
        "{filename} is not listed in SHASUMS256.txt", filename=filename
    )


# ---------------------------------------------------------------------------
# 归档解包
def _safe_extract_tar(archive: Path, destination: Path) -> None:
    with tarfile.open(archive, "r:*") as tar:
        members = tar.getmembers()
        if len(members) > _MAX_ARCHIVE_MEMBERS:
            raise RuntimeInstallError("Archive has too many entries")
        try:
            tar.extractall(destination, filter="data")
        except TypeError:  # Python < 3.11.4 without extraction filters.
            root = destination.resolve()
            for member in members:
                target = (destination / member.name).resolve()
                if root != target and root not in target.parents:
                    raise RuntimeInstallError(
                        "Archive entry escapes destination: {entry}", entry=member.name
                    )
            tar.extractall(destination)


def _safe_extract_zip(archive: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive) as bundle:
        infos = bundle.infolist()
        if len(infos) > _MAX_ARCHIVE_MEMBERS:
            raise RuntimeInstallError("Archive has too many entries")
        root = destination.resolve()
        for info in infos:
            target = (destination / info.filename).resolve()
            if root != target and root not in target.parents:
                raise RuntimeInstallError(
                    "Archive entry escapes destination: {entry}", entry=info.filename
                )
        bundle.extractall(destination)


def extract_archive(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    if name.endswith((".zip", ".whl")):
        _safe_extract_zip(archive, destination)
    elif name.endswith((".tar.gz", ".tgz", ".tar.xz", ".tar")):
        _safe_extract_tar(archive, destination)
    else:
        raise RuntimeInstallError("Unsupported archive type: {filename}", filename=archive.name)


def _find_file(root: Path, names: Iterable[str]) -> Path | None:
    wanted = set(names)
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name in wanted:
            return path
    return None


def _make_executable(path: Path) -> None:
    if sys.platform == "win32":
        return
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _replace_tree(source: Path, destination: Path) -> None:
    if destination.exists():
        shutil.rmtree(destination, ignore_errors=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(source, destination)


def install_uv_from_archive(archive: Path, bin_dir: Path) -> dict[str, str]:
    """把归档里的 uv / uvx 放进 bin_dir, 返回 {name: path}。归档可为 zip/tar/wheel。"""
    exe = ".exe" if sys.platform == "win32" else ""
    with tempfile.TemporaryDirectory(prefix="bas-uv-") as tmp:
        staging = Path(tmp)
        extract_archive(archive, staging)
        installed: dict[str, str] = {}
        bin_dir.mkdir(parents=True, exist_ok=True)
        for name in ("uv", "uvx"):
            source = _find_file(staging, (f"{name}{exe}",))
            if source is None:
                raise RuntimeInstallError(
                    "{filename} is missing from the downloaded archive", filename=f"{name}{exe}"
                )
            target = bin_dir / f"{name}{exe}"
            temporary = bin_dir / f".{name}{exe}.tmp"
            shutil.copy2(source, temporary)
            _make_executable(temporary)
            os.replace(temporary, target)
            installed[name] = str(target)
    return installed


def install_node_from_archive(archive: Path, node_root: Path) -> dict[str, str]:
    """解包 Node 归档到 node_root/current, 返回可执行文件路径。"""
    node_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bas-node-", dir=node_root) as tmp:
        staging = Path(tmp)
        extract_archive(archive, staging)
        top_levels = [p for p in staging.iterdir() if p.is_dir()]
        if len(top_levels) != 1:
            raise RuntimeInstallError("Unexpected Node archive layout")
        _replace_tree(top_levels[0], node_root / "current")
    bin_dir = node_bin_dir(node_root / "current")
    exe = ".exe" if sys.platform == "win32" else ""
    node = bin_dir / f"node{exe}"
    npx = bin_dir / ("npx.cmd" if sys.platform == "win32" else "npx")
    if not node.is_file() or not npx.exists():
        raise RuntimeInstallError("node/npx are missing from the downloaded archive")
    return {"node": str(node), "npx": str(npx)}


def node_bin_dir(current: Path) -> Path:
    return current if sys.platform == "win32" else current / "bin"


# ---------------------------------------------------------------------------
# 版本探测
def probe_version(executable: Path, env: dict[str, str] | None = None) -> str:
    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        completed = subprocess.run(
            [str(executable), "--version"],
            capture_output=True,
            text=True,
            timeout=_VERSION_PROBE_TIMEOUT,
            env=env,
            **kwargs,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeInstallError(
            "{name} did not run: {error}", name=executable.name, error=str(exc)
        ) from exc
    output = (completed.stdout or completed.stderr or "").strip().splitlines()
    text = output[0] if output else ""
    match = re.search(r"\d+\.\d+\.\d+", text)
    if completed.returncode != 0 or not match:
        raise RuntimeInstallError(
            "{name} --version failed (code {code}): {output}",
            name=executable.name,
            code=completed.returncode,
            output=text[:200],
        )
    return match.group(0)


# ---------------------------------------------------------------------------
# 安装器
@dataclass
class ToolState:
    """一个托管工具的状态快照。

    ``progress`` / ``error`` 是 ``UIMessage``(msgid + 参数), 面板在主线程用 ``_T``
    格式化; 这里绝不生成已翻译的字符串——工作线程上翻译不生效。
    """

    tool: str
    state: str = "idle"  # idle | installing | installed | error
    version: str = ""
    path: str = ""
    source: str = ""
    progress: UIMessage | None = None
    fraction: float = 0.0
    error: UIMessage | None = None
    updated_at: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        return {
            "tool": self.tool,
            "state": self.state,
            "version": self.version,
            "path": self.path,
            "source": self.source,
            "progress": self.progress,
            "fraction": self.fraction,
            "error": self.error,
        }


def source_display_name(label: str) -> UIMessage:
    return UIMessage(SOURCE_DISPLAY_NAMES.get(label, label))


class RuntimeInstaller:
    """按需下载 uv / Node 私有副本; 每个工具同一时间只允许一次安装。"""

    def __init__(
        self,
        runtime: MCPRuntime,
        *,
        session_factory: SessionFactory | None = None,
        uv_version: str = "",
        node_version: str = "",
        download_base_url: str = "",
    ) -> None:
        self.runtime = runtime
        self._session_factory: SessionFactory = session_factory or failover_session_factory
        self.uv_version = UV_VERSION
        self.node_version = NODE_VERSION
        self.download_base_url = ""
        self._lock = threading.Lock()
        self._states: dict[str, ToolState] = {tool: ToolState(tool) for tool in MANAGED_TOOLS}
        self._cancels: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self.configure(
            runtime,
            uv_version=uv_version,
            node_version=node_version,
            download_base_url=download_base_url,
        )
        self._load_manifest()

    def configure(
        self,
        runtime: MCPRuntime,
        *,
        uv_version: str = "",
        node_version: str = "",
        download_base_url: str = "",
    ) -> None:
        """重载配置后刷新目录 / 版本 / 自建源; 进行中的安装状态保留。"""
        self.runtime = runtime
        self.uv_version = uv_version.strip() or UV_VERSION
        self.node_version = node_version.strip() or NODE_VERSION
        self.download_base_url = download_base_url.strip()

    # 清单 ---------------------------------------------------------------
    @property
    def manifest_path(self) -> Path:
        return self.runtime.root / "managed.json"

    def _load_manifest(self) -> None:
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict):
            return
        for tool in MANAGED_TOOLS:
            entry = data.get(tool)
            if not isinstance(entry, dict):
                continue
            path = Path(str(entry.get("path", "")))
            state = self._states[tool]
            if path.is_file():
                state.state = "installed"
                state.version = str(entry.get("version", ""))
                state.path = str(path)
                state.source = str(entry.get("source", ""))

    def _save_manifest(self) -> None:
        payload = {
            tool: {
                "version": state.version,
                "path": state.path,
                "source": state.source,
                "installed_at": state.updated_at,
            }
            for tool, state in self._states.items()
            if state.state == "installed"
        }
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(temporary, self.manifest_path)

    # 查询 ---------------------------------------------------------------
    def snapshot(self) -> dict[str, dict]:
        with self._lock:
            return {tool: state.as_dict() for tool, state in self._states.items()}

    def managed_executable(self, name: str) -> Path | None:
        """``uv`` / ``uvx`` / ``node`` / ``npx`` 的私有副本路径(存在时)。"""
        exe = ".exe" if sys.platform == "win32" else ""
        if name in ("uv", "uvx"):
            path = self.runtime.bin_dir / f"{name}{exe}"
            return path if path.is_file() else None
        if name in ("node", "npx"):
            bin_dir = node_bin_dir(self.runtime.node_dir)
            if name == "npx" and sys.platform == "win32":
                path = bin_dir / "npx.cmd"
            else:
                path = bin_dir / f"{name}{exe}"
            return path if path.exists() else None
        return None

    def is_installing(self, tool: str) -> bool:
        thread = self._threads.get(tool)
        return thread is not None and thread.is_alive()

    # 安装 ---------------------------------------------------------------
    def install_async(self, tool: str, on_done: Callable[[ToolState], None] | None = None) -> bool:
        if tool not in MANAGED_TOOLS:
            raise ValueError(f"Unknown managed tool: {tool}")
        with self._lock:
            if self.is_installing(tool):
                return False
            cancel = threading.Event()
            self._cancels[tool] = cancel
            thread = threading.Thread(
                target=self._install_worker,
                args=(tool, cancel, on_done),
                name=f"mcp-runtime-install-{tool}",
                daemon=True,
            )
            self._threads[tool] = thread
        thread.start()
        return True

    def cancel(self, tool: str) -> None:
        cancel = self._cancels.get(tool)
        if cancel is not None:
            cancel.set()

    def _install_worker(
        self,
        tool: str,
        cancel: threading.Event,
        on_done: Callable[[ToolState], None] | None,
    ) -> None:
        state = self._states[tool]
        try:
            self.install(tool, cancel=cancel)
        except RuntimeInstallCancelled:
            with self._lock:
                state.state = "installed" if state.path and Path(state.path).is_file() else "idle"
                state.progress = None
                state.error = None
        except Exception as exc:  # 任何失败都要落到 UI, 不能只留在日志里。
            logger.error("[MCP runtime] %s install failed: %s", tool, exc)
            with self._lock:
                state.state = "error"
                state.error = message_from_exception(exc)
                state.progress = None
        if on_done is not None:
            try:
                on_done(state)
            except Exception:
                logger.exception("[MCP runtime] install callback failed")

    @staticmethod
    def _format_size(size: int) -> str:
        if size >= 1_000_000:
            return f"{size / 1e6:.1f} MB"
        return f"{size / 1e3:.0f} KB"

    def _set_progress(self, tool: str, msgid: str, fraction: float, **kwargs: object) -> None:
        with self._lock:
            state = self._states[tool]
            state.progress = UIMessage(msgid, kwargs)
            state.fraction = max(0.0, min(1.0, fraction))
            state.updated_at = time.time()

    def install(self, tool: str, cancel: threading.Event | None = None) -> ToolState:
        """阻塞安装(工作线程调用)。逐个尝试下载源, 全部失败才报错。"""
        if tool not in MANAGED_TOOLS:
            raise ValueError(f"Unknown managed tool: {tool}")
        cancel = cancel or threading.Event()
        state = self._states[tool]
        with self._lock:
            state.state = "installing"
            state.error = None
            state.fraction = 0.0
        self._set_progress(tool, "Preparing download…", 0.0)
        self.runtime.ensure_dirs()
        self._sweep_downloads()
        version = self.uv_version if tool == "uv" else self.node_version
        mirrors = self.runtime.mirrors()
        candidates = download_candidates(
            tool,
            version,
            resolved_preset=mirrors["resolved_preset"],
            pypi_index_url=mirrors["pypi_index_url"],
            npm_registry=mirrors["npm_registry"],
            download_base_url=self.download_base_url,
        )
        failures: list[tuple[str, RuntimeInstallError]] = []
        logger.info(
            "[MCP runtime] installing %s %s; sources=%s",
            tool,
            version,
            ",".join(candidate.label for candidate in candidates),
        )
        for position, candidate in enumerate(candidates, start=1):
            if cancel.is_set():
                raise RuntimeInstallCancelled("Canceled")
            source = source_display_name(candidate.label)
            self._set_progress(tool, "Connecting to {source}…", 0.01, source=source)
            logger.info(
                "[MCP runtime] %s trying source %s (%d/%d)",
                tool,
                candidate.label,
                position,
                len(candidates),
            )
            try:
                archive = self._download_candidate(tool, candidate, version, cancel)
            except RuntimeInstallCancelled:
                raise
            except RuntimeInstallError as exc:
                failures.append((candidate.label, exc))
                logger.warning("[MCP runtime] %s source %s failed: %s", tool, candidate.label, exc)
                continue
            try:
                installed = self._install_archive(tool, archive)
            finally:
                try:
                    archive.unlink()
                except OSError:
                    pass
            executable = Path(installed["uv" if tool == "uv" else "node"])
            self._set_progress(tool, "Verifying…", 0.98)
            actual = probe_version(executable, env=self.runtime.build_env())
            with self._lock:
                state.state = "installed"
                state.version = actual
                state.path = str(executable)
                state.source = candidate.label
                state.progress = None
                state.fraction = 1.0
                state.error = None
                state.updated_at = time.time()
                self._save_manifest()
            logger.info(
                "[MCP runtime] installed %s %s from %s at %s",
                tool,
                actual,
                candidate.label,
                executable,
            )
            return state
        # 聚合错误保持结构化: 每行 "源名: 原因" 各自带 msgid, UI 逐层翻译后拼接。
        details = UIMessageLines(
            tuple(
                UIMessage(
                    "{source}: {reason}",
                    {"source": source_display_name(label), "reason": message_from_exception(failure)},
                )
                for label, failure in failures
            )
        )
        error = RuntimeInstallError("All download sources failed:\n{details}", details=details)
        with self._lock:
            state.state = "error"
            state.error = message_from_exception(error)
            state.progress = None
        raise error

    def _install_archive(self, tool: str, archive: Path) -> dict[str, str]:
        self._set_progress(tool, "Extracting…", 0.9)
        if tool == "uv":
            return install_uv_from_archive(archive, self.runtime.bin_dir)
        return install_node_from_archive(archive, self.runtime.node_root)

    # 下载 ---------------------------------------------------------------
    def _download_candidate(
        self,
        tool: str,
        candidate: DownloadCandidate,
        version: str,
        cancel: threading.Event,
    ) -> Path:
        session = self._session_factory()
        url, expected = candidate.url, candidate.sha256
        source = source_display_name(candidate.label)
        if candidate.needs_index_resolution():
            self._set_progress(tool, "Resolving {source} index…", 0.02, source=source)
            logger.info(
                "[MCP runtime] %s resolving source %s index",
                tool,
                candidate.label,
            )
            html = self._fetch_text(session, candidate.simple_index_url)
            url, expected = parse_simple_index(
                html, candidate.simple_index_url, version, uv_wheel_tag_pattern()
            )
        elif candidate.sha256_url:
            expected = parse_sha256_sidecar(self._fetch_text(session, candidate.sha256_url))
        elif candidate.shasums_url:
            expected = parse_shasums(
                self._fetch_text(session, candidate.shasums_url), url.rsplit("/", 1)[-1]
            )
        if not expected:
            raise RuntimeInstallError("No checksum available for this source")

        filename = url.rsplit("/", 1)[-1] or f"{tool}-download"
        downloads = self.runtime.root / "downloads"
        downloads.mkdir(parents=True, exist_ok=True)
        target = downloads / filename
        self._set_progress(tool, "Downloading from {source}…", 0.05, source=source)
        started_at = time.monotonic()
        logger.info(
            "[MCP runtime] %s download started source=%s file=%s",
            tool,
            candidate.label,
            filename,
        )
        digest = hashlib.sha256()
        try:
            response = session.get(
                url,
                headers=_REQUEST_HEADERS,
                stream=True,
                timeout=_DOWNLOAD_TIMEOUT,
            )
        except Exception as exc:  # requests.RequestException and friends
            raise RuntimeInstallError("{url} unreachable: {error}", url=url, error=str(exc)) from exc
        try:
            if response.status_code != 200:
                raise RuntimeInstallError(
                    "{url} returned HTTP {status}", url=url, status=response.status_code
                )
            total = int(response.headers.get("Content-Length") or 0)
            received = 0
            with open(target, "wb") as handle:
                for chunk in response.iter_content(chunk_size=_DOWNLOAD_CHUNK):
                    if cancel.is_set():
                        raise RuntimeInstallCancelled("Canceled")
                    if not chunk:
                        continue
                    handle.write(chunk)
                    digest.update(chunk)
                    received += len(chunk)
                    if total:
                        fraction = 0.05 + 0.8 * (received / total)
                        self._set_progress(
                            tool,
                            "Downloading from {source}… {received} / {total}",
                            fraction,
                            source=source,
                            received=self._format_size(received),
                            total=self._format_size(total),
                        )
        except (OSError, RuntimeInstallError):
            try:
                target.unlink()
            except OSError:
                pass
            raise
        except Exception as exc:
            try:
                target.unlink()
            except OSError:
                pass
            raise RuntimeInstallError(
                "Download from {source} failed: {error}", source=source, error=str(exc)
            ) from exc
        finally:
            response.close()
        logger.info(
            "[MCP runtime] %s download completed source=%s file=%s bytes=%d elapsed=%.2fs",
            tool,
            candidate.label,
            filename,
            received,
            time.monotonic() - started_at,
        )
        actual = digest.hexdigest()
        if actual != expected.lower():
            try:
                target.unlink()
            except OSError:
                pass
            raise RuntimeInstallError(
                "Checksum mismatch for {filename} (expected {expected}…, got {actual}…)",
                filename=filename,
                expected=expected[:12],
                actual=actual[:12],
            )
        return target

    @staticmethod
    def _fetch_text(session: HttpSession, url: str) -> str:
        try:
            response = session.get(
                url,
                headers=_REQUEST_HEADERS,
                timeout=_METADATA_TIMEOUT,
            )
        except Exception as exc:
            raise RuntimeInstallError("{url} unreachable: {error}", url=url, error=str(exc)) from exc
        try:
            if response.status_code != 200:
                raise RuntimeInstallError(
                    "{url} returned HTTP {status}", url=url, status=response.status_code
                )
            return response.text
        finally:
            response.close()

    # 清理 ---------------------------------------------------------------
    def _sweep_downloads(self) -> None:
        """上次被中断(进程被杀)留下的半截归档只会占空间, 每次安装前清掉。"""
        downloads = self.runtime.root / "downloads"
        if not downloads.is_dir():
            return
        for path in downloads.iterdir():
            try:
                if path.is_file():
                    path.unlink()
            except OSError:
                pass

    def uninstall(self, tool: str) -> None:
        """删除私有副本(二进制 / 解包目录)并更新清单; 缓存另由 clear_caches 处理。"""
        if tool not in MANAGED_TOOLS:
            raise ValueError(f"Unknown managed tool: {tool}")
        if self.is_installing(tool):
            raise RuntimeInstallError("Installation still in progress")
        exe = ".exe" if sys.platform == "win32" else ""
        if tool == "uv":
            for name in ("uv", "uvx"):
                try:
                    (self.runtime.bin_dir / f"{name}{exe}").unlink()
                except FileNotFoundError:
                    pass
        else:
            shutil.rmtree(self.runtime.node_root)
        with self._lock:
            self._states[tool] = ToolState(tool)
            self._save_manifest()

    def clear_caches(self) -> int:
        """清空 uv / npm 缓存、托管 Python 与下载残留, 返回释放的字节数。

        uvx 的临时环境就住在 uv 缓存里, 调用方必须先确认没有 stdio server
        正在运行。目录清空后重建, 保持 ensure_dirs 的布局不变。
        """
        if any(self.is_installing(tool) for tool in MANAGED_TOOLS):
            raise RuntimeInstallError("Installation still in progress")
        freed = 0
        for directory in self.runtime.cache_dirs:
            if not directory.is_dir():
                continue
            for root, _dirs, files in os.walk(directory):
                for name in files:
                    try:
                        freed += os.lstat(os.path.join(root, name)).st_size
                    except OSError:
                        continue
            shutil.rmtree(directory)
        self.runtime.ensure_dirs()
        return freed


__all__ = [
    "DownloadCandidate",
    "MANAGED_TOOLS",
    "NODE_VERSION",
    "SOURCE_DISPLAY_NAMES",
    "RuntimeInstallCancelled",
    "RuntimeInstallError",
    "RuntimeInstaller",
    "ToolState",
    "UV_VERSION",
    "download_candidates",
    "extract_archive",
    "install_node_from_archive",
    "install_uv_from_archive",
    "node_bin_dir",
    "node_platform",
    "parse_sha256_sidecar",
    "parse_shasums",
    "parse_simple_index",
    "probe_version",
    "source_display_name",
    "uv_target_triple",
    "uv_wheel_tag_pattern",
]
