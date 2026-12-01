"""MCP 环境诊断: 从配置推导每个 server 需要的运行时, 探测是否可用, 顺带测网络。

给"链式安装指引"提供数据: UI 只渲染 ``DoctorReport``, 不自己猜。
  - 需求推导只看 command/args(``uvx``->uv, ``npx``->Node, ``git+``->git...),
    不需要真的启动 server;
  - 可执行探测复用 client._resolve_executable + MCPRuntime.build_env(), 与真正
    spawn 时看到的 PATH 完全一致(包含私有 bin 目录);
  - 网络探测同时打官方源与国内镜像, 只读响应头, 用首字节延迟给出预设建议。
所有探测都是阻塞 IO, 由 ``Doctor.run_async`` 放到工作线程; UI 轮询 snapshot。
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Mapping

try:
    from ....logger import logger
except (ImportError, ValueError):  # Allow isolated loading in tests/tools.
    logger = logging.getLogger(__name__)

from .client import _resolve_executable, _windows_executable_dirs
from .errors import UIMessage
from .http_session import SessionFactory, default_session_factory
from .runtime_env import (
    NETWORK_PRESETS,
    RUNTIME_FAMILIES,
    MCPRuntime,
    command_basename,
    executable_variants,
    package_runner_family,
)

_VERSION_RE = re.compile(r"\d+\.\d+(?:\.\d+)?")
_PROBE_TIMEOUT = 10.0
_NETWORK_TIMEOUT = (5.0, 8.0)
# 多副本扫描最多探测这么多份 --version, 防止 PATH 里塞满同名文件时诊断变慢。
_MAX_CANDIDATES = 8


# ---------------------------------------------------------------------------
# 需求推导
@dataclass(frozen=True)
class Requirement:
    key: str                     # uv | node | git | docker | python | <command>
    label: UIMessage             # 面向用户的名字(UI 侧翻译)
    executables: tuple[str, ...]  # 任一存在即满足
    reason: UIMessage            # 为什么需要(来自配置的哪一项)
    managed: bool = False        # 能否用 RuntimeInstaller 一键安装

    def as_dict(self) -> dict:
        return {
            "key": self.key,
            "label": self.label,
            "executables": list(self.executables),
            "reason": self.reason,
            "managed": self.managed,
        }


REQUIREMENT_TEMPLATES: dict[str, dict] = {
    "uv": {"label": "uv (uvx)", "executables": ("uvx", "uv"), "managed": True},
    "node": {"label": "Node.js (npx)", "executables": ("npx", "node"), "managed": True},
    "git": {"label": "Git", "executables": ("git",), "managed": False},
    "docker": {"label": "Docker", "executables": ("docker",), "managed": False},
    "python": {"label": "Python", "executables": ("python3", "python"), "managed": False},
}


_EMPTY_REASON = UIMessage.literal("")


def _requirement(key: str, reason: UIMessage = _EMPTY_REASON) -> Requirement:
    template = REQUIREMENT_TEMPLATES[key]
    return Requirement(
        key=key,
        label=UIMessage(template["label"]),
        executables=tuple(template["executables"]),
        reason=reason,
        managed=bool(template["managed"]),
    )


def infer_requirements(entry: Mapping[str, object]) -> list[Requirement]:
    """根据 server 配置推导需求集; HTTP 传输无本地依赖。

    ``label`` / ``reason`` 是 ``UIMessage``, 由面板在主线程翻译; ``key`` 保持稳定。
    """
    if str(entry.get("url", "") or "").strip():
        return []
    command = str(entry.get("command", "") or "").strip()
    args = [str(a) for a in (entry.get("args") or ())]
    if not command:
        return []
    requirements: list[Requirement] = []
    seen: set[str] = set()
    command_reason = UIMessage("command '{command}'", {"command": command})

    def add(key: str, reason: UIMessage) -> None:
        if key not in seen:
            seen.add(key)
            requirements.append(_requirement(key, reason))

    base = command_basename(command)
    family = package_runner_family(command)
    if "/" in command or "\\" in command:
        # Explicit paths are never rewritten by MCPRuntime. Probe that exact
        # executable instead of accidentally accepting another uv/node on PATH.
        requirements.append(
            Requirement(
                key=f"command:{command}",
                label=UIMessage.literal(command),
                executables=(command,),
                reason=command_reason,
            )
        )
    elif family == "uv":
        requirements.append(replace(_requirement("uv", command_reason), executables=(command,)))
    elif family == "node":
        requirements.append(replace(_requirement("node", command_reason), executables=(command,)))
    elif base == "docker":
        add("docker", command_reason)
    elif base in ("python", "python3") or base.startswith("python3."):
        add("python", command_reason)
    elif base == "git":
        add("git", command_reason)
    else:
        # 任意其它可执行文件: 用命令名本身当需求, 至少能告诉用户"找不到 X"。
        requirements.append(
            Requirement(
                key=f"command:{base}",
                label=UIMessage.literal(command),
                executables=(command,),
                reason=command_reason,
            )
        )
    if any(a.startswith("git+") or "git+https://" in a or "git+ssh://" in a for a in args):
        add("git", UIMessage("args reference a git+ source"))
    return requirements


# ---------------------------------------------------------------------------
# 可执行探测
@dataclass
class ExecutableCandidate:
    """一份可选的 uvx / npx 副本(私有目录或 PATH 上找到的)。"""

    path: str
    version: str = ""
    managed: bool = False
    error: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class ProbeResult:
    key: str
    found: bool = False
    path: str = ""
    version: str = ""
    error: UIMessage | None = None   # 面向用户, UI 侧翻译
    managed: bool = False   # 命中的是插件私有副本
    # 多副本选择: 所有候选、用户选中的路径(空 = 自动)、配置指向但已丢失的路径。
    candidates: list[ExecutableCandidate] = field(default_factory=list)
    selected: str = ""
    selection_missing: str = ""
    # None preserves compatibility for injected/legacy probes. Real probes
    # explicitly distinguish an existing binary from one that can execute.
    usable: bool | None = None

    @property
    def ready(self) -> bool:
        return self.found and (self.usable if self.usable is not None
                               else self.error is None or bool(self.selection_missing))

    def as_dict(self) -> dict:
        return {
            "key": self.key,
            "found": self.found,
            "usable": self.ready,
            "path": self.path,
            "version": self.version,
            "error": self.error,
            "managed": self.managed,
            "candidates": [c.as_dict() for c in self.candidates],
            "selected": self.selected,
            "selection_missing": self.selection_missing,
        }


def _run_version(executable: str, env: dict[str, str]) -> str:
    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    completed = subprocess.run(
        [executable, "--version"],
        capture_output=True,
        text=True,
        timeout=_PROBE_TIMEOUT,
        env=env,
        **kwargs,
    )
    text = ((completed.stdout or "") + "\n" + (completed.stderr or "")).strip()
    match = _VERSION_RE.search(text)
    if completed.returncode != 0:
        raise RuntimeError(f"exit code {completed.returncode}: {text[:160]}")
    return match.group(0) if match else text.splitlines()[0][:40] if text else ""


def _search_dirs(env: dict[str, str], runtime: MCPRuntime | None) -> list[Path]:
    """候选扫描目录: 私有目录 + 子进程 PATH + Windows GUI 进程常漏掉的用户目录。"""
    directories: list[Path] = []
    seen: set[str] = set()

    def add(raw: str | Path) -> None:
        text = str(raw).strip()
        if not text:
            return
        path = Path(text).expanduser()
        key = str(path).lower() if sys.platform == "win32" else str(path)
        if key not in seen:
            seen.add(key)
            directories.append(path)

    if runtime is not None:
        add(runtime.bin_dir)
        add(runtime.node_bin_dir)
    for part in str(env.get("PATH", "")).split(os.pathsep):
        add(part)
    if sys.platform == "win32":
        for directory in _windows_executable_dirs(env):
            add(directory)
    return directories


def _path_identity(path: str | Path) -> str:
    """用于候选去重/结果复用的规范路径；Windows 路径大小写不敏感。"""
    try:
        return os.path.normcase(str(Path(path).resolve()))
    except OSError:
        return os.path.normcase(str(Path(path)))


def discover_candidates(
    family: str,
    env: dict[str, str],
    runtime: MCPRuntime | None,
) -> list[ExecutableCandidate]:
    """找出所有 uvx / npx 副本，并发探测版本(去重, 保持优先级顺序)。"""
    names = RUNTIME_FAMILIES.get(family)
    if not names:
        return []
    primary = names[0]
    candidates: list[ExecutableCandidate] = []
    seen: set[str] = set()
    for directory in _search_dirs(env, runtime):
        for variant in executable_variants(primary):
            path = directory / variant
            try:
                if not path.is_file():
                    continue
            except OSError:
                continue
            identity = _path_identity(path)
            if identity in seen:
                continue
            seen.add(identity)
            candidates.append(
                ExecutableCandidate(
                    path=str(path),
                    managed=runtime.is_managed_path(path) if runtime is not None else False,
                )
            )
            break

    def probe(candidate: ExecutableCandidate) -> None:
        try:
            candidate.version = _run_version(candidate.path, env)
        except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            candidate.error = str(exc)[:120]

    version_candidates = candidates[:_MAX_CANDIDATES]
    if len(version_candidates) == 1:
        probe(version_candidates[0])
    elif version_candidates:
        # 某份 PATH 副本挂起时只拖慢一个超时周期，而不是 N × 10 秒。
        with ThreadPoolExecutor(max_workers=len(version_candidates)) as pool:
            list(pool.map(probe, version_candidates))
    return candidates


def probe_executable(
    requirement: Requirement,
    env: dict[str, str],
    *,
    managed_root: Path | None = None,
    runtime: MCPRuntime | None = None,
) -> ProbeResult:
    """按 spawn 时完全相同的顺序解析: 用户选定副本 -> PATH(含私有目录)。"""
    result = ProbeResult(key=requirement.key)
    family = requirement.key if requirement.key in RUNTIME_FAMILIES else ""
    if runtime is not None and family:
        selected = runtime.selected_executable(family)
        result.selected = str(selected) if selected is not None else ""
        result.selection_missing = runtime.selection_missing(family)
        result.candidates = discover_candidates(family, env, runtime)
    root = managed_root if managed_root is not None else (runtime.root if runtime else None)

    for name in requirement.executables:
        resolved = runtime.resolve_command(name) if runtime is not None else None
        if resolved is None:
            try:
                resolved = _resolve_executable(name, env)
            except FileNotFoundError:
                continue
        result.found = True
        result.path = resolved
        if root is not None:
            try:
                result.managed = Path(resolved).resolve().is_relative_to(root.resolve())
            except (OSError, ValueError):
                result.managed = False

        # discover_candidates 已经运行过主命令的 --version；直接复用，避免每次
        # 诊断把最终选中的 uvx/npx 再启动一次。
        resolved_identity = _path_identity(resolved)
        candidate = next(
            (
                item
                for item in result.candidates[:_MAX_CANDIDATES]
                if _path_identity(item.path) == resolved_identity
            ),
            None,
        )
        if candidate is not None:
            result.version = candidate.version
            version_error = candidate.error
        else:
            version_error = ""
            try:
                result.version = _run_version(resolved, env)
            except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
                version_error = str(exc)
        if version_error:
            result.usable = False
            result.error = UIMessage(
                "{name} --version failed: {error}",
                {"name": Path(resolved).name, "error": version_error},
            )
        else:
            result.usable = True
        break
    else:
        result.error = UIMessage("Not found")
    if result.selection_missing:
        result.error = UIMessage(
            "Configured executable not found: {path}; using automatic selection",
            {"path": result.selection_missing},
        )
    return result


# ---------------------------------------------------------------------------
# 网络探测
@dataclass
class NetworkProbe:
    label: str
    url: str
    ok: bool = False
    status: int = 0
    latency_ms: int = 0
    error: str = ""
    group: str = ""      # pypi | npm | github | node
    preset: str = ""     # official | china

    def as_dict(self) -> dict:
        return asdict(self)


def network_endpoints(runtime: MCPRuntime | None) -> list[NetworkProbe]:
    """官方源与国内镜像各一组; 用户自定义镜像也纳入(标为 custom)。"""
    china = NETWORK_PRESETS["china"]
    endpoints = [
        NetworkProbe("PyPI", "https://pypi.org/simple/six/", group="pypi", preset="official"),
        NetworkProbe("PyPI (China mirror)", f"{china['pypi_index_url']}/six/", group="pypi", preset="china"),
        NetworkProbe("npm registry", "https://registry.npmjs.org/-/ping", group="npm", preset="official"),
        NetworkProbe("npm (npmmirror)", f"{china['npm_registry']}/-/ping", group="npm", preset="china"),
        NetworkProbe("GitHub releases", "https://github.com/astral-sh/uv/releases/latest", group="github", preset="official"),
        NetworkProbe("nodejs.org", "https://nodejs.org/dist/latest-v24.x/SHASUMS256.txt", group="node", preset="official"),
        NetworkProbe(
            "Node (npmmirror)",
            "https://registry.npmmirror.com/-/binary/node/latest-v24.x/SHASUMS256.txt",
            group="node",
            preset="china",
        ),
    ]
    if runtime is not None:
        mirrors = runtime.mirrors()
        known_pypi = {"https://pypi.org/simple", china["pypi_index_url"].rstrip("/")}
        known_npm = {"https://registry.npmjs.org", china["npm_registry"].rstrip("/")}
        custom_pypi = mirrors["pypi_index_url"].rstrip("/")
        if custom_pypi and custom_pypi not in known_pypi:
            endpoints.append(
                NetworkProbe("PyPI (configured)", f"{custom_pypi}/six/", group="pypi", preset="custom")
            )
        custom_npm = mirrors["npm_registry"].rstrip("/")
        if custom_npm and custom_npm not in known_npm:
            endpoints.append(
                NetworkProbe("npm (configured)", f"{custom_npm}/-/ping", group="npm", preset="custom")
            )
    return endpoints


def probe_network(
    endpoints: list[NetworkProbe],
    session_factory: SessionFactory,
    *,
    timeout: tuple[float, float] = _NETWORK_TIMEOUT,
) -> list[NetworkProbe]:
    """并发只读响应头(stream=True), 以首字节时间作为延迟。"""

    def probe(entry: NetworkProbe) -> NetworkProbe:
        started = time.monotonic()
        try:
            session = session_factory()
            response = session.get(entry.url, stream=True, timeout=timeout)
            try:
                entry.status = int(response.status_code)
                entry.ok = 200 <= entry.status < 400
            finally:
                response.close()
        except Exception as exc:
            entry.ok = False
            entry.error = type(exc).__name__ + (f": {exc}" if str(exc) else "")
        entry.latency_ms = int((time.monotonic() - started) * 1000)
        return entry

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(endpoints)))) as pool:
        return list(pool.map(probe, endpoints))


def suggest_preset(probes: list[NetworkProbe]) -> tuple[str, UIMessage]:
    """比较官方源与国内镜像的可达性/延迟, 返回 (建议预设, 理由)。"""
    def score(preset: str) -> tuple[int, int]:
        group_hits = {p.group for p in probes if p.preset == preset and p.ok}
        latencies = [p.latency_ms for p in probes if p.preset == preset and p.ok]
        return len(group_hits), (sum(latencies) // len(latencies)) if latencies else 10**9

    official_hits, official_latency = score("official")
    china_hits, china_latency = score("china")
    if official_hits == 0 and china_hits == 0:
        return "", UIMessage("No package source is reachable; check the proxy settings.")
    if china_hits > official_hits:
        return "china", UIMessage("Official sources are partly unreachable; mirrors respond.")
    # 官方源能用就优先官方(版本最新、无同步延迟); 只有明显慢时才建议镜像。
    if official_latency > 800 and china_latency * 2 < official_latency:
        return "china", UIMessage(
            "Mirrors are much faster ({mirror} ms vs {official} ms).",
            {"mirror": china_latency, "official": official_latency},
        )
    return "official", UIMessage(
        "Official sources reachable ({latency} ms).", {"latency": official_latency}
    )


def directory_size(*directories: Path) -> int:
    """递归统计目录字节数(不跟随符号链接); 目录不存在按 0。"""
    total = 0
    for directory in directories:
        if not directory.is_dir():
            continue
        for root, _dirs, files in os.walk(directory):
            for name in files:
                try:
                    total += os.lstat(os.path.join(root, name)).st_size
                except OSError:
                    continue
    return total


# ---------------------------------------------------------------------------
# 报告
@dataclass
class ServerDiagnosis:
    name: str
    enabled: bool
    transport: str
    requirements: list[Requirement] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)   # requirement keys

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "enabled": self.enabled,
            "transport": self.transport,
            "requirements": [r.as_dict() for r in self.requirements],
            "missing": list(self.missing),
            "ready": not self.missing,
        }


@dataclass
class DoctorReport:
    generated_at: float
    servers: list[ServerDiagnosis]
    probes: dict[str, ProbeResult]
    network: list[NetworkProbe] | None
    runtime: dict
    suggested_preset: str = ""
    suggestion_reason: UIMessage | None = None

    def as_dict(self) -> dict:
        return {
            "generated_at": self.generated_at,
            "servers": [s.as_dict() for s in self.servers],
            "probes": {k: p.as_dict() for k, p in self.probes.items()},
            "network": [n.as_dict() for n in self.network] if self.network is not None else None,
            "runtime": dict(self.runtime),
            "suggested_preset": self.suggested_preset,
            "suggestion_reason": self.suggestion_reason,
            "missing_managed": sorted(
                {
                    key
                    for s in self.servers
                    if s.enabled
                    for key in s.missing
                    if REQUIREMENT_TEMPLATES.get(key, {}).get("managed")
                }
            ),
        }


def diagnose(
    server_configs: Mapping[str, Mapping[str, object]],
    runtime: MCPRuntime | None,
    *,
    include_network: bool = False,
    include_cache_size: bool = True,
    session_factory: SessionFactory | None = None,
    probe: Callable[[Requirement, dict[str, str]], ProbeResult] | None = None,
) -> DoctorReport:
    env = runtime.build_env() if runtime is not None else dict(os.environ)
    probe_fn = probe or (lambda req, e: probe_executable(req, e, runtime=runtime))

    servers: list[ServerDiagnosis] = []
    probes: dict[str, ProbeResult] = {}
    requirements_by_key: dict[str, Requirement] = {}
    probe_inputs: dict[tuple[str, tuple[str, ...]], Requirement] = {}
    enabled_inputs: set[tuple[str, tuple[str, ...]]] = set()
    for name, entry in server_configs.items():
        requirements = infer_requirements(entry)
        diagnosis = ServerDiagnosis(
            name=str(name),
            enabled=bool(entry.get("enabled", True)),
            transport="http" if str(entry.get("url", "") or "").strip() else "stdio",
            requirements=requirements,
        )
        for requirement in requirements:
            requirements_by_key.setdefault(requirement.key, requirement)
            signature = (requirement.key, requirement.executables)
            probe_inputs.setdefault(signature, requirement)
            if diagnosis.enabled:
                enabled_inputs.add(signature)
        servers.append(diagnosis)

    # 托管工具即使暂时没有 server 需要, 也探测一次, 面板要显示"已安装/未安装"。
    for key in ("uv", "node"):
        if key not in requirements_by_key:
            requirement = _requirement(key)
            requirements_by_key[key] = requirement
            probe_inputs[(key, requirement.executables)] = requirement

    # uv/node/git 等互不依赖；并发运行可避免多个慢启动或超时串行叠加。
    requirements = list(probe_inputs.values())
    cache_bytes: int | None = None
    scan_cache = runtime is not None and include_cache_size
    worker_count = min(8, len(requirements) + (1 if scan_cache else 0))
    with ThreadPoolExecutor(max_workers=max(1, worker_count)) as pool:
        probe_futures = {
            signature: pool.submit(probe_fn, requirement, env)
            for signature, requirement in probe_inputs.items()
        }
        cache_future = (
            pool.submit(directory_size, *runtime.cache_dirs)
            if scan_cache and runtime is not None
            else None
        )
        # 按需求出现顺序写入，保持报告/UI 的稳定顺序。
        results = {signature: future.result() for signature, future in probe_futures.items()}
        for key in requirements_by_key:
            signatures = [s for s in probe_inputs if s[0] == key]
            active = [s for s in signatures if s in enabled_inputs]
            candidates = [results[s] for s in active or signatures]
            probes[key] = next((result for result in candidates if not result.ready), candidates[0])
        if cache_future is not None:
            cache_bytes = cache_future.result()

    for diagnosis in servers:
        diagnosis.missing = [
            requirement.key
            for requirement in diagnosis.requirements
            if not results[(requirement.key, requirement.executables)].ready
        ]

    runtime_summary: dict = {}
    if runtime is not None:
        mirrors = runtime.mirrors()
        runtime_summary = {
            "root": str(runtime.root),
            "resolved_preset": mirrors["resolved_preset"],
            "pypi_index_url": mirrors["pypi_index_url"],
            "npm_registry": mirrors["npm_registry"],
            "python_install_mirror": mirrors["python_install_mirror"],
            "proxy": runtime.proxy_url(),
            "python_executable": str(runtime.python_executable or ""),
            "path_prepend": [str(p) for p in runtime.path_prepend_dirs()],
            "cache_bytes": cache_bytes,
        }

    network: list[NetworkProbe] | None = None
    suggested = ""
    reason: UIMessage | None = None
    if include_network:
        network = probe_network(
            network_endpoints(runtime), session_factory or default_session_factory
        )
        suggested, reason = suggest_preset(network)

    return DoctorReport(
        generated_at=time.time(),
        servers=servers,
        probes=probes,
        network=network,
        runtime=runtime_summary,
        suggested_preset=suggested,
        suggestion_reason=reason,
    )


class Doctor:
    """持有最近一次报告；运行时探测与缓存统计使用互不阻塞的工作线程。"""

    def __init__(
        self,
        server_configs_provider: Callable[[], Mapping[str, Mapping[str, object]]],
        runtime_provider: Callable[[], MCPRuntime | None],
        *,
        session_factory: SessionFactory | None = None,
    ) -> None:
        self._server_configs = server_configs_provider
        self._runtime = runtime_provider
        self._session_factory = session_factory
        self._lock = threading.Lock()
        self._report: DoctorReport | None = None
        self._thread: threading.Thread | None = None
        self._error = ""
        self._cache_thread: threading.Thread | None = None
        self._cache_pending: tuple[int, str, tuple[Path, ...]] | None = None
        self._cache_generation = 0
        self._cache_root = ""
        self._cache_bytes: int | None = None
        self._cache_error = ""

    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    @property
    def cache_running(self) -> bool:
        thread = self._cache_thread
        return thread is not None and thread.is_alive()

    def run(self, include_network: bool = False) -> DoctorReport:
        runtime = self._runtime()
        report = diagnose(
            self._server_configs(),
            runtime,
            include_network=include_network,
            include_cache_size=False,
            session_factory=self._session_factory,
        )
        with self._lock:
            if (
                runtime is not None
                and self._cache_root == str(runtime.root)
                and self._cache_bytes is not None
            ):
                report.runtime["cache_bytes"] = self._cache_bytes
            self._report = report
            self._error = ""
        if runtime is not None:
            self._request_cache_refresh(runtime)
        return report

    def _request_cache_refresh(self, runtime: MCPRuntime) -> None:
        """合并重复请求；慢速目录扫描不延长主诊断的 ``running`` 状态。"""
        with self._lock:
            self._cache_generation += 1
            self._cache_pending = (
                self._cache_generation,
                str(runtime.root),
                tuple(runtime.cache_dirs),
            )
            self._cache_error = ""
            if self.cache_running:
                return
            thread = threading.Thread(
                target=self._cache_worker,
                name="mcp-doctor-cache",
                daemon=True,
            )
            self._cache_thread = thread
        thread.start()

    def _cache_worker(self) -> None:
        while True:
            with self._lock:
                request = self._cache_pending
                self._cache_pending = None
                if request is None:
                    self._cache_thread = None
                    return
            generation, root, directories = request
            try:
                size = directory_size(*directories)
                error = ""
            except Exception as exc:
                logger.exception("[MCP doctor] cache size scan failed: %s", exc)
                size = None
                error = str(exc)
            with self._lock:
                # 新请求到来时丢弃旧扫描结果，循环随后处理最新目录快照。
                if generation != self._cache_generation:
                    continue
                self._cache_root = root
                self._cache_bytes = size
                self._cache_error = error
                if self._report is not None and self._report.runtime.get("root") == root:
                    self._report.runtime["cache_bytes"] = size

    def run_async(self, include_network: bool = False) -> bool:
        with self._lock:
            if self.running:
                return False

            def worker() -> None:
                try:
                    self.run(include_network)
                except Exception as exc:  # 诊断本身失败也要显示出来
                    logger.exception("[MCP doctor] diagnosis failed: %s", exc)
                    with self._lock:
                        self._error = str(exc)

            self._thread = threading.Thread(target=worker, name="mcp-doctor", daemon=True)
        self._thread.start()
        return True

    def snapshot(self) -> dict:
        with self._lock:
            report = self._report
            error = self._error
            cache_error = self._cache_error
        return {
            "running": self.running,
            "error": error,
            "cache_running": self.cache_running,
            "cache_error": cache_error,
            "report": report.as_dict() if report is not None else None,
        }


__all__ = [
    "Doctor",
    "DoctorReport",
    "ExecutableCandidate",
    "NetworkProbe",
    "ProbeResult",
    "REQUIREMENT_TEMPLATES",
    "Requirement",
    "ServerDiagnosis",
    "diagnose",
    "directory_size",
    "discover_candidates",
    "infer_requirements",
    "network_endpoints",
    "probe_executable",
    "probe_network",
    "suggest_preset",
]
