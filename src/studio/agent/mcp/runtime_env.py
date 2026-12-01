"""MCP 子进程运行时环境: 代理 / 镜像 / 私有目录的唯一注入点。

stdio MCP server 多由 ``uvx``(Python) 或 ``npx``(Node) 拉起, 首次运行都要从
PyPI / npm / GitHub 下载。这里把插件偏好里的代理、用户选择的镜像预设以及
插件私有的 bin / 缓存目录统一写进子进程环境, 让 ``_spawn`` 与后续的环境诊断、
托管下载共用同一份逻辑, 避免两边不一致。

优先级(低 -> 高): os.environ < 本模块注入 < server 配置里的 ``env``。
用户在 agent_config.json 里显式写的变量永远最终生效。
"""

from __future__ import annotations

import locale as _locale
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping

try:
    import bpy
except ImportError:  # Unit tests and tooling run outside Blender.
    bpy = None

try:
    from ....network import get_proxy_config
except (ImportError, ValueError):  # Allow isolated loading in tests/tools.
    get_proxy_config = None

NETWORK_PRESETS: dict[str, dict[str, str]] = {
    # 官方源: 不注入任何镜像变量, 行为与用户直接在终端运行一致。
    "official": {
        "pypi_index_url": "",
        "npm_registry": "",
        "python_install_mirror": "",
    },
    # 中国大陆: PyPI / npm / python-build-standalone 三处都换成国内镜像。
    # PyPI 用阿里云而不是清华 TUNA: TUNA 对 uv 的并发请求会间歇性返回 403,
    # uv 会把 403 当作"该索引没有此包"直接停止搜索, 冷启动因此整体失败。
    "china": {
        "pypi_index_url": "https://mirrors.aliyun.com/pypi/simple",
        "npm_registry": "https://registry.npmmirror.com",
        "python_install_mirror": (
            "https://registry.npmmirror.com/-/binary/python-build-standalone"
        ),
    },
}
NETWORK_PRESET_CHOICES = ("auto", "official", "china", "custom")
LOOPBACK_NO_PROXY = ("localhost", "127.0.0.1", "::1")

# 私有目录布局(相对 MCPRuntime.root):
RUNTIME_BIN_DIR = "bin"          # 托管的 uv / uvx 二进制
UV_CACHE_DIR = "uv/cache"
UV_TOOL_DIR = "uv/tools"
UV_PYTHON_DIR = "uv/python"
NPM_CACHE_DIR = "npm/cache"
NODE_ROOT_DIR = "node"           # 托管 Node 解包到 node/current

_DEFAULT_SETTINGS: dict[str, object] = {
    "network_preset": "auto",
    "pypi_index_url": "",
    "npm_registry": "",
    "python_install_mirror": "",
    "inherit_proxy": True,
    "use_blender_python": True,
    # 托管下载: 版本留空用内置默认; download_base_url 指向自建 CDN(可选)。
    "managed_uv_version": "",
    "managed_node_version": "",
    "download_base_url": "",
    # 多副本时用户指定的可执行文件(uvx / npx 的绝对路径); 空 = 自动(私有副本优先)。
    "uv_executable": "",
    "node_executable": "",
}
RUNTIME_SETTING_KEYS = frozenset(_DEFAULT_SETTINGS)

# 命令名 -> 运行时家族; 家族 -> (用户可选的主可执行文件, 同目录兄弟命令)。
_PACKAGE_RUNNER_FAMILIES = {
    "uvx": "uv",
    "uv": "uv",
    "npx": "node",
    "npm": "node",
    "node": "node",
}
RUNTIME_FAMILIES: dict[str, tuple[str, ...]] = {
    "uv": ("uvx", "uv"),
    "node": ("npx", "node", "npm"),
}
_FAMILY_SETTING_KEY = {"uv": "uv_executable", "node": "node_executable"}


def command_basename(command: str) -> str:
    """去掉目录与 Windows 扩展名后的命令名; 配置里可能写着任意平台的绝对路径。"""
    name = str(command).strip().replace("\\", "/").rsplit("/", 1)[-1].lower()
    for suffix in (".exe", ".cmd", ".bat"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def package_runner_family(command: str) -> str:
    """``uvx`` / ``uv`` 返回 ``uv``, ``npx`` / ``npm`` / ``node`` 返回 ``node``, 其它返回空串。"""
    return _PACKAGE_RUNNER_FAMILIES.get(command_basename(command), "")


def executable_variants(name: str) -> tuple[str, ...]:
    """当前平台上一个命令名可能对应的文件名(Windows 补 .exe/.cmd/.bat)。"""
    if sys.platform != "win32":
        return (name,)
    return (f"{name}.exe", f"{name}.cmd", f"{name}.bat", name)


def normalize_runtime_settings(raw: Mapping[str, object] | None) -> dict[str, object]:
    """把 agent_config.json 的 ``mcp_runtime`` 段规范化为完整字典。"""
    settings = dict(_DEFAULT_SETTINGS)
    if not isinstance(raw, Mapping):
        return settings
    preset = str(raw.get("network_preset", "auto") or "auto").strip().lower()
    settings["network_preset"] = preset if preset in NETWORK_PRESET_CHOICES else "auto"
    for key in (
        "pypi_index_url",
        "npm_registry",
        "python_install_mirror",
        "managed_uv_version",
        "managed_node_version",
        "download_base_url",
        "uv_executable",
        "node_executable",
    ):
        value = raw.get(key, "")
        settings[key] = str(value).strip() if isinstance(value, str) else ""
    for key in ("inherit_proxy", "use_blender_python"):
        value = raw.get(key)
        if isinstance(value, bool):
            settings[key] = value
    return settings


def detect_region_preset(locale_hint: str = "") -> str:
    """``auto`` 预设的落点: 中文环境走国内镜像, 其余走官方源。

    这只是首次运行的合理猜测; 网络诊断可以在此基础上给出更准确的建议。
    """
    hint = str(locale_hint or "").strip()
    if not hint:
        hint = _system_locale_hint()
    return "china" if hint.lower().replace("-", "_").startswith("zh") else "official"


def _system_locale_hint() -> str:
    for key in ("LC_ALL", "LC_MESSAGES", "LANG"):
        value = os.environ.get(key, "")
        if value:
            return value
    try:
        language, _encoding = _locale.getlocale()
    except ValueError:
        return ""
    return language or ""


def resolve_mirrors(settings: Mapping[str, object], locale_hint: str = "") -> dict[str, str]:
    """根据预设 + 自定义覆盖得出最终生效的三个镜像地址。

    ``custom`` 只使用用户显式填写的值; 其它预设允许用户逐项覆盖预设值。
    """
    preset = str(settings.get("network_preset", "auto"))
    if preset == "auto":
        preset = detect_region_preset(locale_hint)
    base = dict(NETWORK_PRESETS.get(preset, NETWORK_PRESETS["official"]))
    if preset == "custom":
        base = dict(NETWORK_PRESETS["official"])
    for key in base:
        override = str(settings.get(key, "") or "").strip()
        if override:
            base[key] = override
    base["resolved_preset"] = preset
    return base


def blender_python_executable() -> Path | None:
    """当前解释器若是 Blender 自带 Python 则返回其路径(2.91+ sys.executable 即为它)。"""
    executable = Path(sys.executable or "")
    if not executable.name or "python" not in executable.name.lower():
        return None
    return executable if executable.is_file() else None


def merge_no_proxy(existing: str) -> str:
    items = [part.strip() for part in str(existing or "").split(",") if part.strip()]
    for host in LOOPBACK_NO_PROXY:
        if host not in items:
            items.append(host)
    return ",".join(items)


def _prepend_path(current: str, directories: list[Path]) -> str:
    parts = [part for part in str(current or "").split(os.pathsep) if part]
    prepend: list[str] = []
    for directory in directories:
        text = str(directory)
        if text not in parts and text not in prepend:
            prepend.append(text)
    return os.pathsep.join(prepend + parts)


@dataclass
class MCPRuntime:
    """一次配置加载对应一个实例; ``build_env`` 在 spawn 时按当前代理快照求值。"""

    root: Path
    settings: dict[str, object] = field(default_factory=lambda: dict(_DEFAULT_SETTINGS))
    locale_hint: str = ""
    proxy_provider: Callable[[], str] | None = None
    python_executable: Path | None = None

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.settings = normalize_runtime_settings(self.settings)
        if self.python_executable is None and self.settings["use_blender_python"]:
            self.python_executable = blender_python_executable()

    # 目录 ---------------------------------------------------------------
    @property
    def bin_dir(self) -> Path:
        return self.root / RUNTIME_BIN_DIR

    @property
    def uv_cache_dir(self) -> Path:
        return self.root / UV_CACHE_DIR

    @property
    def uv_tool_dir(self) -> Path:
        return self.root / UV_TOOL_DIR

    @property
    def uv_python_dir(self) -> Path:
        return self.root / UV_PYTHON_DIR

    @property
    def npm_cache_dir(self) -> Path:
        return self.root / NPM_CACHE_DIR

    @property
    def node_root(self) -> Path:
        return self.root / NODE_ROOT_DIR

    @property
    def node_dir(self) -> Path:
        """托管 Node 的解包目录(node/current)。"""
        return self.node_root / "current"

    @property
    def node_bin_dir(self) -> Path:
        # Windows 归档把 node.exe / npx.cmd 放在顶层, 其它平台在 bin/。
        return self.node_dir if sys.platform == "win32" else self.node_dir / "bin"

    @property
    def cache_dirs(self) -> tuple[Path, ...]:
        """可随时清空重建的目录(不含托管二进制本身)。"""
        return (
            self.uv_cache_dir,
            self.uv_python_dir,
            self.npm_cache_dir,
            self.root / "downloads",
        )

    def ensure_dirs(self) -> None:
        for directory in (
            self.bin_dir,
            self.uv_cache_dir,
            self.uv_tool_dir,
            self.uv_python_dir,
            self.npm_cache_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def is_managed_path(self, path: Path | str) -> bool:
        try:
            return Path(path).resolve().is_relative_to(self.root.resolve())
        except (OSError, ValueError):
            return False

    # 用户指定的运行时副本 ---------------------------------------------------
    def selected_executable(self, family: str) -> Path | None:
        """``uv_executable`` / ``node_executable`` 指向的文件(存在时)。"""
        key = _FAMILY_SETTING_KEY.get(family)
        if key is None:
            return None
        raw = str(self.settings.get(key, "") or "").strip()
        if not raw:
            return None
        path = Path(raw).expanduser()
        return path if path.is_file() else None

    def selection_missing(self, family: str) -> str:
        """配置了路径但文件已不存在时返回该路径, 供诊断面板提示; 否则空串。"""
        key = _FAMILY_SETTING_KEY.get(family)
        raw = str(self.settings.get(key, "") or "").strip() if key else ""
        return raw if raw and self.selected_executable(family) is None else ""

    def resolve_command(self, command: str) -> str | None:
        """把裸命令名(uvx / uv / npx / node / npm)映射到用户选定副本的同目录文件。

        配置里写的是绝对路径时不做替换——那是用户对单个 server 的显式指定。
        """
        text = str(command).strip()
        if not text or "/" in text or "\\" in text:
            return None
        family = package_runner_family(text)
        selected = self.selected_executable(family) if family else None
        if selected is None:
            return None
        base = command_basename(text)
        if command_basename(selected.name) == base:
            return str(selected)
        for variant in executable_variants(base):
            sibling = selected.with_name(variant)
            if sibling.is_file():
                return str(sibling)
        return None

    # 求值 ---------------------------------------------------------------
    def mirrors(self) -> dict[str, str]:
        return resolve_mirrors(self.settings, self.locale_hint)

    def proxy_url(self) -> str:
        if not self.settings["inherit_proxy"]:
            return ""
        provider = self.proxy_provider or _addon_proxy_url
        try:
            return str(provider() or "").strip()
        except Exception:  # 代理快照不可用时按无代理处理, 不阻断 MCP 启动。
            return ""

    def injected_env(self, *, pypi_mirror: bool = True) -> dict[str, str]:
        """本模块注入的变量(不含 os.environ 与 server env), 供诊断面板展示。

        ``pypi_mirror=False`` 时不注入 PyPI 镜像(启动前探测发现镜像拒绝访问),
        uv / pip 直连官方源; 其余镜像不受影响。
        """
        env: dict[str, str] = {}
        mirrors = self.mirrors()
        if mirrors["pypi_index_url"] and pypi_mirror:
            # 镜像作为附加索引排在 pypi.org 之前, 而不是用 UV_DEFAULT_INDEX 替换它:
            # 镜像缺少某个包(404)时 uv 会继续查官方源; 镜像正常时不会访问官方源。
            # 不用 UV_INDEX_STRATEGY=unsafe-*: 那会让每个包都同时请求官方源,
            # 官方源不可达就整体失败——正是选择镜像的用户最常遇到的情况。
            # 镜像返回 403 由 client 的启动前探测处理(本次 spawn 去掉镜像)。
            env["UV_INDEX"] = mirrors["pypi_index_url"]
            env["PIP_INDEX_URL"] = mirrors["pypi_index_url"]
        if mirrors["python_install_mirror"]:
            env["UV_PYTHON_INSTALL_MIRROR"] = mirrors["python_install_mirror"]
        if mirrors["npm_registry"]:
            env["npm_config_registry"] = mirrors["npm_registry"]

        env["UV_CACHE_DIR"] = str(self.uv_cache_dir)
        env["UV_TOOL_DIR"] = str(self.uv_tool_dir)
        env["UV_TOOL_BIN_DIR"] = str(self.bin_dir)
        env["UV_PYTHON_INSTALL_DIR"] = str(self.uv_python_dir)
        env["npm_config_cache"] = str(self.npm_cache_dir)
        # 子进程里没有终端, 进度条只会污染 stderr 尾部诊断信息。
        env["UV_NO_PROGRESS"] = "1"
        env["npm_config_progress"] = "false"
        env["npm_config_update_notifier"] = "false"
        if self.python_executable is not None:
            # Blender 自带解释器排在 PATH 最前, uv 满足版本要求时直接复用,
            # 不满足再按镜像下载托管 Python。
            env["UV_PYTHON_PREFERENCE"] = "system"

        proxy = self.proxy_url()
        if proxy:
            for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                env[key] = proxy
        return env

    def path_prepend_dirs(self) -> list[Path]:
        """排在系统 PATH 之前的目录, 顺序即优先级。

        - 私有 uv 目录: 用户没有另选 uvx 时才加入, 否则会盖过用户的选择;
        - Blender 自带 Python: 放在任何 Node 目录之前, 避免系统 Node 所在目录
          (如 /usr/local/bin)里的 python 抢走 uv 的解释器选择;
        - Node: 用户选定的 npx 所在目录(npx 脚本要在 PATH 上找到同目录的 node),
          否则已安装的托管 Node。
        """
        directories: list[Path] = []
        uv_selected = self.selected_executable("uv")
        if uv_selected is None or self.is_managed_path(uv_selected):
            directories.append(self.bin_dir)
        if self.python_executable is not None:
            directories.append(self.python_executable.parent)
        node_selected = self.selected_executable("node")
        if node_selected is not None:
            directories.append(node_selected.parent)
        elif self.node_bin_dir.is_dir():
            directories.append(self.node_bin_dir)
        return directories

    def build_env(
        self,
        server_env: Mapping[str, object] | None = None,
        base_env: Mapping[str, str] | None = None,
        *,
        pypi_mirror: bool = True,
    ) -> dict[str, str]:
        """组装最终传给 ``subprocess.Popen`` 的环境。"""
        env: dict[str, str] = dict(os.environ if base_env is None else base_env)
        env.update(self.injected_env(pypi_mirror=pypi_mirror))
        env["PATH"] = _prepend_path(env.get("PATH", ""), self.path_prepend_dirs())
        if env.get("HTTPS_PROXY") or env.get("HTTP_PROXY"):
            merged = merge_no_proxy(env.get("NO_PROXY") or env.get("no_proxy") or "")
            env["NO_PROXY"] = merged
            env["no_proxy"] = merged
        for key, value in (server_env or {}).items():
            env[str(key)] = str(value)
        return env


def _addon_proxy_url() -> str:
    """读取插件偏好的代理快照(纯 Python, 可在工作线程调用)。"""
    if get_proxy_config is None:
        return ""
    enabled, proxy_url = get_proxy_config()
    return proxy_url if enabled else ""


def blender_locale_hint() -> str:
    """在 Blender 主线程调用: 取界面语言作为 ``auto`` 预设的地区依据。"""
    if bpy is None:
        return ""
    return str(bpy.app.translations.locale or "")


__all__ = [
    "LOOPBACK_NO_PROXY",
    "MCPRuntime",
    "NETWORK_PRESETS",
    "NETWORK_PRESET_CHOICES",
    "RUNTIME_FAMILIES",
    "RUNTIME_SETTING_KEYS",
    "blender_locale_hint",
    "blender_python_executable",
    "command_basename",
    "detect_region_preset",
    "executable_variants",
    "merge_no_proxy",
    "normalize_runtime_settings",
    "package_runner_family",
    "resolve_mirrors",
]
