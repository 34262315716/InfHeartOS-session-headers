"""imgui 按钮音效管理器

使用 Blender 内置的 aud 模块播放音效，无需外部依赖。

支持按主题目录加载音效资源，并基于统一的 sound key 规则解析
控件交互音效：
- `控件类型_行为_命名控件`
- `控件类型_行为`
- `行为`（可选兜底）

用法：
    sm = SoundManager.get_instance()
    sm.load_theme("style1")      # 加载主题
    sm.set_volume(1.0)            # 设置主音量(0~5)
    sm.set_enabled(True)          # 启用/禁用
    sm.play_ui_sound("button", "hover", item_id=imgui.get_item_id())
    sm.play_ui_sound("button", "click", sound_key="generate")
"""

from __future__ import annotations

import aud
import bpy
import json
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from ...utils.assets import Assets
from ..gui import feedback_policy
from ..sound_theme_identity import valid_sound_theme_name

_SOUNDS_ROOT = Assets.get_instance().get_sound_path()

# Blender locale → 语音包 locale 映射
_LOCALE_MAP: dict[str, str] = {
    "zh_CN": "zh-CN",
    "zh_HANS": "zh-CN",
    "zh_TW": "zh-TW",
    "zh_HANT": "zh-TW",
    "ja_JP": "ja",
    "en_UK": "en",
    "en_US": "en",
}


def get_voice_locale() -> str:
    """将 Blender locale 转换为语音包使用的 locale key。

    Blender locale 格式如 zh_CN, zh_HANS, ja_JP, en_US 等，
    语音包 library.json 使用 zh-CN, zh-TW, ja, en 等格式。
    """
    try:
        bl_locale = bpy.app.translations.locale  # e.g. "zh_HANS", "zh_CN", "ja_JP"
    except Exception:
        return "en"

    # 精确匹配
    if bl_locale in _LOCALE_MAP:
        return _LOCALE_MAP[bl_locale]

    # 下划线转连字符尝试
    hyphen = bl_locale.replace("_", "-")
    if hyphen in ("zh-CN", "zh-TW", "ja", "en"):
        return hyphen

    # 取语言前缀 fallback
    prefix = bl_locale.split("_")[0]
    prefix_map = {"zh": "zh-CN", "ja": "ja", "en": "en"}
    return prefix_map.get(prefix, "en")


def _strip_json_comments(text: str) -> str:
    """移除 JSON 中的 // 行注释（简易实现，不处理字符串内的 //）。"""
    import re
    return re.sub(r'(?m)^\s*//.*$', '', text)


def _read_library_json(theme_dir: Path) -> dict:
    """读取主题目录下的 library.json，兼容带注释的 JSON。"""
    library_path = theme_dir / "library.json"
    if not library_path.exists():
        return {}
    try:
        raw = library_path.read_text(encoding="utf-8")
        return json.loads(_strip_json_comments(raw))
    except Exception:
        return {}


@dataclass
class SoundTheme:
    """一个音效主题，持有主题目录与可解析的 sound key 资源索引。

    目录结构约定（与 Warden 角色包一致）：
        <theme_dir>/
            library.json        # 主题元数据（名称、描述、缩略图等）
            thumbnails.png      # 缩略图
            audio/              # 音效文件目录
                Button_Click.mp3
                Button_Hover.mp3
                ...

    asset_map 的 key 统一为小写下划线格式（如 button_click_generate），
    由 audio/ 目录下的文件名（stem）转小写得到。
    """

    name: str
    display_name: dict[str, str]
    theme_dir: Path
    asset_map: dict[str, Path]
    metadata: dict
    notification_path: Optional[Path] = None

    @classmethod
    def from_dir(cls, theme_dir: Path) -> "SoundTheme":
        asset_map: dict[str, Path] = {}
        data = _read_library_json(theme_dir)
        library = data.get("library", {}) if isinstance(data, dict) else {}

        # 显示名称
        raw_name = library.get("name", {}) if isinstance(library, dict) else {}
        if isinstance(raw_name, str):
            display_name = {"en": raw_name}
        elif isinstance(raw_name, dict):
            display_name = {k: str(v) for k, v in raw_name.items() if isinstance(k, str)}
        else:
            display_name = {}
        if not display_name:
            display_name = {"en": theme_dir.name}

        # 扫描 audio/ 子目录
        audio_dir = theme_dir / "audio"
        if audio_dir.is_dir():
            for sound_path in audio_dir.iterdir():
                if not sound_path.is_file():
                    continue
                if sound_path.suffix.lower() not in {".wav", ".mp3", ".ogg"}:
                    continue
                key = sound_path.stem.lower()
                asset_map.setdefault(key, sound_path)

        notification_path = asset_map.get("notification")
        return cls(
            name=theme_dir.name,
            display_name=display_name,
            theme_dir=theme_dir,
            asset_map=asset_map,
            metadata=library if isinstance(library, dict) else {},
            notification_path=notification_path,
        )

    def get_display_name(self, lang: str = "en") -> str:
        """获取指定语言的显示名称，fallback 到 en 再到目录名。"""
        return self.display_name.get(lang) or self.display_name.get("en") or self.name

    def is_valid(self) -> bool:
        return bool(self.asset_map)

    def resolve(self, candidates: list[str]) -> Path | None:
        for key in candidates:
            if path := self.asset_map.get(key):
                return path
        return None


class SoundManager:
    """全局音效管理器(单例)。

    - 使用 Blender 内置 aud 模块播放，无需额外安装。
    - _aud_device 持久化，避免 GC 导致播放中断。
    - hover 节流：记录上一次 hovered 的 imgui item id，只在目标切换时触发，
      避免 imgui 每帧都报告 hovered 导致爆音。
    - click 节流：时间戳差值 >= CLICK_THROTTLE 秒。
    - 所有播放在 daemon 线程中执行，不阻塞 GPU 渲染线程。
    - UI 控件音效使用统一 sound key 规则解析主题内资源：
      `控件类型_行为_命名控件 -> 控件类型_行为 -> 行为`。
    """

    CLICK_THROTTLE: float = 0.05  # 秒

    _instance: "SoundManager | None" = None

    def __init__(self) -> None:
        self._theme: SoundTheme | None = None
        self._volume: float = 1.0
        self._enabled: bool = True

        # hover 节流：按 imgui context 记录上一帧 hovered 的 item id。
        # 多视口下每个视口有独立 imgui context，但同名控件的 item id 相同；
        # 若共用一个标量，会被其他视口的绘制帧反复重置导致 hover 音效每帧重播。
        self._last_hover_ids: dict[int, int] = {}
        # hover 退化时间节流(item_id == -1 时使用)
        self._last_hover_time: float = 0.0

        self._last_click_time: float = 0.0

        # 持久化 aud.Device 实例(避免 GC 截断播放)
        self._aud_device: aud.Device | None = None
        self._device_lock: threading.Lock = threading.Lock()
        # Only the newest sound is allowed to own the device.  The serial
        # protects the short async window before a thread has a handle.
        self._playback_lock: threading.Lock = threading.Lock()
        self._playback_serial: int = 0
        self._active_handle = None
        self._init_device()
        self._feedback_owner = "sound-manager:" + str(id(self))
        feedback_policy.register_stopper(self._feedback_owner, self.stop_all)

    # ------------------------------------------------------------------
    # 单例
    # ------------------------------------------------------------------

    @classmethod
    def get_instance(cls) -> "SoundManager":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """插件注销时清理单例。"""
        if cls._instance is not None:
            cls._instance.stop_all()
            feedback_policy.unregister_stopper(cls._instance._feedback_owner)
        cls._instance = None

    # ------------------------------------------------------------------
    # hover 状态(按 imgui context 隔离)
    # ------------------------------------------------------------------

    @staticmethod
    def _hover_context_key() -> int:
        try:
            from slimgui import imgui

            return id(imgui.get_current_context())
        except Exception:
            return 0

    def _get_last_hover_id(self) -> int:
        return self._last_hover_ids.get(self._hover_context_key(), -1)

    def _set_last_hover_id(self, item_id: int) -> None:
        self._last_hover_ids[self._hover_context_key()] = item_id

    def clear_hover(self, item_id: int) -> None:
        """当前 context 中该 item 不再 hovered 时调用，使再次 hover 可重新发声。

        只清除当前 imgui context 自己的记录，避免多视口互相刷掉状态。
        """
        # The ordinary frame visits dozens of non-hovered controls. Avoid an
        # ImGui context lookup unless this item is actually retained by one
        # of the (normally one or two) live contexts.
        if item_id not in self._last_hover_ids.values():
            return
        ctx_key = self._hover_context_key()
        if self._last_hover_ids.get(ctx_key, -1) == item_id:
            self._last_hover_ids[ctx_key] = -1

    # ------------------------------------------------------------------
    # 设备初始化
    # ------------------------------------------------------------------

    def _init_device(self) -> None:
        try:
            self._aud_device = aud.Device()
        except Exception:
            self._aud_device = None

    # ------------------------------------------------------------------
    # 配置接口(供 Preferences update 回调调用)
    # ------------------------------------------------------------------

    def load_theme(self, theme_name: str = "default", sounds_root: Path = _SOUNDS_ROOT) -> bool:
        """加载指定名称的音效主题，返回是否成功。"""
        if not theme_name or theme_name == "none":
            self._theme = None
            return False
        theme_dir = sounds_root / theme_name
        theme = SoundTheme.from_dir(theme_dir)
        if theme.is_valid():
            self._theme = theme
            return True
        self._theme = None
        return False

    @staticmethod
    def build_sound_candidates(widget_type: str, interaction: str, sound_key: str | None = None) -> list[str]:
        """按统一规则构造候选 sound key 列表。"""
        candidates: list[str] = []
        widget_type = (widget_type or "").strip().lower()
        interaction = (interaction or "").strip().lower()
        sound_key = (sound_key or "").strip().lower()

        if widget_type and interaction and sound_key:
            candidates.append(f"{widget_type}_{interaction}_{sound_key}")
        if widget_type and interaction:
            candidates.append(f"{widget_type}_{interaction}")
        if interaction:
            candidates.append(interaction)
        return candidates

    def resolve_ui_sound(
        self, widget_type: str, interaction: str, sound_key: str | None = None,
        *, preview: bool = False,
    ) -> Path | None:
        """根据控件类型、交互行为和逻辑 key 解析主题中的音效文件。"""
        if ((not self._enabled and not preview)
                or not feedback_policy.allowed("operation", preview=preview)
                or self._theme is None):
            return None
        candidates = self.build_sound_candidates(widget_type, interaction, sound_key)
        return self._theme.resolve(candidates)

    def resolve_preview_asset(self, kind: str, *, theme_name: str | None = None) -> Path | None:
        """Read a local sample without claiming task events or starting playback.

        The preview owns its draft channel gates, gain and playback handle. A
        waiting sample is optional; never substitute a success/failure cue for it.
        """
        theme = self._theme
        if theme_name is not None:
            if theme_name == "none" or not valid_sound_theme_name(theme_name):
                return None
            # A draft may audition a pack while the actual selection is None.
            # Resolve only local assets; never replace the live pack or channel
            # configuration. This happens on explicit playback, not per frame.
            theme = SoundTheme.from_dir(_SOUNDS_ROOT / theme_name)
        if theme is None:
            return None
        candidates = {
            "click": self.build_sound_candidates("button", "click", "switch"),
            "task_success": ["message_generatesuccess", "message_outputsuccess"],
            "task_failure": ["message_generatefailed"],
            "task_waiting": ["message_waiting", "message_waitingforuser"],
        }.get(kind, [])
        for key in candidates:
            path = theme.asset_map.get(key)
            if path is not None and path.is_file():
                return path
        return None

    def set_volume(self, volume: float) -> None:
        try:
            value = float(volume)
        except (TypeError, ValueError):
            value = 1.0
        self._volume = max(0.0, min(5.0, value))

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        if not enabled:
            self.stop_all()

    # ------------------------------------------------------------------
    # 播放接口
    # ------------------------------------------------------------------

    def play_hover(self, item_id: int = -1, sound_path: str | Path | None = None) -> None:
        """播放 hover 音效。

        item_id 为 imgui.get_item_id() 的返回值。
        仅在 hovered 目标切换时触发，避免每帧重复播放。
        传入 -1 则退化为时间节流（0.08s）。
        可显式传入 sound_path 覆盖主题默认 hover 音效。
        """
        if not self._enabled or not feedback_policy.allowed("operation") or self._theme is None:
            return

        if item_id != -1:
            # 基于 item id 变化节流(按 imgui context 隔离)
            if item_id == self._get_last_hover_id():
                return
            self._set_last_hover_id(item_id)
        else:
            # 退化为时间节流
            now = time.monotonic()
            if now - self._last_hover_time < 0.08:
                return
            self._last_hover_time = now

        resolved_path = Path(sound_path) if sound_path is not None else self.resolve_ui_sound("button", "hover")
        if resolved_path is None:
            return
        self._play_async(resolved_path)

    def play_click(self, sound_path: str | Path | None = None) -> None:
        """播放 click 音效（时间节流）。"""
        if not self._enabled or not feedback_policy.allowed("operation") or self._theme is None:
            return
        now = time.monotonic()
        if now - self._last_click_time < self.CLICK_THROTTLE:
            return
        self._last_click_time = now
        resolved_path = Path(sound_path) if sound_path is not None else self.resolve_ui_sound("button", "click")
        if resolved_path is None:
            return
        self._play_async(resolved_path)

    def play_ui_sound(
        self,
        widget_type: str,
        interaction: str,
        sound_key: str | None = None,
        item_id: int = -1,
    ) -> None:
        """统一播放 UI 控件音效。

        - sound_key 只负责命名控件匹配，不参与 hover 节流。
        - item_id 仅用于 hover 去重节流。
        """
        sound_path = self.resolve_ui_sound(widget_type, interaction, sound_key)
        if sound_path is None:
            return
        if interaction == "hover":
            self.play_hover(item_id=item_id, sound_path=sound_path)
            return
        if interaction == "click":
            self.play_click(sound_path=sound_path)
            return
        self.play(sound_path)

    def play_message(self, message_key: str, *, event_key: str = "") -> bool:
        """播放事件消息音效（无节流）。

        message_key 对应 audio/ 目录下的文件名（不含扩展名），如：
        - "message_generatesuccess"
        - "message_generatefailed"
        - "message_outputsuccess"
        """
        # Task notifications are independent of optional button/hover sounds.
        # Consume muted events so repeated delivery cannot replay on unmute.
        if not feedback_policy.allowed("task"):
            feedback_policy.claim_event(event_key)
            return False
        if self._theme is None:
            return False
        key = message_key.strip().lower()
        path = self._theme.asset_map.get(key)
        if path and path.exists():
            if not feedback_policy.claim_event(event_key):
                return False
            if self._play_async(path, channel="task"):
                return True
            feedback_policy.release_event(event_key)
        return False

    def play_slider_drag(self) -> None:
        """播放 slider 拖拽音效（时间节流，复用 click 节流逻辑）。"""
        if not self._enabled or not feedback_policy.allowed("operation") or self._theme is None:
            return
        now = time.monotonic()
        if now - self._last_click_time < 0.02:
            return
        self._last_click_time = now
        path = self._theme.asset_map.get("slider_drag")
        if path and path.exists():
            self._play_async(path)

    def play_notification(self, *, event_key: str = "") -> bool:
        """播放通知音效(无节流，每次调用均触发)。

        若主题目录中不存在 notification.wav，则静默跳过。
        """
        if not feedback_policy.allowed("task"):
            feedback_policy.claim_event(event_key)
            return False
        if self._theme is None:
            return False
        if self._theme.notification_path is None or not self._theme.notification_path.exists():
            return False
        if not feedback_policy.claim_event(event_key):
            return False
        if self._play_async(self._theme.notification_path, channel="task"):
            return True
        feedback_policy.release_event(event_key)
        return False

    def play(self, sound_path: str | Path, *, preview: bool = False) -> bool:
        """Play an operation sound; explicit samples can bypass feedback mute."""
        if not preview and not self._enabled:
            return False
        if not feedback_policy.allowed("operation", preview=preview):
            return False
        p = Path(sound_path)
        if not p.exists():
            return False
        return self._play_async(p, preview=preview)

    def reset_hover(self) -> None:
        """帧结束后重置当前 context 的 hover 状态，可在每帧末尾调用(可选)。"""
        self._last_hover_ids.pop(self._hover_context_key(), None)

    def stop_all(self) -> None:
        """停止当前音效，并使已经排队的播放线程失效。"""
        with self._playback_lock:
            self._playback_serial += 1
            handle = self._active_handle
            self._active_handle = None
        self._stop_handle(handle)

    # ------------------------------------------------------------------
    # 内部播放逻辑
    # ------------------------------------------------------------------

    @staticmethod
    def _stop_handle(handle) -> None:
        if handle is None:
            return
        try:
            handle.stop()
        except Exception:
            pass

    def _play_async(self, wav_path: Path, *, channel: str = "operation", preview: bool = False) -> bool:
        """在 daemon 线程中播放音效，新的播放会打断旧的播放。"""
        if self._aud_device is None or not feedback_policy.allowed(channel, preview=preview):
            return False
        if channel == "operation" and not preview and not self._enabled:
            return False

        # The preference is a direct master-gain multiplier in the 0~5 range.
        # Keep the default value 1.0 at unity gain instead of applying a
        # second curve that would make the visible setting misleading.
        volume = max(0.0, min(5.0, float(self._volume)))
        if volume <= 0:
            return False
        device = self._aud_device

        # Invalidate and stop the previous handle before starting a new one.
        # The serial also covers the short window while the old thread is
        # still loading its sound file and has not created a handle yet.
        with self._playback_lock:
            self._playback_serial += 1
            serial = self._playback_serial
            previous_handle = self._active_handle
            self._active_handle = None
        self._stop_handle(previous_handle)

        def _run() -> None:
            handle = None
            try:
                sound = aud.Sound.file(str(wav_path))
                sound = aud.Sound.volume(sound, volume)
                with self._playback_lock:
                    if serial != self._playback_serial or not feedback_policy.allowed(channel, preview=preview):
                        return
                    handle = device.play(sound)
                    if serial != self._playback_serial:
                        stop_after_start = True
                    else:
                        stop_after_start = False
                        self._active_handle = handle
                if stop_after_start:
                    self._stop_handle(handle)
                    return

                # Keep the handle alive while it plays, but stop promptly if
                # another sound supersedes this serial.
                while handle.status:
                    with self._playback_lock:
                        current = (
                            serial == self._playback_serial
                            and self._active_handle is handle
                        )
                    if not current:
                        self._stop_handle(handle)
                        return
                    time.sleep(0.02)
            except Exception:
                pass
            finally:
                with self._playback_lock:
                    if self._active_handle is handle:
                        self._active_handle = None

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        return True


# ------------------------------------------------------------------
# 工具函数：获取可用主题列表(供 EnumProperty items 回调)
# ------------------------------------------------------------------


_sound_theme_items_cache: list[tuple[str, str, str]] = []


def get_sound_theme_items(sounds_root: Path = _SOUNDS_ROOT):
    """扫描 sounds_root 目录，返回 Blender EnumProperty items 格式的列表。

    从 library.json 读取显示名称，优先使用当前 Blender 语言对应的翻译。

    NOTE: 返回的列表缓存在模块级变量 ``_sound_theme_items_cache`` 中，
    防止 Python GC 回收临时字符串导致 Blender EnumProperty 动态回调显示乱码。
    """
    global _sound_theme_items_cache

    items: list[tuple[str, str, str]] = [("none", "Off (No sound pack)", "Disable all sound effects")]
    if not sounds_root.exists():
        _sound_theme_items_cache = items
        return _sound_theme_items_cache

    lang_key = get_voice_locale()

    for d in sorted(sounds_root.iterdir()):
        if d.is_dir():
            theme = SoundTheme.from_dir(d)
            label = theme.get_display_name(lang_key)
            valid_mark = "" if theme.is_valid() else " (missing files)"
            desc = theme.metadata.get("short_description", {})
            short_desc = desc.get(lang_key, desc.get("en", "")) if isinstance(desc, dict) else str(desc)
            items.append((d.name, label + valid_mark, short_desc or f"Sound theme: {d.name}"))

    _sound_theme_items_cache = items
    return _sound_theme_items_cache


def init_sound_manager():
    try:
        from ...utils import get_pref

        sm = SoundManager.get_instance()
        preferences = get_pref()
        sm.load_theme(preferences.sound_theme)
        sm.set_volume(preferences.sound_volume)
        sm.set_enabled(preferences.sound_enabled)
        feedback_policy.configure(preferences)
        theme_name = sm._theme.name if sm._theme else "None"
        print(f"SoundManager initialized: {theme_name}, volume: {sm._volume}")
        return
    except Exception:
        traceback.print_exc()
    return 1


def register():
    bpy.app.timers.register(init_sound_manager, first_interval=1.0, persistent=True)


def unregister():
    if bpy.app.timers.is_registered(init_sound_manager):
        bpy.app.timers.unregister(init_sound_manager)
    SoundManager.reset()
