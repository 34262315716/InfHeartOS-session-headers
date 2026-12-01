"""视口通知数据层: 线程安全的全局通知栈 (通用设施, 不绑定任何业务)。

任何子系统 (agent / 定时任务 / 生成任务 / 系统事件...) 都可以从任意线程
push; 绘制与交互只发生在主线程。通知常驻直到用户手动点击关闭 (macOS
通知中心风格), 仅在数量超出上限时淘汰最旧条目。锁定的通知不会被
关闭 / 全部清除 / 溢出淘汰。

带 ``key`` 的 push 是 upsert 语义: 已有同 key 的活动通知时原地更新内容
(保留位置 / 锁定状态), 适合长任务的进度与结果复用同一张卡片。
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field, replace

import bpy

from ..timer import Timer

SEVERITY_INFO = "info"
SEVERITY_SUCCESS = "success"
SEVERITY_WARNING = "warning"
SEVERITY_ERROR = "error"

PRESENTATION_STACK = "stack"
PRESENTATION_ACTIVITY = "activity"
PRESENTATION_EXTERNAL = "external"

_LOCAL_PRESENTATIONS = frozenset({PRESENTATION_STACK, PRESENTATION_ACTIVITY})

_SEVERITIES = frozenset(
    {SEVERITY_INFO, SEVERITY_SUCCESS, SEVERITY_WARNING, SEVERITY_ERROR}
)

# 关闭动画时长; draw 层依赖它把已关闭条目淡出后再真正移除。
DISMISS_SECONDS = 0.18

_MAX_STORED = 30
_MAX_TITLE_CHARS = 80
# 正文默认折叠为少量行, hover 展开可读到更多内容, 因此保留较长文本。
_MAX_BODY_CHARS = 600


def _compact_text(text: str, limit: int) -> str:
    compact = " ".join(str(text or "").split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


@dataclass
class Notification:
    title: str
    body: str
    severity: str = SEVERITY_INFO
    # 来源展示标签 (卡片 meta 行的小字, 如 "Agent" / "定时消息" / "生成任务")
    source: str = ""
    # upsert 键: 同 key 的活动通知会被原地更新而不是新增卡片
    key: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: float = field(default_factory=time.time)
    dismissed_at: float | None = None
    locked: bool = False
    # Keep routing fields last for compatibility with positional callers.
    presentation: str = PRESENTATION_STACK
    target_id: str = ""

    @property
    def is_dismissing(self) -> bool:
        return self.dismissed_at is not None

    @property
    def revision(self) -> str:
        """The exact displayed content used to acknowledge a viewed notice."""
        return str((self.title, self.body, self.severity))


def _tag_redraw_all_view3d() -> None:
    window_manager = bpy.context.window_manager
    if window_manager is None:
        return
    for window in window_manager.windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


class NotificationCenter:
    """类级单例 (与 Timer 相同的组织方式)。"""

    _lock = threading.Lock()
    _items: list[Notification] = []

    @classmethod
    def push(
        cls,
        title: str,
        body: str,
        *,
        severity: str = SEVERITY_INFO,
        source: str = "",
        key: str = "",
        presentation: str = PRESENTATION_STACK,
        target_id: str = "",
    ) -> str:
        if presentation not in _LOCAL_PRESENTATIONS:
            raise ValueError(f"Unknown local notification presentation: {presentation}")
        title = _compact_text(title, _MAX_TITLE_CHARS)
        body = _compact_text(body, _MAX_BODY_CHARS)
        severity = severity if severity in _SEVERITIES else SEVERITY_INFO
        source = _compact_text(source, 24)
        target_id = str(target_id or "").strip()
        pushed_id = ""
        with cls._lock:
            if key:
                for existing in cls._items:
                    if (
                        existing.key == key
                        and existing.presentation == presentation
                        and existing.target_id == target_id
                        and existing.dismissed_at is None
                    ):
                        existing.title = title
                        existing.body = body
                        existing.severity = severity
                        existing.source = source
                        pushed_id = existing.id
                        break
            if not pushed_id:
                item = Notification(
                    title=title,
                    body=body,
                    severity=severity,
                    source=source,
                    key=key,
                    presentation=presentation,
                    target_id=target_id,
                )
                cls._items.append(item)
                pushed_id = item.id
                overflow = len(cls._items) - _MAX_STORED
                if overflow > 0:
                    # 只淘汰未锁定的旧条目; 全部锁定时允许暂时超出上限。
                    kept: list[Notification] = []
                    for existing in cls._items:
                        if (
                            overflow > 0
                            and not existing.locked
                            and existing is not item
                        ):
                            overflow -= 1
                            continue
                        kept.append(existing)
                    cls._items = kept
        cls.request_redraw()
        return pushed_id

    @classmethod
    def dismiss(cls, notification_id: str, *, expected_revision: str | None = None) -> bool:
        """关闭一条通知; 锁定或版本已变化时拒绝关闭, 返回是否实际关闭。"""
        now = time.time()
        dismissed = False
        with cls._lock:
            for item in cls._items:
                if (
                    item.id == notification_id
                    and item.dismissed_at is None
                    and not item.locked
                    and (expected_revision is None or item.revision == expected_revision)
                ):
                    item.dismissed_at = now
                    dismissed = True
                    break
        cls.request_redraw()
        return dismissed

    @classmethod
    def toggle_locked(cls, notification_id: str) -> bool | None:
        """切换锁定状态; 返回新状态, 通知不存在或已在关闭中返回 None。"""
        new_state: bool | None = None
        with cls._lock:
            for item in cls._items:
                if item.id == notification_id and item.dismissed_at is None:
                    item.locked = not item.locked
                    new_state = item.locked
                    break
        cls.request_redraw()
        return new_state

    @classmethod
    def clear_all(cls, *, presentation: str | None = None) -> None:
        """清除指定展示通道的未锁定通知; 省略通道时保持旧的全部清除语义。"""
        now = time.time()
        with cls._lock:
            for item in cls._items:
                if (
                    item.dismissed_at is None
                    and not item.locked
                    and (presentation is None or item.presentation == presentation)
                ):
                    item.dismissed_at = now
        cls.request_redraw()

    @classmethod
    def snapshot(cls, now: float) -> list[Notification]:
        """返回存活条目的独立快照, 并顺带移除淡出完成的条目。"""
        with cls._lock:
            cls._items = [
                item
                for item in cls._items
                if item.dismissed_at is None
                or now - item.dismissed_at < DISMISS_SECONDS
            ]
            # Worker upserts must not alter a frame or popup's already-read
            # content after the snapshot lock has been released.
            return [replace(item) for item in cls._items]

    @classmethod
    def has_any(cls) -> bool:
        with cls._lock:
            return bool(cls._items)

    @classmethod
    def reset(cls) -> None:
        """硬清空 (含锁定条目), 仅用于插件卸载; 用户操作走 clear_all。"""
        with cls._lock:
            cls._items.clear()

    @classmethod
    def request_redraw(cls) -> None:
        if threading.current_thread() is threading.main_thread():
            _tag_redraw_all_view3d()
            return
        Timer.put(_tag_redraw_all_view3d)
