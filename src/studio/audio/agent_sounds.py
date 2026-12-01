"""Agent 回合状态变化 → 提示音的接线层。

只对"用户注意力可能已经离开窗口、且需要他回来"的状态发声:

- 等待用户输入: 回合被 Question / Plan 持久暂停, 不介入就一直卡着
- 完成 / 失败 / 未完成: 长任务收尾, 需要用户回来查看结果

主动取消与插件退出 (cancelled / interrupted) 不发声: 前者是用户自己的操作,
后者发生在 Blender 退出或重启补状态时。这与视口通知的取舍一致, 见
src/notification/__init__.py 的 _SKIPPED_STATUSES。

监听器在 worker 线程被调用, 因此这里只碰 SoundManager (其播放走独立
daemon 线程, 不触及 bpy), 并自行吞掉异常 —— agent 运行时不为监听器兜底。
"""

from __future__ import annotations

import bpy
from types import ModuleType
from typing import TYPE_CHECKING

from .sound_manager import SoundManager
from ...logger import logger

if TYPE_CHECKING:
    from ..agent.runtime.service import RunFinishedEvent, RunWaitingEvent


# 音效资产尚未就位的 key 会被 play_message 静默跳过, 因此这里可以先占位:
# 把对应的 mp3 放进 assets/sounds/<theme>/audio/ 即自动生效。
_STATUS_SOUNDS = {
    "completed": "message_generatesuccess",
    "error": "message_generatefailed",
    "incomplete": "message_generatefailed",
}

# 占位: 各主题补入 Message_AgentWaiting.mp3 后生效。等待输入值得一个独立音效,
# 与"完成"共用会削弱信号 —— 它是唯一阻塞性的状态。
_WAITING_SOUND = "message_agentwaiting"


def _on_agent_run_finished(event: "RunFinishedEvent") -> None:
    try:
        sound = _STATUS_SOUNDS.get(event.status)
        if sound is None:
            return
        if event.job_id:
            return  # 角色任务按阶段拆成多个会话, 逐阶段发声会连环响
        # Narration uses the exact same activity identity. One terminal event
        # may have a task sound or a completion tone, never both.
        event_key = ("completion:agent:" + event.session_id + ":" + event.run_id
                     if event.run_id else "")
        SoundManager.get_instance().play_message(sound, event_key=event_key)
    except Exception:
        logger.exception("agent run finished sound failed")


def _on_agent_run_waiting(event: "RunWaitingEvent") -> None:
    try:
        if event.job_id:
            return
        SoundManager.get_instance().play_message(_WAITING_SOUND)
    except Exception:
        logger.exception("agent run waiting sound failed")


def _agent_service() -> ModuleType:
    # 函数内 import 用于避开加载顺序: studio 包按 audio → agent 的次序注册
    # 子模块, 顶层导入会在 audio 加载期间提前拉起整个 agent 包。
    from ..agent.runtime import service as agent_service

    return agent_service


def _attach_listeners() -> None:
    """在所有子模块注册完毕后挂接监听器 (一次性 timer 回调)。"""

    try:
        agent_service = _agent_service()
        if _on_agent_run_finished not in agent_service.run_finished_listeners:
            agent_service.run_finished_listeners.append(_on_agent_run_finished)
        if _on_agent_run_waiting not in agent_service.run_waiting_listeners:
            agent_service.run_waiting_listeners.append(_on_agent_run_waiting)
    except Exception:
        logger.exception("agent sound listeners attach failed")


def register() -> None:
    bpy.app.timers.register(_attach_listeners, first_interval=0.0)


def unregister() -> None:
    if bpy.app.timers.is_registered(_attach_listeners):
        bpy.app.timers.unregister(_attach_listeners)
    agent_service = _agent_service()
    if _on_agent_run_finished in agent_service.run_finished_listeners:
        agent_service.run_finished_listeners.remove(_on_agent_run_finished)
    if _on_agent_run_waiting in agent_service.run_waiting_listeners:
        agent_service.run_waiting_listeners.remove(_on_agent_run_waiting)
