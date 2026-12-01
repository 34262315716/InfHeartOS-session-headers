"""视频序列编辑器(VSE)轨道操作的公共实现。

供历史面板右键菜单与 3D 视口画板右键菜单共用:
- 把视频文件作为 movie strip 加到当前场景序列
- 自动寻找空闲轨道, 避免与现有 strip 重叠
"""
from __future__ import annotations

from pathlib import Path

import bpy

from .. import logger


def iter_sequence_strips(seq_editor):
    strips = getattr(seq_editor, "strips_all", None)
    if strips is not None:
        return tuple(strips)
    sequences = getattr(seq_editor, "sequences_all", None)
    if sequences is not None:
        return tuple(sequences)
    return ()


def estimate_video_frame_end(video_path: str, scene: bpy.types.Scene, frame_start: int) -> int:
    try:
        from .mp4_info import get_mp4_info

        info = get_mp4_info(video_path)
        fps = scene.render.fps / max(scene.render.fps_base, 1e-6)
        duration_frames = max(1, round(info.duration * fps))
    except Exception:
        duration_frames = 1
    return frame_start + duration_frames


def _strip_overlaps(strip, frame_start: int, frame_end: int) -> bool:
    strip_start = int(getattr(strip, "frame_final_start", getattr(strip, "frame_start", 0)))
    strip_end = int(getattr(strip, "frame_final_end", strip_start + 1))
    return frame_start < strip_end and frame_end > strip_start


def find_free_sequence_channel(seq_editor, frame_start: int, frame_end: int) -> int:
    strips = iter_sequence_strips(seq_editor)
    max_channel = max((int(getattr(strip, "channel", 0)) for strip in strips), default=0)
    for channel in range(1, max(max_channel + 2, 128)):
        if all(
            int(getattr(strip, "channel", 0)) != channel or not _strip_overlaps(strip, frame_start, frame_end)
            for strip in strips
        ):
            return channel
    return max_channel + 1


def _get_sequence_collection(seq_editor):
    sequences = getattr(seq_editor, "sequences", None)
    if sequences is not None and hasattr(sequences, "new_movie"):
        return sequences
    strips = getattr(seq_editor, "strips", None)
    if strips is not None and hasattr(strips, "new_movie"):
        return strips
    return None


def add_video_to_sequencer_track(scene: bpy.types.Scene, video_path: str, frame_start: int | None = None):
    """把视频加到场景 VSE 空闲轨道并选中, 返回创建的 strip; 失败返回 None。"""
    seq_editor = scene.sequence_editor or scene.sequence_editor_create()
    sequences = _get_sequence_collection(seq_editor)
    if sequences is None:
        return None

    start = int(scene.frame_current) if frame_start is None else int(frame_start)
    frame_end = estimate_video_frame_end(video_path, scene, start)
    channel = find_free_sequence_channel(seq_editor, start, frame_end)
    path = Path(video_path)
    try:
        strip = sequences.new_movie(name=path.stem, filepath=str(path), channel=channel, frame_start=start)
    except TypeError:
        try:
            strip = sequences.new_movie(path.stem, str(path), channel, start)
        except Exception as exc:
            logger.error(f"添加视频到轨道失败: {exc}")
            return None
    except Exception as exc:
        logger.error(f"添加视频到轨道失败: {exc}")
        return None

    for existing in iter_sequence_strips(seq_editor):
        if hasattr(existing, "select"):
            existing.select = False
    if hasattr(strip, "select"):
        strip.select = True
    try:
        seq_editor.active_strip = strip
    except Exception:
        pass
    return strip
