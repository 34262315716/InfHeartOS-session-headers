from __future__ import annotations

import time
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import bpy
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import effects_policy
from .texture import TexturePool
from .video_preview import _Playback, _create_frame_texture, _release_texture
from .video_playback_clock import VideoPlaybackClock
from .scene_video_state import (
    BoardVideoState, FrameSelection, MAX_CACHED_BOARDS, SEEK_INTERVAL, DECODER_IDLE_GRACE, FRAME_CACHE_BYTES,
    POSITION_PROP, PAUSED_PROP, MUTED_PROP, SOURCE_PROP, HOVER_PREVIEW_DELAY, finite_position,
)
from ..video_decoder import FFmpegDecoder
from ...logger import logger
from ...utils.canvas_type import find_video_path, is_video_canvas_object

# hover 射线检测节流间隔 (秒)
HOVER_CHECK_INTERVAL = 0.1


class _TrackedDecoder:
    def __init__(self, player, state, decoder):
        self.player, self.state, self.decoder = player, state, decoder

    def decode_next_frame(self):
        if self.state.replay:
            return self.state.replay.popleft()
        frame = self.decoder.decode_next_frame()
        if frame is not None:
            if self.state.history and frame.frame_index != self.state.history[-1].frame_index + 1:
                self.state.history.clear()
            self.state.history.append(self.player._compact_frame(frame))
        return frame

    @property
    def eof(self):
        return not self.state.replay and self.decoder.eof


class ScenePlaneVideoPlayer:
    """把视频帧作为 POST_VIEW 贴图四边形绘制在场景视频平面对象上 (3D 空间中的屏幕)。

    未选中画板使用悬停预览，选中画板由显式播放控制；
    两种意图共享帧位置，但不共享暂停锁或鼠标所有权。
    """

    _instance: "ScenePlaneVideoPlayer | None" = None
    _refcount = 0

    @classmethod
    def has_audible_playback(cls) -> bool:
        player = cls._instance
        if player is None or player._closed or player._audio_obj is None:
            return False
        playback = player._playbacks.get(player._audio_obj)
        return playback is not None and playback.audio_handle is not None

    @classmethod
    def acquire(cls) -> "ScenePlaneVideoPlayer":
        """引用计数单例: 多个 Studio 实例共享一个 draw handler, 避免重复绘制/解码"""
        if cls._instance is None:
            cls._instance = cls()
        cls._refcount += 1
        return cls._instance

    @classmethod
    def release(cls) -> None:
        cls._refcount = max(0, cls._refcount - 1)
        if cls._refcount == 0 and cls._instance is not None:
            cls._instance._shutdown()
            cls._instance = None

    def __init__(self) -> None:
        # obj_name -> 播放状态
        self._playbacks: dict[str, _Playback] = {}
        self._clocks: dict[str, VideoPlaybackClock] = {}
        self._displayed_frames: dict[str, tuple[str, int]] = {}
        self._states: dict[int, BoardVideoState] = {}
        self._source_checks = {}
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="SceneVideo")
        self._closed = False
        self._controls_hover = None
        self._active_key = None
        self._scene_key = None
        self._focus_suspended = False
        self._failed_paths: set[str] = set()
        self._hovered_obj: str | None = None
        self._hover_owner = None
        self._pending_hover = None
        self._audio_obj: str | None = None
        self._audio_device = None
        self._last_hover_check = 0.0
        self._shader = self._create_shader()
        self._handler = bpy.types.SpaceView3D.draw_handler_add(self._draw, (), "WINDOW", "POST_VIEW")
        self._lifecycle_handlers = []
        self._install_lifecycle_handlers()

    def _install_lifecycle_handlers(self):
        def save(*_args):
            self._persist_all()
        def reset(*_args):
            self._reset_states()
        for name, callback in (("save_pre", save), ("load_pre", reset), ("undo_pre", reset), ("redo_pre", reset)):
            callback = bpy.app.handlers.persistent(callback)
            collection = getattr(bpy.app.handlers, name)
            collection.append(callback)
            self._lifecycle_handlers.append((collection, callback))

    def _source_signature(self, path):
        now = time.monotonic()
        cached = self._source_checks.get(path)
        if cached is not None and now - cached[0] < 1.0:
            return cached[1]
        try:
            stat = os.stat(path)
            signature = f"{path}|{stat.st_size}|{stat.st_mtime_ns}"
        except OSError:
            signature = path + "|missing"
        self._source_checks[path] = (now, signature)
        return signature

    def _state(self, obj):
        if obj is None or not is_video_canvas_object(obj):
            return None
        path = find_video_path(obj)
        if not path:
            return None
        path = bpy.path.abspath(path)
        key = obj.as_pointer()
        signature = self._source_signature(path)
        state = self._states.get(key)
        if state is not None and (state.path != path or state.source != signature):
            self._dispose_state(state)
            state = None
        if state is None:
            same_source = obj.get(SOURCE_PROP, signature) == signature
            state = BoardVideoState(
                key, obj.name, path, signature,
                position=finite_position(obj.get(POSITION_PROP, 0.0)) if same_source else 0.0,
                # Persist positions, never restore an autoplay intention.
                manual_paused=True,
                muted=bool(obj.get(MUTED_PROP, False)),
                duration=finite_position(obj.get("bas_video_duration", 0.0)),
                fps=float(obj.get("bas_video_fps", 24.0)) or 24.0,
            )
            self._states[key] = state
        elif state.name != obj.name:
            if state.name in self._playbacks:
                self._playbacks[obj.name] = self._playbacks.pop(state.name)
                self._clocks[obj.name] = self._clocks.pop(state.name)
            state.name = obj.name
        state.last_used = time.monotonic()
        self._evict_states(state.key)
        return state

    def _object(self, state):
        obj = bpy.data.objects.get(state.name)
        if obj is not None and obj.as_pointer() == state.key:
            return obj
        for obj in bpy.data.objects:
            if obj.as_pointer() == state.key:
                state.name = obj.name
                return obj
        return None

    def _persist(self, state):
        obj = self._object(state)
        if obj is None:
            return
        position, paused, source = state.saved_values()
        try:
            for key, value in ((POSITION_PROP, position), (PAUSED_PROP, paused), (SOURCE_PROP, source),
                               (MUTED_PROP, state.muted)):
                if obj.get(key) != value:
                    obj[key] = value
        except (ReferenceError, RuntimeError, TypeError):
            return
        if not state.loading:
            state.persist_requested = False

    def _persist_all(self):
        for state in tuple(self._states.values()):
            self._persist(state)

    def state_for(self, obj):
        state = self._state(obj)
        if state is None:
            return dict(position=0.0, duration=0.0, fps=24.0, paused=True, playing=False, loading=False, previewing=False)
        self._ensure_state_open(state)
        return dict(position=state.position, duration=state.duration, fps=state.fps,
                    paused=not state.wants_playback, playing=state.playing, loading=state.loading,
                    play_requested=state.manual_playing, muted=state.muted, ended=state.ended,
                    previewing=state.preview_origin is not None, error=state.error,
                    requested_position=state.pending[0] if state.pending else state.position)

    def set_controls_hover(self, context, obj, hovered):
        owner = self._viewport_key(context)
        if hovered and obj is not None:
            self._controls_hover = (owner, obj.as_pointer(), time.monotonic())
            self._hover_owner = owner
            self._pending_hover = None
            self._hovered_obj = None
        elif self._controls_hover is not None and self._controls_hover[0] == owner:
            self._controls_hover = None
            self._hovered_obj = None
            self._last_hover_check = -1e30

    def _controls_own_hover(self, context):
        value = self._controls_hover
        return value is not None and value[0] == self._viewport_key(context) and time.monotonic() - value[2] < 0.35

    def toggle_play(self, obj):
        state = self._state(obj)
        if state is None:
            return
        if state.manual_playing:
            self._pause(state)
            return
        for other in self._states.values():
            if other is not state and other.wants_playback:
                self._pause(other)
        state.preview_origin = None
        state.error = ""
        self._failed_paths.discard(state.path)
        state.selected = True
        state.manual_paused = False
        state.manual_playing = True
        state.hover_preview = False
        state.persist_requested = True
        self._focus_suspended = False
        if state.ended:
            state.request(0.0)
            state.ended = False
        self._resume(state)
        self._persist(state)

    def toggle_mute(self, obj):
        state = self._state(obj)
        if state is not None:
            state.muted = not state.muted
            self._sync_audio()
            self._persist(state)

    def _pause(self, state, *, freeze=False):
        state.manual_playing = state.hover_preview = False
        state.manual_paused = True
        state.hover_reentry_required = state.hovered
        state.idle_since = time.monotonic()
        if freeze:
            state.preview_origin = None
            state.pending = state.selecting = None
            state.last_request = None
            state.generation += 1
        self._silence(state)
        self._persist(state)

    def observe_event(self, event):
        if event.type == "WINDOW_DEACTIVATE":
            self._focus_suspended = True
            for state in tuple(self._states.values()):
                self._pause(state, freeze=True)
                self._detach_decoder(state)
            self._hovered_obj = self._pending_hover = self._controls_hover = None
        elif event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "LEFTMOUSE"}:
            self._focus_suspended = False

    def leave_space(self, context):
        """Freeze this window's videos without discarding other spaces' frames."""
        owner = self._viewport_key(context)
        if self._hover_owner is not None and self._hover_owner[0] != owner[0]:
            return
        for state in tuple(self._states.values()):
            obj = self._object(state)
            if obj is not None and obj.name in context.scene.objects:
                self._pause(state, freeze=True)
                state.hovered = False
                state.hover_since = None
        self._hovered_obj = self._controls_hover = self._pending_hover = None
        self._active_key = None
        self._scene_key = None
        # Keep a specific owner: clearing it lets an unrelated window's next
        # draw silently take over playback and selection synchronization.
        self._hover_owner = owner
        self._last_hover_check = -1e30

    def sync_selection(self, context):
        """Selection transitions freeze the visible frame independently of HUD hover."""
        if self._hover_owner is not None and self._viewport_key(context) != self._hover_owner:
            return
        scene = context.scene
        scene_key = scene.as_pointer() if hasattr(scene, "as_pointer") else id(scene)
        if self._scene_key is not None and scene_key != self._scene_key:
            # Spaces retain their displayed frames and bounded decoder cache.
            # A pointer moving between windows must not dispose every video.
            for state in tuple(self._states.values()):
                obj = self._object(state)
                if obj is not None and obj.name not in scene.objects:
                    self._pause(state, freeze=True)
                    state.selected = state.hovered = False
                    state.hover_since = None
            self._active_key = None
        self._scene_key = scene_key
        active = getattr(context, "object", None)
        if (getattr(context, "mode", "OBJECT") != "OBJECT" or active is None
                or not active.select_get() or not is_video_canvas_object(active)):
            active = None
        active_key = active.as_pointer() if active is not None else None
        if active is not None:
            self._state(active)
        for state in tuple(self._states.values()):
            obj = self._object(state)
            if obj is not None and obj.name not in scene.objects:
                continue
            selected = obj is not None and bool(obj.select_get())
            changed = state.selected != selected
            changed_active = self._active_key != active_key and state.key in {self._active_key, active_key}
            if changed or changed_active:
                self._pause(state, freeze=True)
            state.selected = selected
        self._active_key = active_key

    def hover_status(self, context):
        obj = context.scene.objects.get(self._hovered_obj) if self._hovered_obj else None
        if obj is None or obj.select_get() or not obj.visible_get():
            return None
        state = self._states.get(obj.as_pointer())
        if state is None or state.hover_since is None or time.monotonic() - state.hover_since < HOVER_PREVIEW_DELAY:
            return None
        if any(other.manual_playing for other in self._states.values() if other is not state):
            return obj, "Another video is playing", ""
        if state.error:
            return obj, "Video unavailable; select to retry", state.error
        if state.loading:
            return obj, "Loading video...", ""
        if state.playing:
            return obj, "Previewing (muted)" if state.muted else "Previewing", ""
        return None

    def seek(self, obj, seconds, commit=True):
        if not commit:
            return self.preview_seek(obj, seconds)
        state = self._state(obj)
        if state is not None:
            state.commit(seconds)
            state.hover_reentry_required = state.hovered
            state.idle_since = time.monotonic()
            self._silence(state)
            self._ensure_state_open(state)
            self._persist(state)

    def preview_seek(self, obj, seconds):
        state = self._state(obj)
        if state is not None:
            state.preview(seconds)
            self._silence(state)
            self._ensure_state_open(state)

    def end_preview(self, obj):
        state = self._state(obj)
        if state is not None and state.restore_preview():
            self._ensure_state_open(state)

    def rewind(self, obj):
        self.seek(obj, 0.0, commit=True)

    def step_frame(self, obj, direction):
        state = self._state(obj)
        if state is None or direction == 0 or state.loading:
            return
        state.preview_origin = None
        state.manual_paused = True
        state.manual_playing = state.hover_preview = False
        state.ended = False
        state.persist_requested = True
        direction = -1 if direction < 0 else 1
        neighbor = state.neighbor(direction)
        playback = self._playbacks.get(state.name)
        if neighbor is not None and playback is not None:
            self._silence(state)
            state.last_request = None
            self._show_frame(state, playback, neighbor)
            return
        if direction > 0 and playback is not None and playback.decoder is not None and state.history and abs(state.history[-1].pts - state.position) < 1e-8:
            # The decoder cursor is immediately after this displayed frame.
            # Read its true next PTS instead of seeking back through a long GOP.
            state.selecting = FrameSelection(state.position, direction)
            self._clocks[state.name].reset()
            self._silence(state)
            return
        state.request(state.position, direction)
        self._silence(state)
        self._ensure_state_open(state)

    def capture_displayed_frame(self, obj):
        state = self._state(obj)
        if state is None:
            return None
        # Capture exactly what the user can see, cancelling a late scrub result.
        self._pause(state, freeze=True)
        if state.frame is None:
            self._ensure_state_open(state)
        return state.frame

    def displayed_frame_time(self, key, path):
        for state in self._states.values():
            if state.name == key and state.path == path:
                return float(state.frame.pts) if state.frame is not None else state.position
        obj = bpy.data.objects.get(key)
        if obj is not None and bpy.path.abspath(find_video_path(obj) or "") == path:
            return self.state_for(obj)["position"]
        return None

    # ------------------------------------------------------------------ hover
    def update_hover(self, context: bpy.types.Context, event: bpy.types.Event, ui_blocked: bool) -> None:
        """由 modal 调用; ui_blocked 为 True 表示鼠标在 HUD 面板上, 不做场景检测"""
        self.observe_event(event)
        if event.type not in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            return
        self._hover_owner = self._viewport_key(context)
        if self._controls_own_hover(context):
            return
        self._pending_hover = (self._hover_owner,
                               (event.mouse_region_x, event.mouse_region_y), bool(ui_blocked))
        self._refresh_scene_hover(context)

    def _refresh_scene_hover(self, context):
        sample = self._pending_hover
        if sample is None or sample[0] != self._viewport_key(context) or self._controls_own_hover(context):
            return
        _owner, coord, ui_blocked = sample
        region = context.region
        rv3d = context.region_data
        shading = getattr(context.space_data, "shading", None)
        if ui_blocked or region is None or rv3d is None or shading is None:
            self._pending_hover = None
            self._hovered_obj = None
            return
        if not (0 <= coord[0] < region.width and 0 <= coord[1] < region.height):
            self._pending_hover = None
            self._hovered_obj = None
            return
        now = time.monotonic()
        if now - self._last_hover_check < HOVER_CHECK_INTERVAL:
            # Retain the final coordinates for draw: the pointer may stop before
            # another event arrives, including just after leaving the controls.
            return
        self._pending_hover = None
        self._last_hover_check = now

        from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d

        origin = region_2d_to_origin_3d(region, rv3d, coord)
        direction = region_2d_to_vector_3d(region, rv3d, coord)
        try:
            result, _loc, _normal, _idx, obj, _mx = context.scene.ray_cast(
                context.view_layer.depsgraph, origin, direction
            )
        except Exception:
            self._hovered_obj = None
            return
        if not result or obj is None or not is_video_canvas_object(obj) or find_video_path(obj) is None:
            self._hovered_obj = None
            return
        self._hovered_obj = obj.name

    # ------------------------------------------------------------------- draw
    def _draw(self) -> None:
        context = bpy.context
        space = context.space_data
        if space is None or space.type != "VIEW_3D":
            return
        try:
            self._draw_ex(context, space)
        except Exception:
            logger.exception("ScenePlaneVideoPlayer draw failed")

    def _draw_ex(self, context: bpy.types.Context, space: bpy.types.Space) -> None:
        owns_playback = self._hover_owner is None or self._viewport_key(context) == self._hover_owner
        if owns_playback:
            self.sync_selection(context)
            self._refresh_scene_hover(context)
            active = self._collect_active_planes(context, space)
            for obj, _path in active:
                state = self._state(obj)
            self._prune_playbacks(active)
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.depth_mask_set(False)
        try:
            for state in tuple(self._states.values()):
                obj = self._object(state)
                if obj is None or not is_video_canvas_object(obj):
                    self._dispose_state(state)
                    continue
                if owns_playback:
                    if obj.name not in context.scene.objects or not obj.visible_get():
                        self._pause(state, freeze=True)
                        self._detach_decoder(state)
                        continue
                    self._poll_open(state)
                playback = self._playbacks.get(state.name)
                if playback is None:
                    continue
                if owns_playback and playback.decoder is not None:
                    self._advance_frame(state.name, playback)
                    if not state.wants_playback and not state.loading and state.idle_since and time.monotonic() - state.idle_since > DECODER_IDLE_GRACE:
                        self._detach_decoder(state)
                tex = TexturePool.get_tex(playback.tex_id) if playback.tex_id else None
                if tex is not None and obj.name in context.scene.objects and obj.visible_get():
                    self._draw_plane_quad(obj, tex)
        finally:
            gpu.state.depth_test_set("NONE")
            gpu.state.blend_set("NONE")
        if owns_playback:
            self._trim_frame_cache()
            self._sync_audio()

    @staticmethod
    def _viewport_key(context):
        return tuple(value.as_pointer() if value is not None else 0
                     for value in (context.window, context.area, context.region))

    def _collect_active_planes(self, context, space) -> list[tuple[bpy.types.Object, str]]:
        if self._hovered_obj is None:
            return []
        obj = context.scene.objects.get(self._hovered_obj)
        path = find_video_path(obj)
        if obj is None or not is_video_canvas_object(obj) or path is None or not obj.visible_get():
            return []
        return [(obj, path)]

    # --------------------------------------------------------------- playback
    def _ensure_playback(self, key: str, path: str) -> _Playback | None:
        state = next((value for value in self._states.values() if value.name == key and value.path == path), None)
        if state is not None:
            self._ensure_state_open(state)
            self._poll_open(state)
        return self._playbacks.get(key)

    @staticmethod
    def _open_decoder(path, binary):
        decoder = FFmpegDecoder(blender_path=binary, queue_size=3, compute_float=True)
        try:
            info = decoder.open(path, max_dimension=1920)
        except Exception:
            decoder.close()
            raise
        return decoder, info

    def _ensure_state_open(self, state):
        playback = self._playbacks.get(state.name)
        if self._closed or state.error or state.opening is not None or (playback is not None and playback.decoder is not None):
            return
        if state.frame is not None and state.pending is None and not state.wants_playback:
            return
        state.opening_generation = state.generation
        state.opening = self._executor.submit(self._open_decoder, state.path, bpy.app.binary_path)

    def _poll_open(self, state):
        future = state.opening
        if future is None or not future.done():
            return
        state.opening = None
        try:
            decoder, info = future.result()
        except Exception as exc:
            state.error = str(exc)
            state.pending = state.selecting = None
            self._pause(state)
            self._failed_paths.add(state.path)
            logger.warning("Cannot open video board: %s", exc)
            return
        # A newly opened decoder starts at the file beginning. Cached frames
        # belong to the previous decoder and cannot describe its read cursor.
        state.history.clear()
        state.replay.clear()
        playback = self._playbacks.get(state.name)
        if playback is None:
            playback = _Playback(path=state.path, decoder=decoder, tex_key=f"scene_video:{state.key}", fps=info.fps or 24.0)
            self._playbacks[state.name] = playback
        else:
            playback.decoder = decoder
            playback.fps = info.fps or 24.0
        state.duration, state.fps = info.duration, playback.fps
        self._clocks[state.name] = VideoPlaybackClock(playback.fps)
        if (state.opening_generation != state.generation and state.frame is not None
                and state.pending is None and not state.wants_playback):
            self._detach_decoder(state)
            return
        if state.pending is None:
            state.pending = (finite_position(state.position, state.duration), 0)

    def _silence(self, state):
        playback = self._playbacks.get(state.name)
        if playback is not None:
            self._stop_audio(playback)
        if self._audio_obj == state.name:
            self._audio_obj = None
        state.was_playing = False

    def _resume(self, state):
        playback = self._playbacks.get(state.name)
        if playback is None or playback.decoder is None:
            if state.pending is None:
                state.pending = (state.position, 0)
            self._ensure_state_open(state)
        elif state.frame is not None and not state.loading:
            clock = self._clocks[state.name]
            state.replay.clear()
            state.replay.extend(frame for frame in state.history if frame.pts > state.position + 1e-8)
            clock.start_at(state.frame, time.monotonic())
            state.was_playing = True

    @staticmethod
    def _compact_frame(frame):
        return frame._replace(float_data=np.empty(0, dtype=np.float32))

    def _show_frame(self, state, playback, frame):
        old_tex_id = playback.tex_id
        playback.tex_id = _create_frame_texture(playback.tex_key, frame)
        if old_tex_id is not None:
            TexturePool.pop_tex(old_tex_id)
        state.frame = self._compact_frame(frame)
        state.position = max(0.0, float(frame.pts))
        self._displayed_frames[state.name] = (state.path, max(0, round(frame.pts * state.fps)))
        if state.persist_requested and state.preview_origin is None:
            self._persist(state)

    def _advance_frame(self, key: str, playback: _Playback) -> None:
        """按单调基准匹配 PTS，保留未来帧并跳过过期帧。"""
        state = next((value for value in self._states.values() if value.name == key), None)
        if state is None or playback.decoder is None:
            return
        if getattr(playback.decoder, "error", ""):
            state.error = playback.decoder.error
            state.pending = state.selecting = None
            self._pause(state)
            self._failed_paths.add(playback.path)
            self._detach_decoder(state)
            return
        now = time.monotonic()
        clock = self._clocks[key]
        if state.pending is not None and now - state.last_seek_at >= SEEK_INTERVAL:
            target, direction = state.pending
            state.pending = None
            last_read = state.history[-1] if state.history else None
            keep_decoding = (direction == 0 and last_read is not None
                             and 0 <= target - last_read.pts <= 2.0)
            state.selecting = FrameSelection(target, direction, previous=last_read if keep_decoding else None)
            state.last_seek_at = now
            # Backward stepping seeks just before the current PTS so even a
            # keyframe is reached from its preceding GOP.
            if not keep_decoding:
                state.history.clear()
                state.replay.clear()
                playback.decoder.seek(max(0.0, target - 1e-5) if direction < 0 else target,
                                      discard_preroll=True)
            clock.reset()
            self._silence(state)
        if state.pending is not None:
            return
        if state.selecting is not None:
            selector = state.selecting
            tracked = _TrackedDecoder(self, state, playback.decoder)
            selected = None
            for _ in range(64):
                frame = tracked.decode_next_frame()
                if frame is None:
                    if playback.decoder.eof:
                        selected = selector.finish()
                    break
                selected = selector.feed(frame)
                if selector.done:
                    break
            if selector.done:
                state.selecting = None
                selected = selected or state.frame
                if selected is not None:
                    self._show_frame(state, playback, selected)
                    clock.start_at(selected, now, selector.future)
                state.was_playing = state.playing
                if not state.wants_playback and not state.hovered and not state.selected:
                    self._detach_decoder(state)
            return
        if not state.playing:
            return
        if not state.was_playing and state.frame is not None:
            clock.start_at(state.frame, now, clock._pending)
        state.was_playing = True
        frame = clock.advance(_TrackedDecoder(self, state, playback.decoder), now)
        if frame is not None:
            state.last_request = None
            self._show_frame(state, playback, frame)
        if clock.loop_due(playback.decoder, now):
            if state.manual_playing:
                state.ended = True
                self._pause(state)
            else:
                state.pending = (0.0, 0)
                self._silence(state)

    def _prune_playbacks(self, active: list[tuple[bpy.types.Object, str]]) -> None:
        active_keys = {obj.name for obj, _ in active}
        now = time.monotonic()
        manual = next((state for state in self._states.values() if state.manual_playing), None)
        for state in tuple(self._states.values()):
            was_hovered = state.hovered
            state.hovered = state.name in active_keys
            if was_hovered and not state.hovered:
                state.hover_since = None
                state.hover_reentry_required = False
                if state.hover_preview:
                    state.hover_preview = False
                    state.idle_since = now
                    self._persist(state)
                    self._silence(state)
            elif not was_hovered and state.hovered:
                state.hover_since = now
            eligible = (state.hovered and not state.selected and not state.hover_reentry_required
                        and not self._focus_suspended and manual is None and not state.error
                        and state.hover_since is not None and now - state.hover_since >= HOVER_PREVIEW_DELAY)
            if eligible and not state.hover_preview:
                state.hover_preview = True
                state.ended = False
                state.idle_since = 0.0
                self._resume(state)
            elif state.hover_preview and not eligible:
                state.hover_preview = False
                state.idle_since = now
                self._persist(state)
                self._silence(state)
        # One recent board may keep its codec warm; rapidly traversing many
        # boards must not accumulate full decoder queues during the grace.
        idle = [state for state in self._states.values() if not state.wants_playback and not state.loading
                and state.name in self._playbacks and self._playbacks[state.name].decoder is not None]
        for state in sorted(idle, key=lambda value: value.idle_since, reverse=True)[1:]:
            self._detach_decoder(state)

    def _trim_frame_cache(self):
        def memory_bytes():
            arrays = {id(frame.data): frame.data for state in self._states.values()
                      for frame in (*state.history, state.frame) if frame is not None}
            return sum(value.nbytes for value in arrays.values())
        for state in sorted(self._states.values(), key=lambda value: (value.wants_playback, value.last_used)):
            if memory_bytes() <= FRAME_CACHE_BYTES:
                break
            state.history.clear()

    def _detach_decoder(self, state):
        playback = self._playbacks.get(state.name)
        if playback is None or playback.decoder is None:
            return
        self._silence(state)
        decoder, playback.decoder = playback.decoder, None
        self._clocks[state.name].reset()
        state.replay.clear()
        self._executor.submit(decoder.close)

    def _dispose_state(self, state):
        self._states.pop(state.key, None)
        future, state.opening = state.opening, None
        if future is not None:
            def close_result(done):
                if not done.cancelled():
                    try:
                        decoder, _info = done.result()
                        try:
                            self._executor.submit(decoder.close)
                        except RuntimeError:
                            threading.Thread(target=decoder.close, daemon=True, name="SceneVideo-close").start()
                    except Exception:
                        pass
            if not future.cancel():
                future.add_done_callback(close_result)
        self._close_playback(state.name)
        self._displayed_frames.pop(state.name, None)
        self._failed_paths.discard(state.path)
        self._source_checks.pop(state.path, None)
        state.frame = None
        state.history.clear()
        state.replay.clear()

    def _evict_states(self, keep):
        while len(self._states) > MAX_CACHED_BOARDS:
            candidates = [state for state in self._states.values() if state.key != keep]
            if not candidates:
                break
            oldest = min(candidates, key=lambda state: (state.wants_playback, state.last_used))
            self._persist(oldest)
            self._dispose_state(oldest)

    def _reset_states(self):
        for state in tuple(self._states.values()):
            self._dispose_state(state)
        self._hovered_obj = self._controls_hover = self._hover_owner = None
        self._pending_hover = None
        self._active_key = None
        self._scene_key = None
        self._failed_paths.clear()
        self._source_checks.clear()

    def _close_playback(self, key: str) -> None:
        playback = self._playbacks.pop(key, None)
        self._clocks.pop(key, None)
        if playback is None:
            return
        if key == self._audio_obj:
            self._audio_obj = None
        _release_texture(playback.tex_key, playback.tex_id)
        self._stop_audio(playback)
        if playback.decoder is not None:
            self._executor.submit(playback.decoder.close)

    def displayed_frame_index(self, key: str, path: str) -> int | None:
        """Keep the last displayed frame available after the pointer leaves a board."""
        value = self._displayed_frames.get(key)
        return value[1] if value is not None and value[0] == path else None

    # ------------------------------------------------------------------- quad
    def _draw_plane_quad(self, obj: bpy.types.Object, tex: gpu.types.GPUTexture) -> None:
        mesh = obj.data
        if not hasattr(mesh, "vertices") or len(mesh.vertices) < 4:
            return
        mw = obj.matrix_world
        world_verts = [mw @ mesh.vertices[i].co for i in range(4)]
        positions = [tuple(v) for v in self._offset_toward_camera(world_verts, obj)]
        # 解码帧缓冲第 0 行是视频顶部, 而平面 uv 原点在左下, 因此 v 轴翻转
        uvs = ((0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0))

        shader = self._shader
        shader.bind()
        shader.uniform_sampler("image", tex)
        batch = batch_for_shader(shader, "TRI_FAN", {"pos": positions, "uv": uvs})
        batch.draw(shader)

    @staticmethod
    def _offset_toward_camera(world_verts: list[Vector], obj: bpy.types.Object) -> list[Vector]:
        """把顶点朝相机方向拉近一个微小量, 避免与原平面 z-fighting。
        沿法线抬高在倾斜视角下深度差会被压缩到低于深度缓冲精度, 产生条带状穿插;
        朝相机偏移在任何倾角下深度差都稳定。
        """
        eps = max(obj.dimensions.length, 1e-3) * 0.005
        rv3d = bpy.context.region_data
        if rv3d is None:
            # 无视口信息时退化为法线偏移
            normal = (obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
            return [v + normal * eps for v in world_verts]
        view_inv = rv3d.view_matrix.inverted()
        if rv3d.is_perspective:
            cam = view_inv.translation
            return [v + (cam - v).normalized() * eps for v in world_verts]
        # 正交视图: 视线平行, 统一沿相机 +Z (指向观察者) 偏移
        toward_camera = view_inv.col[2].to_3d().normalized()
        return [v + toward_camera * eps for v in world_verts]

    @staticmethod
    def _create_shader() -> gpu.types.GPUShader:
        vert_out = gpu.types.GPUStageInterfaceInfo("bas_scene_video_iface")
        vert_out.smooth("VEC2", "uvInterp")

        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.sampler(0, "FLOAT_2D", "image")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "uv")
        info.vertex_out(vert_out)
        info.fragment_out(0, "VEC4", "FragColor")

        info.vertex_source("""
        void main() {
            uvInterp = uv;
            gl_Position = ModelViewProjectionMatrix * vec4(pos, 1.0);
        }
        """)
        # 视频像素是 sRGB 值, 视口期望线性颜色, 与 imgui 渲染器保持一致的转换
        info.fragment_source("""
        void main() {
            vec4 col = texture(image, uvInterp);
            FragColor = vec4(pow(col.rgb, vec3(2.2)), col.a);
        }
        """)
        return gpu.shader.create_from_info(info)

    # ------------------------------------------------------------------ audio
    def _get_audio_device(self):
        if self._audio_device is not None:
            return self._audio_device
        try:
            import aud

            self._audio_device = aud.Device()
        except Exception:
            self._audio_device = None
        return self._audio_device

    def _start_audio(self, path: str):
        device = self._get_audio_device()
        if device is None:
            return None
        try:
            import aud

            return device.play(aud.Sound.file(path))
        except Exception:
            return None

    def _stop_audio(self, playback: _Playback) -> None:
        handle = playback.audio_handle
        playback.audio_handle = None
        if handle is None:
            return
        try:
            handle.stop()
        except Exception:
            pass

    def _sync_audio(self) -> None:
        """首帧可见后启动音频，并将明显漂移校回同一播放基准。"""
        # Efficient mode silences every board, whatever its own mute says.
        target = None if effects_policy.media_muted() else next(
            (state.name for state in self._states.values()
             if state.wants_playback and not state.muted and state.name in self._playbacks), None)
        if target is not None:
            state = next((value for value in self._states.values() if value.name == target), None)
            clock = self._clocks[target]
            if state is None or not state.playing or not clock.started or self._playbacks[target].tex_id is None:
                target = None
        if target == self._audio_obj:
            if target is not None:
                self._sync_audio_position(self._playbacks[target], self._clocks[target])
            return
        if self._audio_obj is not None:
            playback = self._playbacks.get(self._audio_obj)
            if playback is not None:
                self._stop_audio(playback)
        self._audio_obj = target
        if target is not None:
            playback = self._playbacks[target]
            playback.audio_handle = self._start_audio(playback.path)
            self._sync_audio_position(playback, self._clocks[target], force=True)

    @staticmethod
    def _sync_audio_position(playback, clock, *, force=False):
        handle = playback.audio_handle
        if handle is None:
            return
        try:
            expected = clock.position(time.monotonic())
            if force or abs(float(handle.position) - expected) > 0.25:
                handle.position = expected
        except (AttributeError, TypeError, ValueError, RuntimeError):
            pass

    # --------------------------------------------------------------- shutdown
    def _shutdown(self) -> None:
        self._persist_all()
        self._closed = True
        for collection, callback in self._lifecycle_handlers:
            if callback in collection:
                collection.remove(callback)
        self._lifecycle_handlers.clear()
        if self._handler is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._handler, "WINDOW")
            self._handler = None
        self._reset_states()
        self._executor.shutdown(wait=False, cancel_futures=False)
        self._audio_device = None
