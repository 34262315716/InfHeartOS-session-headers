"""
FFmpeg 视频解码器 - 基于 ctypes 的跨平台实现

通过 Blender 自带的 FFmpeg 库实现视频解码，无需额外安装依赖。
解码输出 RGBA numpy 数组，可直接用于 GPU 纹理创建。

特性:
- 后台线程预解码，不阻塞主线程
- 帧队列缓冲，平滑播放
- 所有结构体字段访问均通过 ctypes Structure 定义
"""

import ctypes
import numpy as np
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, NamedTuple

from .ffmpeg_defs import (
    AVFormatContext,
    AVPacket,
    AVCodec,
    AVCodecContext,
    AVCodecParameters,
    AVFrame,
    SwsContext,
    AVRational,
    AVMEDIA_TYPE_VIDEO,
    AV_PIX_FMT_NONE,
    AVSEEK_FLAG_BACKWARD,
    AV_PIX_FMT_RGBA,
    SWS_BILINEAR,
    AV_NOPTS_VALUE,
    AV_TIME_BASE,
    AVERROR_EAGAIN,
    AVERROR_EOF,
)
from .ffmpeg_libs import FFmpegLibs
from ...logger import logger


class VideoFrame(NamedTuple):
    """解码后的单帧数据"""

    data: np.ndarray  # shape: (height, width, 4), dtype: uint8, RGBA
    float_data: np.ndarray  # shape: (h*w*4,), dtype: float32, 归一化 [0,1] — GPU 纹理就绪
    pts: float  # 显示时间戳 (秒)
    frame_index: int  # 帧序号


@dataclass
class VideoInfo:
    """视频基本信息"""

    width: int = 0
    height: int = 0
    fps: float = 0.0
    duration: float = 0.0  # 秒
    frame_count: int = 0
    codec_name: str = ""


# 预解码队列大小 (帧数)
_DEFAULT_QUEUE_SIZE = 8


class FFmpegDecoder:
    """
    FFmpeg 视频解码器 (带后台预解码线程)

    用法:
        decoder = FFmpegDecoder()
        decoder.open("video.mp4")
        info = decoder.get_info()

        frame = decoder.decode_next_frame()
        if frame:
            rgba_data = frame.data  # numpy array

        decoder.seek(5.0)  # 跳转到第5秒
        decoder.close()
    """

    def __init__(
        self,
        blender_path: Optional[str] = None,
        queue_size: int = _DEFAULT_QUEUE_SIZE,
        compute_float: bool = True,
        decode_threads: int = 4,
    ):
        """
        Args:
            blender_path: Blender 可执行文件路径
            queue_size: 预解码队列大小
            compute_float: 是否在后台线程预计算 float32 数据。
                           使用 glTexSubImage2D 直接上传 uint8 时可设为 False 以节省 CPU。
        """
        self._libs = FFmpegLibs(blender_path)
        self._setup_functions()
        self._compute_float = compute_float
        self._decode_threads = max(0, int(decode_threads))

        # FFmpeg 资源
        self._fmt_ctx: AVFormatContext | None = None
        self._codec_ctx: AVCodecContext | None = None
        self._sws_ctx: SwsContext | None = None
        self._packet: AVPacket | None = None
        self._frame: AVFrame | None = None
        self._video_stream_index = -1
        self._time_base = AVRational(1, 25)
        self._info = VideoInfo()
        self._frame_counter = 0
        self._opened = False
        self._rgba_buffer = None
        self._src_width = 0
        self._src_height = 0
        self._packet_pending = False
        self._demux_eof = False
        self._drain_sent = False
        self._decode_error = ""

        # 后台解码线程
        self._queue_size = queue_size
        self._frame_queue: deque[VideoFrame] = deque()
        self._decode_thread: Optional[threading.Thread] = None
        self._decode_lock = threading.Lock()  # 保护 FFmpeg 调用
        self._queue_lock = threading.Lock()  # 保护帧队列
        self._queue_not_full = threading.Condition(self._queue_lock)
        self._queue_not_empty = threading.Condition(self._queue_lock)
        self._stop_event = threading.Event()
        self._seek_event = threading.Event()
        self._seek_target = 0.0
        self._seek_generation = 0
        self._eof = False
        self._fast_seek_target = None

    # ==================================================================
    # FFmpeg 函数签名设置
    # ==================================================================

    def _setup_functions(self):
        """设置所有 FFmpeg 函数的 argtypes 和 restype"""
        lib = self._libs

        # ── avformat ──
        lib.avformat.avformat_open_input.argtypes = [
            ctypes.POINTER(ctypes.POINTER(AVFormatContext)),
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.avformat.avformat_open_input.restype = ctypes.c_int

        lib.avformat.avformat_find_stream_info.argtypes = [
            ctypes.POINTER(AVFormatContext),
            ctypes.c_void_p,
        ]
        lib.avformat.avformat_find_stream_info.restype = ctypes.c_int

        lib.avformat.av_read_frame.argtypes = [
            ctypes.POINTER(AVFormatContext),
            ctypes.POINTER(AVPacket),
        ]
        lib.avformat.av_read_frame.restype = ctypes.c_int

        lib.avformat.avformat_close_input.argtypes = [ctypes.c_void_p]
        lib.avformat.avformat_close_input.restype = None

        lib.avformat.av_seek_frame.argtypes = [
            ctypes.POINTER(AVFormatContext),
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int,
        ]
        lib.avformat.av_seek_frame.restype = ctypes.c_int

        # ── avcodec ──
        lib.avcodec.avcodec_find_decoder.argtypes = [ctypes.c_int]
        lib.avcodec.avcodec_find_decoder.restype = ctypes.POINTER(AVCodec)

        lib.avcodec.avcodec_alloc_context3.argtypes = [ctypes.POINTER(AVCodec)]
        lib.avcodec.avcodec_alloc_context3.restype = ctypes.POINTER(AVCodecContext)

        lib.avcodec.avcodec_parameters_to_context.argtypes = [
            ctypes.POINTER(AVCodecContext),
            ctypes.POINTER(AVCodecParameters),
        ]
        lib.avcodec.avcodec_parameters_to_context.restype = ctypes.c_int

        lib.avcodec.avcodec_open2.argtypes = [
            ctypes.POINTER(AVCodecContext),
            ctypes.POINTER(AVCodec),
            ctypes.c_void_p,
        ]
        lib.avcodec.avcodec_open2.restype = ctypes.c_int

        lib.avcodec.avcodec_send_packet.argtypes = [
            ctypes.POINTER(AVCodecContext),
            ctypes.POINTER(AVPacket),
        ]
        lib.avcodec.avcodec_send_packet.restype = ctypes.c_int

        lib.avcodec.avcodec_receive_frame.argtypes = [
            ctypes.POINTER(AVCodecContext),
            ctypes.POINTER(AVFrame),
        ]
        lib.avcodec.avcodec_receive_frame.restype = ctypes.c_int

        lib.avcodec.avcodec_flush_buffers.argtypes = [ctypes.POINTER(AVCodecContext)]
        lib.avcodec.avcodec_flush_buffers.restype = None

        lib.avcodec.avcodec_free_context.argtypes = [ctypes.c_void_p]
        lib.avcodec.avcodec_free_context.restype = None

        lib.avcodec.av_packet_alloc.argtypes = []
        lib.avcodec.av_packet_alloc.restype = ctypes.POINTER(AVPacket)

        lib.avcodec.av_packet_unref.argtypes = [ctypes.POINTER(AVPacket)]
        lib.avcodec.av_packet_unref.restype = None

        lib.avcodec.av_packet_free.argtypes = [ctypes.c_void_p]
        lib.avcodec.av_packet_free.restype = None

        # ── avutil ──
        lib.avutil.av_frame_alloc.argtypes = []
        lib.avutil.av_frame_alloc.restype = ctypes.POINTER(AVFrame)

        lib.avutil.av_frame_free.argtypes = [ctypes.c_void_p]
        lib.avutil.av_frame_free.restype = None

        lib.avutil.av_frame_unref.argtypes = [ctypes.POINTER(AVFrame)]
        lib.avutil.av_frame_unref.restype = None

        lib.avutil.av_frame_ref.argtypes = [ctypes.POINTER(AVFrame), ctypes.POINTER(AVFrame)]
        lib.avutil.av_frame_ref.restype = ctypes.c_int

        lib.avutil.av_opt_set_int.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int64, ctypes.c_int]
        lib.avutil.av_opt_set_int.restype = ctypes.c_int

        # ── swscale ──
        lib.swscale.sws_getContext.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.swscale.sws_getContext.restype = ctypes.POINTER(SwsContext)

        lib.swscale.sws_scale.argtypes = [
            ctypes.POINTER(SwsContext),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.swscale.sws_scale.restype = ctypes.c_int

        lib.swscale.sws_freeContext.argtypes = [ctypes.POINTER(SwsContext)]
        lib.swscale.sws_freeContext.restype = None

    # ==================================================================
    # 公开 API
    # ==================================================================

    def open(
        self, file_path: str, output_size: tuple[int, int] | None = None,
        *, max_dimension: int | None = None,
    ) -> VideoInfo:
        """
        打开视频文件并启动后台解码线程

        Args:
            file_path: 视频文件路径
            output_size: 可选的输出尺寸 (width, height)。
                         指定后 sws_scale 会在解码时直接缩放到此尺寸，
                         大幅减少 GPU 上传数据量。不指定则使用原始尺寸。
            max_dimension: 未指定 output_size 时限制输出长边，保持比例且不放大。
        """
        self._stop_decode_thread()
        with self._decode_lock:
            if self._opened:
                self._close_internal()
            info = self._open_internal(file_path, output_size, max_dimension=max_dimension)
        self._start_decode_thread()
        return info

    def close(self):
        """关闭视频并释放所有资源"""
        self._stop_decode_thread()
        with self._decode_lock:
            self._close_internal()

    def get_info(self) -> VideoInfo:
        return self._info

    @property
    def is_open(self) -> bool:
        return self._opened

    def decode_next_frame(self) -> Optional[VideoFrame]:
        """
        从预解码队列中取出下一帧 (非阻塞)

        Returns:
            VideoFrame 或 None (队列为空或 EOF)
        """
        with self._queue_lock:
            if self._frame_queue:
                frame = self._frame_queue.popleft()
                self._queue_not_full.notify()
                return frame
            return None

    def seek(self, time_seconds: float, *, discard_preroll: bool = False):
        """Seek from a keyframe, optionally queueing only the target neighbors.

        ``discard_preroll`` keeps the frame containing the target and the first
        following frame, including variable frame rate gaps and an EOF tail.
        Other callers retain the original complete keyframe-to-target output.
        """
        if not self._opened:
            return
        with self._queue_lock:
            self._seek_target = time_seconds
            self._fast_seek_target = float(time_seconds) if discard_preroll else None
            self._seek_generation += 1
            self._seek_event.set()
            self._frame_queue.clear()
            self._eof = False
            self._queue_not_full.notify()

    @property
    def eof(self) -> bool:
        """是否已到达文件末尾且队列为空"""
        with self._queue_lock:
            return self._eof and len(self._frame_queue) == 0

    @property
    def queue_size(self) -> int:
        """当前队列中的帧数"""
        with self._queue_lock:
            return len(self._frame_queue)

    @property
    def error(self) -> str:
        return self._decode_error

    # ==================================================================
    # 后台解码线程
    # ==================================================================

    def _start_decode_thread(self):
        """启动后台解码线程"""
        self._stop_event.clear()
        self._seek_event.clear()
        self._eof = False
        self._decode_error = ""
        self._decode_thread = threading.Thread(target=self._decode_thread_func, daemon=True, name="ffmpeg-decode")
        self._decode_thread.start()

    def _stop_decode_thread(self):
        """停止后台解码线程"""
        if self._decode_thread and self._decode_thread.is_alive():
            self._stop_event.set()
            # 唤醒可能在等待的线程
            with self._queue_lock:
                self._queue_not_full.notify()
            self._decode_thread.join(timeout=2.0)
        self._decode_thread = None
        with self._queue_lock:
            self._frame_queue.clear()

    def _decode_thread_func(self):
        """后台解码线程主循环"""
        while not self._stop_event.is_set():
            # 检查是否有 seek 请求
            if self._seek_event.is_set():
                with self._queue_lock:
                    generation = self._seek_generation
                    target, fast_target = self._seek_target, self._fast_seek_target
                    self._fast_seek_target = None
                    self._seek_event.clear()
                    self._frame_queue.clear()
                    self._eof = False
                try:
                    with self._decode_lock:
                        if not self._opened:
                            break
                        self._seek_internal(target)
                        frames = (self._decode_fast_seek_frames(fast_target, generation)
                                  if fast_target is not None else ())
                    for frame in frames:
                        with self._queue_lock:
                            while len(self._frame_queue) >= self._queue_size and not self._seek_cancelled(generation):
                                self._queue_not_full.wait(timeout=0.05)
                            if self._seek_cancelled(generation):
                                break
                            self._frame_queue.append(frame)
                            self._queue_not_empty.notify()
                except Exception as exc:
                    logger.exception("FFmpeg video seek failed")
                    with self._queue_lock:
                        if not self._seek_cancelled(generation):
                            self._decode_error = str(exc)
                            self._eof = True
                            self._queue_not_empty.notify_all()
                    while not self._stop_event.is_set() and not self._seek_event.is_set():
                        self._stop_event.wait(timeout=0.1)
                continue

            # 等待队列有空位
            with self._queue_lock:
                while len(self._frame_queue) >= self._queue_size:
                    if self._stop_event.is_set() or self._seek_event.is_set():
                        break
                    self._queue_not_full.wait(timeout=0.05)
                if self._stop_event.is_set():
                    break
                if self._seek_event.is_set():
                    continue

            # 解码一帧
            generation = self._seek_generation
            try:
                with self._decode_lock:
                    if not self._opened:
                        break
                    frame = self._decode_one_frame()
            except Exception as exc:
                self._decode_error = str(exc)
                logger.exception("FFmpeg video decode failed")
                frame = None

            if frame is not None:
                with self._queue_lock:
                    if generation != self._seek_generation or self._seek_event.is_set():
                        continue
                    self._frame_queue.append(frame)
                    self._queue_not_empty.notify()
            else:
                # EOF
                with self._queue_lock:
                    if generation != self._seek_generation or self._seek_event.is_set():
                        continue
                    self._eof = True
                    self._queue_not_empty.notify_all()
                # 等待 seek 或 stop
                while not self._stop_event.is_set() and not self._seek_event.is_set():
                    self._stop_event.wait(timeout=0.1)

    # ==================================================================
    # 内部实现 (仅在持有 _decode_lock 时调用)
    # ==================================================================

    def _open_internal(
        self, file_path: str, output_size: tuple[int, int] | None = None,
        *, max_dimension: int | None = None,
    ) -> VideoInfo:
        """打开视频文件的内部实现"""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"视频文件不存在: {file_path}")

        lib = self._libs

        # 1. 打开输入文件
        self._fmt_ctx = ctypes.POINTER(AVFormatContext)()
        ret = lib.avformat.avformat_open_input(
            ctypes.byref(self._fmt_ctx),
            file_path.encode("utf-8"),
            None,
            None,
        )
        if ret < 0:
            raise RuntimeError(f"avformat_open_input 失败: {ret}")

        # 2. 查找流信息
        ret = lib.avformat.avformat_find_stream_info(self._fmt_ctx, None)
        if ret < 0:
            self._close_internal()
            raise RuntimeError(f"avformat_find_stream_info 失败: {ret}")

        # 3. 查找视频流
        self._video_stream_index = -1
        nb_streams = self._fmt_ctx.contents.nb_streams
        for i in range(nb_streams):
            stream = self._fmt_ctx.contents.streams[i]
            codecpar = stream.contents.codecpar.contents
            if codecpar.codec_type == AVMEDIA_TYPE_VIDEO:
                self._video_stream_index = i
                break

        if self._video_stream_index < 0:
            self._close_internal()
            raise RuntimeError("未找到视频流")

        # 4. 获取视频流和编解码参数
        video_stream = self._fmt_ctx.contents.streams[self._video_stream_index]
        codecpar = video_stream.contents.codecpar
        self._time_base = video_stream.contents.time_base

        # 5. 查找解码器
        codec = lib.avcodec.avcodec_find_decoder(codecpar.contents.codec_id)
        if not codec:
            self._close_internal()
            raise RuntimeError(f"找不到解码器: codec_id={codecpar.contents.codec_id}")

        # 6. 创建解码器上下文
        self._codec_ctx = lib.avcodec.avcodec_alloc_context3(codec)
        if not self._codec_ctx:
            self._close_internal()
            raise RuntimeError("avcodec_alloc_context3 失败")

        ret = lib.avcodec.avcodec_parameters_to_context(self._codec_ctx, codecpar)
        if ret < 0:
            self._close_internal()
            raise RuntimeError(f"avcodec_parameters_to_context 失败: {ret}")

        # Use FFmpeg's stable AVOption API, never guessed AVCodecContext offsets.
        ret = lib.avutil.av_opt_set_int(self._codec_ctx, b"threads", self._decode_threads, 0)
        if ret < 0:
            self._close_internal()
            raise RuntimeError(f"Setting decoder threads failed: {ret}")
        ret = lib.avcodec.avcodec_open2(self._codec_ctx, codec, None)
        if ret < 0:
            self._close_internal()
            raise RuntimeError(f"avcodec_open2 失败: {ret}")

        # 7. 分配 packet 和 frame
        self._packet = lib.avcodec.av_packet_alloc()
        self._frame = lib.avutil.av_frame_alloc()
        if not self._packet or not self._frame:
            self._close_internal()
            raise RuntimeError("分配 packet/frame 失败")

        # 8. 解码首帧获取 width/height/pix_fmt (不依赖结构体布局)
        w, h, src_pix_fmt = 0, 0, AV_PIX_FMT_NONE
        self._reset_packet_state()
        try:
            if self._receive_decoded_frame():
                w = self._frame.contents.width
                h = self._frame.contents.height
                src_pix_fmt = self._frame.contents.format
                lib.avutil.av_frame_unref(self._frame)
        except Exception:
            self._close_internal()
            raise

        if w <= 0 or h <= 0:
            self._close_internal()
            raise RuntimeError(f"无法从视频帧获取尺寸: {w}x{h}")

        logger.debug(f"[FFmpegDecoder] 视频参数: {w}x{h}, pix_fmt={src_pix_fmt}")

        # 计算输出尺寸 (可选缩放)
        self._src_width = w
        self._src_height = h
        if output_size:
            out_w, out_h = output_size
        elif max_dimension is not None and max(w, h) > max(1, max_dimension):
            scale = max(1, max_dimension) / max(w, h)
            out_w, out_h = max(1, round(w * scale)), max(1, round(h * scale))
        else:
            out_w, out_h = w, h

        # seek 回开头
        lib.avformat.av_seek_frame(self._fmt_ctx, self._video_stream_index, 0, AVSEEK_FLAG_BACKWARD)
        lib.avcodec.avcodec_flush_buffers(self._codec_ctx)
        self._reset_packet_state()

        # 9. 创建 sws 上下文 (源尺寸 → 输出尺寸)
        self._sws_ctx = lib.swscale.sws_getContext(
            w,
            h,
            src_pix_fmt,
            out_w,
            out_h,
            AV_PIX_FMT_RGBA,
            SWS_BILINEAR,
            None,
            None,
            None,
        )
        if not self._sws_ctx:
            self._close_internal()
            raise RuntimeError(f"sws_getContext 失败 (src_fmt={src_pix_fmt})")

        # 10. RGBA 输出缓冲区 (使用输出尺寸)
        self._rgba_buffer = np.zeros((out_h, out_w, 4), dtype=np.uint8)

        # 11. 视频信息
        avg_fr = video_stream.contents.avg_frame_rate
        fps = avg_fr.num / avg_fr.den if avg_fr.den != 0 else 0.0

        fmt_duration = self._fmt_ctx.contents.duration
        if fmt_duration > 0 and fmt_duration != AV_NOPTS_VALUE:
            duration = fmt_duration / AV_TIME_BASE
        else:
            stream_dur = video_stream.contents.duration
            if stream_dur > 0 and stream_dur != AV_NOPTS_VALUE:
                duration = stream_dur * self._time_base.num / self._time_base.den
            else:
                duration = 0.0

        nb_frames = video_stream.contents.nb_frames
        if nb_frames <= 0 and fps > 0 and duration > 0:
            nb_frames = int(duration * fps)

        self._info = VideoInfo(
            width=out_w,
            height=out_h,
            fps=fps,
            duration=duration,
            frame_count=nb_frames,
            codec_name="",
        )
        self._frame_counter = 0
        self._opened = True
        return self._info

    def _reset_packet_state(self):
        if self._packet:
            self._libs.avcodec.av_packet_unref(self._packet)
        self._packet_pending = False
        self._demux_eof = False
        self._drain_sent = False

    def _receive_decoded_frame(self) -> bool:
        """Drain output before supplying more input, retaining packets on EAGAIN."""
        lib = self._libs
        stalled = 0
        while True:
            ret = lib.avcodec.avcodec_receive_frame(self._codec_ctx, self._frame)
            if ret == 0:
                return True
            if ret == AVERROR_EOF:
                return False
            if ret != AVERROR_EAGAIN:
                raise RuntimeError(f"avcodec_receive_frame failed: {ret}")
            if self._drain_sent:
                raise RuntimeError("Decoder requested input after accepting its EOF drain")

            while not self._packet_pending and not self._demux_eof:
                ret = lib.avformat.av_read_frame(self._fmt_ctx, self._packet)
                if ret == AVERROR_EOF:
                    self._demux_eof = True
                    break
                if ret < 0:
                    raise RuntimeError(f"av_read_frame failed: {ret}")
                if self._packet.contents.stream_index == self._video_stream_index:
                    self._packet_pending = True
                else:
                    lib.avcodec.av_packet_unref(self._packet)

            packet = self._packet if self._packet_pending else None
            ret = lib.avcodec.avcodec_send_packet(self._codec_ctx, packet)
            if ret == AVERROR_EAGAIN:
                # Do not unref the unconsumed packet. The next iteration drains
                # pending frames, then retries exactly this packet.
                stalled += 1
                if stalled > 1:
                    raise RuntimeError("Decoder send and receive made no progress")
                continue
            if ret == AVERROR_EOF and packet is None:
                return False
            if ret < 0:
                raise RuntimeError(f"avcodec_send_packet failed: {ret}")
            stalled = 0
            if packet is None:
                self._drain_sent = True
            else:
                lib.avcodec.av_packet_unref(self._packet)
                self._packet_pending = False

    def _decode_one_frame(self) -> Optional[VideoFrame]:
        """解码一帧 (在 _decode_lock 保护下调用)"""
        lib = self._libs
        if not self._receive_decoded_frame():
            return None

        try:
            return self._make_video_frame()
        finally:
            lib.avutil.av_frame_unref(self._frame)

    def _frame_pts(self) -> float:
        pts_ticks = self._frame.contents.pts
        if pts_ticks == AV_NOPTS_VALUE:
            pts_ticks = self._frame.contents.pkt_dts
        if pts_ticks != AV_NOPTS_VALUE:
            return pts_ticks * self._time_base.num / self._time_base.den
        return self._frame_counter / max(self._info.fps, 1.0)

    def _make_video_frame(self) -> VideoFrame:
        frame_data = self._convert_frame_to_rgba()
        if self._compute_float:
            float_data = frame_data.ravel().astype(np.float32)
            float_data *= 1.0 / 255.0
        else:
            float_data = np.empty(0, dtype=np.float32)
        result = VideoFrame(data=frame_data, float_data=float_data,
                            pts=self._frame_pts(), frame_index=self._frame_counter)
        self._frame_counter += 1
        return result

    def _seek_cancelled(self, generation: int) -> bool:
        return self._stop_event.is_set() or generation != self._seek_generation or self._seek_event.is_set()

    def _decode_fast_seek_frames(self, target: float, generation: int) -> tuple[VideoFrame, ...]:
        """Decode GOP preroll without conversion, retaining target + next frame."""
        lib = self._libs
        result = []
        while not self._seek_cancelled(generation):
            if not self._receive_decoded_frame():
                break
            pts = self._frame_pts()
            if pts + 1e-8 < target:
                self._frame_counter += 1
                lib.avutil.av_frame_unref(self._frame)
                continue
            try:
                result.append(self._make_video_frame())
            finally:
                lib.avutil.av_frame_unref(self._frame)
            # One following frame preserves VFR boundaries for the selector.
            if self._receive_decoded_frame():
                try:
                    result.append(self._make_video_frame())
                finally:
                    lib.avutil.av_frame_unref(self._frame)
            break
        return tuple(result)

    def _convert_frame_to_rgba(self) -> np.ndarray:
        """sws_scale 转换为 RGBA (可能包含缩放)"""
        lib = self._libs
        out_w = self._info.width
        src_h = self._src_height  # sws_scale 需要源高度

        SrcArray = ctypes.c_void_p * 4
        SrcStride = ctypes.c_int * 4

        src_data = SrcArray()
        src_linesize = SrcStride()
        for i in range(4):
            ptr = self._frame.contents.data[i]
            src_data[i] = ctypes.cast(ptr, ctypes.c_void_p).value if ptr else None
            src_linesize[i] = self._frame.contents.linesize[i]

        DstArray = ctypes.c_void_p * 4
        DstStride = ctypes.c_int * 4

        dst_ptr = self._rgba_buffer.ctypes.data_as(ctypes.c_void_p)
        dst_data = DstArray(dst_ptr.value, None, None, None)
        dst_linesize = DstStride(out_w * 4, 0, 0, 0)

        lib.swscale.sws_scale(
            self._sws_ctx,
            ctypes.byref(src_data),
            ctypes.byref(src_linesize),
            0,
            src_h,
            ctypes.byref(dst_data),
            ctypes.byref(dst_linesize),
        )
        return self._rgba_buffer.copy()

    def _seek_internal(self, time_seconds: float):
        """内部 seek (在 _decode_lock 保护下调用)"""
        lib = self._libs
        if self._time_base.den != 0:
            target_ts = int(time_seconds * self._time_base.den / self._time_base.num)
        else:
            target_ts = int(time_seconds * AV_TIME_BASE)

        lib.avformat.av_seek_frame(
            self._fmt_ctx,
            self._video_stream_index,
            target_ts,
            AVSEEK_FLAG_BACKWARD,
        )
        lib.avcodec.avcodec_flush_buffers(self._codec_ctx)
        self._reset_packet_state()
        self._decode_error = ""
        if self._info.fps > 0:
            self._frame_counter = int(time_seconds * self._info.fps)

    def _close_internal(self):
        """释放所有 FFmpeg 资源"""
        lib = self._libs

        if self._sws_ctx:
            lib.swscale.sws_freeContext(self._sws_ctx)
            self._sws_ctx = None

        if self._frame:
            frame_ptr = ctypes.cast(ctypes.byref(self._frame), ctypes.c_void_p)
            lib.avutil.av_frame_free(frame_ptr)
            self._frame = None

        if self._packet:
            pkt_ptr = ctypes.cast(ctypes.byref(self._packet), ctypes.c_void_p)
            lib.avcodec.av_packet_free(pkt_ptr)
            self._packet = None

        if self._codec_ctx:
            ctx_ptr = ctypes.cast(ctypes.byref(self._codec_ctx), ctypes.c_void_p)
            lib.avcodec.avcodec_free_context(ctx_ptr)
            self._codec_ctx = None

        if self._fmt_ctx:
            fmt_ptr = ctypes.cast(ctypes.byref(self._fmt_ctx), ctypes.c_void_p)
            lib.avformat.avformat_close_input(fmt_ptr)
            self._fmt_ctx = None

        self._rgba_buffer = None
        self._src_width = 0
        self._src_height = 0
        self._packet_pending = False
        self._demux_eof = False
        self._drain_sent = False
        self._video_stream_index = -1
        self._frame_counter = 0
        self._opened = False
        self._fast_seek_target = None
        self._info = VideoInfo()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        if self._opened:
            i = self._info
            return f"FFmpegDecoder({i.width}x{i.height}, {i.fps:.1f}fps, {i.duration:.1f}s, queue={self.queue_size})"
        return "FFmpegDecoder(closed)"
