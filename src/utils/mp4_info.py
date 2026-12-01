import struct
import time
from dataclasses import dataclass


@dataclass
class MP4Info:
    """mp4 元信息（容器层）。"""

    duration: float  # 时长（秒）
    width: int  # 宽（像素）
    height: int  # 高（像素）

    @property
    def resolution(self) -> str:
        """分辨率字符串，如 '1920x1080'。"""
        return f"{self.width}x{self.height}"

    @property
    def quality_p(self) -> int:
        """清晰度档位（"p" 值），取短边。
        兼容竖屏：1080x1920 与 1920x1080 都视为 1080p。
        """
        return min(self.width, self.height)

    @property
    def aspect_ratio(self) -> float:
        """宽高比，统一取 长边 / 短边（恒 >= 1）。
        16:9 ≈ 1.78，4:3 ≈ 1.33，畸形超宽分辨率会得到很大的值。
        """
        short = min(self.width, self.height)
        if short <= 0:
            return 0.0
        return max(self.width, self.height) / short

    def is_resolution_in_range(
        self,
        min_p: int = 480,
        max_p: int = 720,
        inclusive_min: bool = True,
        inclusive_max: bool = True,
        max_aspect_ratio: float = 2.39,
    ) -> bool:
        """判断清晰度是否合规（方案 A）。需同时满足两个条件：
        1. 短边判档：清晰度档位落在 (min_p, max_p) 区间，默认开区间，
           即「大于 480p 且 小于 720p」。
        2. 宽高比 sanity：长边/短边 <= max_aspect_ratio，挡掉 20000x600
           这类畸形超宽分辨率（绕过单值判档）。
        """
        p = self.quality_p
        lower_ok = (p >= min_p) if inclusive_min else (p > min_p)
        upper_ok = (p <= max_p) if inclusive_max else (p < max_p)
        aspect_ok = self.aspect_ratio <= max_aspect_ratio
        return lower_ok and upper_ok and aspect_ok


def _read_box_header(f):
    """读取一个 box 头部，返回 (box类型, box数据大小, 头部字节数)。
    返回 None 表示读到文件末尾。
    box 结构：[4字节大小][4字节类型]，大小==1 时后接 8 字节扩展大小。
    """
    header = f.read(8)
    if len(header) < 8:
        return None
    size, box_type = struct.unpack(">I4s", header)
    box_type = box_type.decode("latin-1")
    header_size = 8

    if size == 1:
        # 64 位扩展大小
        size = struct.unpack(">Q", f.read(8))[0]
        header_size = 16
    elif size == 0:
        # 一直延伸到文件末尾
        cur = f.tell()
        f.seek(0, 2)
        size = f.tell() - cur + header_size
        f.seek(cur)

    return box_type, size - header_size, header_size


def _find_box(f, target, end):
    """在 [当前位置, end) 范围内查找指定类型的 box。
    找到则返回 (数据起始位置, 数据大小)，否则返回 None。
    """
    while f.tell() < end:
        info = _read_box_header(f)
        if info is None:
            return None
        box_type, data_size, _ = info
        data_start = f.tell()
        if box_type == target:
            return data_start, data_size
        f.seek(data_start + data_size)
    return None


def _parse_mvhd(f, data_start):
    """解析 mvhd，返回 (timescale, duration)。"""
    f.seek(data_start)
    version = f.read(1)[0]
    f.read(3)  # flags
    if version == 1:
        f.read(16)  # creation + modification time (各 8 字节)
        timescale = struct.unpack(">I", f.read(4))[0]
        duration = struct.unpack(">Q", f.read(8))[0]
    else:
        f.read(8)  # creation + modification time (各 4 字节)
        timescale = struct.unpack(">I", f.read(4))[0]
        duration = struct.unpack(">I", f.read(4))[0]
    return timescale, duration


def _parse_tkhd(f, data_start):
    """解析 tkhd，返回 (宽, 高)。width/height 为 16.16 定点数。"""
    f.seek(data_start)
    version = f.read(1)[0]
    f.read(3)  # flags
    if version == 1:
        f.read(32)  # creation(8)+modification(8)+track_id(4)+reserved(4)+duration(8)
    else:
        f.read(20)  # creation(4)+modification(4)+track_id(4)+reserved(4)+duration(4)
    f.read(8)  # reserved
    f.read(8)  # layer(2)+alternate_group(2)+volume(2)+reserved(2)
    f.read(36)  # matrix
    width = struct.unpack(">I", f.read(4))[0] / 65536.0
    height = struct.unpack(">I", f.read(4))[0] / 65536.0
    return width, height


def _parse_video_track(f, trak_start, trak_size):
    """在一个 trak 内查找视频轨，返回 (宽, 高) 或 None。"""
    trak_end = trak_start + trak_size

    # 先定位 tkhd 拿到宽高
    f.seek(trak_start)
    tkhd = _find_box(f, "tkhd", trak_end)
    if tkhd is None:
        return None
    width, height = _parse_tkhd(f, tkhd[0])
    if width <= 0 or height <= 0:
        return None  # 非视频轨（音频轨宽高为 0）

    return int(round(width)), int(round(height))


def get_mp4_info(filepath) -> MP4Info:
    """读取 mp4 元信息，返回 MP4Info（时长/宽/高）。
    只读取 moov box，不会加载整个文件。
    """
    with open(filepath, "rb") as f:
        f.seek(0, 2)
        file_size = f.tell()
        f.seek(0)

        moov = _find_box(f, "moov", file_size)
        if moov is None:
            raise ValueError("未找到 moov box，可能不是有效的 mp4 文件")
        moov_start, moov_size = moov
        moov_end = moov_start + moov_size

        # 时长
        f.seek(moov_start)
        mvhd = _find_box(f, "mvhd", moov_end)
        if mvhd is None:
            raise ValueError("未找到 mvhd box")
        timescale, duration = _parse_mvhd(f, mvhd[0])
        duration_sec = duration / timescale if timescale else 0.0

        # 分辨率：遍历所有 trak 找到视频轨
        width = height = 0
        f.seek(moov_start)
        while f.tell() < moov_end:
            info = _read_box_header(f)
            if info is None:
                break
            box_type, data_size, _ = info
            data_start = f.tell()
            if box_type == "trak":
                res = _parse_video_track(f, data_start, data_size)
                if res:
                    width, height = res
                    break
            f.seek(data_start + data_size)

        return MP4Info(
            duration=round(duration_sec, 3),
            width=width,
            height=height,
        )


def check_upload_resolution(
    filepath,
    min_p: int = 480,
    max_p: int = 720,
    max_aspect_ratio: float = 2.39,
):
    """上传前校验（方案 A）：短边判档 + 宽高比 sanity。
    分辨率须大于 min_p 且小于 max_p，且宽高比不超过 max_aspect_ratio。
    返回 (是否通过: bool, 提示信息: str)。解析失败也视为不通过。
    """
    try:
        info = get_mp4_info(filepath)
    except Exception as e:
        return False, f"无法读取视频信息：{e}"

    if info.is_resolution_in_range(min_p, max_p, max_aspect_ratio=max_aspect_ratio):
        return True, f"分辨率合规（{info.resolution}，{info.quality_p}p）"

    # 区分具体失败原因，方便提示用户
    if info.aspect_ratio > max_aspect_ratio:
        return False, (
            f"分辨率不符合要求：当前 {info.resolution}，宽高比 "
            f"{info.aspect_ratio:.2f} 超过上限 {max_aspect_ratio}（疑似畸形分辨率）"
        )
    return False, (
        f"分辨率不符合要求：当前 {info.resolution}（{info.quality_p}p），"
        f"需大于 {min_p}p 且小于 {max_p}p"
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Benchmark MP4 metadata parsing")
    parser.add_argument("test_file", type=Path, help="MP4 file to inspect")
    test_file = parser.parse_args().test_file
    start_time = time.time()
    for i in range(1000):
        info = get_mp4_info(test_file)
    end_time = time.time()
    print(f"时长: {info.duration} 秒")
    print(f"分辨率: {info.resolution}")
    print(f"清晰度档位: {info.quality_p}p")
    print(f"耗时: {end_time - start_time} 秒")

    ok, msg = check_upload_resolution(test_file, max_p=1080)
    print(f"上传校验: {'通过' if ok else '拒绝'} - {msg}")
