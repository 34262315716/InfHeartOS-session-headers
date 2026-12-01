import bpy
import ctypes
import platform
import re
import sys
import threading
from pathlib import Path
from typing import Optional


class FFmpegLibs:
    """FFmpeg 动态库管理器"""

    _instance: Optional["FFmpegLibs"] = None
    _instance_lock = threading.Lock()

    avutil: ctypes.CDLL = None
    swresample: ctypes.CDLL = None
    swscale: ctypes.CDLL = None
    avcodec: ctypes.CDLL = None
    avformat: ctypes.CDLL = None

    # 库的主版本号 (从文件名或运行时获取)
    avcodec_version: int = 0  # e.g. 59, 60, 61
    avutil_version: int = 0  # e.g. 57, 58, 59
    avformat_version: int = 0  # e.g. 59, 60, 61

    def __new__(cls, blender_path: Optional[str] = None):
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._load(blender_path)
                    cls._instance = instance
        return cls._instance

    def _load(self, blender_path: Optional[str] = None):
        system = platform.system()
        if system == "Windows":
            self._load_windows(blender_path)
        elif system == "Darwin":
            self._load_macos(blender_path)
        else:
            self._load_linux(blender_path)
        # 尝试通过运行时函数获取版本 (作为补充/验证)
        self._detect_runtime_versions()

    def _load_windows(self, blender_path: Optional[str] = None):
        shared_dir = self._find_blender_shared_dir(blender_path)
        if shared_dir is None:
            raise FileNotFoundError("请传入 blender_path 或确保 bpy 可用")

        # 加载顺序很重要: avutil -> swresample -> swscale -> avcodec -> avformat
        self.avutil, self.avutil_version = self._load_dll(shared_dir, "avutil")
        self.swresample, _ = self._load_dll(shared_dir, "swresample")
        self.swscale, _ = self._load_dll(shared_dir, "swscale")
        self.avcodec, self.avcodec_version = self._load_dll(shared_dir, "avcodec")
        self.avformat, self.avformat_version = self._load_dll(shared_dir, "avformat")

    @staticmethod
    def _load_dll(directory: Path, name: str) -> tuple[ctypes.CDLL, int]:
        """
        在目录中查找匹配 name-*.dll 的文件并加载
        """
        candidates = sorted(directory.glob(f"{name}-*.dll"), reverse=True)
        if not candidates:
            candidates = sorted(directory.glob(f"{name}*.dll"), reverse=True)
        if not candidates:
            raise FileNotFoundError(f"在 {directory} 中找不到 {name}-*.dll 或 {name}*.dll")

        dll_path = candidates[0]
        lib = ctypes.CDLL(str(dll_path))

        version = 0
        m = re.search(rf"{name}-(\d+)", dll_path.stem)
        if m:
            version = int(m.group(1))

        return lib, version

    @staticmethod
    def _find_blender_shared_dir(blender_path: Optional[str] = None) -> Optional[Path]:
        binary = FFmpegLibs.resolve_blender_path(blender_path)
        if binary is None:
            return None
        shared = binary.parent / "blender.shared"
        if shared.is_dir():
            return shared
        return None

    def _load_macos(self, blender_path: Optional[str] = None):
        binary = self.resolve_blender_path(blender_path)
        if binary is None:
            raise FileNotFoundError("无法定位 Blender 可执行文件，请传入 blender_path 或确保 bpy 可用")

        lib = ctypes.CDLL(str(binary))
        self.avutil = lib
        self.swresample = lib
        self.swscale = lib
        self.avcodec = lib
        self.avformat = lib

    def _load_linux(self, blender_path: Optional[str] = None):
        lib_dir = self._find_blender_lib_dir(blender_path)
        if lib_dir:
            self.avutil, self.avutil_version = self._load_so(lib_dir, "libavutil")
            self.swresample, _ = self._load_so(lib_dir, "libswresample")
            self.swscale, _ = self._load_so(lib_dir, "libswscale")
            self.avcodec, self.avcodec_version = self._load_so(lib_dir, "libavcodec")
            self.avformat, self.avformat_version = self._load_so(lib_dir, "libavformat")
        else:
            self.avutil = ctypes.CDLL("libavutil.so")
            self.swresample = ctypes.CDLL("libswresample.so")
            self.swscale = ctypes.CDLL("libswscale.so")
            self.avcodec = ctypes.CDLL("libavcodec.so")
            self.avformat = ctypes.CDLL("libavformat.so")

    @staticmethod
    def _load_so(directory: Path, name: str) -> tuple[ctypes.CDLL, int]:
        """加载 .so 并提取版本号: libavcodec.so.61 -> 61"""
        candidates = sorted(directory.glob(f"{name}.so*"), reverse=True)
        if not candidates:
            raise FileNotFoundError(f"在 {directory} 中找不到 {name}.so*")
        so_path = candidates[0]
        lib = ctypes.CDLL(str(so_path))
        version = 0
        m = re.search(r"\.so\.(\d+)", so_path.name)
        if m:
            version = int(m.group(1))
        return lib, version

    @staticmethod
    def resolve_blender_path(blender_path: Optional[str] = None) -> Optional[Path]:
        if blender_path:
            binary = FFmpegLibs._resolve_blender_path_arg(Path(blender_path))
            if binary:
                return binary

        try:
            binary_path = bpy.app.binary_path
            if binary_path:
                binary = Path(binary_path)
                if binary.is_file():
                    return binary
        except Exception:
            pass

        exe = Path(sys.executable)
        if "blender" in exe.name.lower():
            return exe
        return None

    @staticmethod
    def _resolve_blender_path_arg(path: Path) -> Optional[Path]:
        if path.is_file():
            return path

        for name in ("blender.exe", "Blender", "blender"):
            candidate = path / name
            if candidate.is_file():
                return candidate

            # macOS .app bundle
            candidate = path / f"{name}.app" / "Contents" / "MacOS" / name
            if candidate.is_file():
                return candidate

        return None

    @staticmethod
    def _find_blender_lib_dir(blender_path: Optional[str] = None) -> Optional[Path]:
        binary = FFmpegLibs.resolve_blender_path(blender_path)
        if binary is None:
            return None
        lib = binary.parent / "lib"
        if lib.is_dir():
            return lib
        return None

    @property
    def loaded(self) -> bool:
        return all((self.avutil, self.swresample, self.swscale, self.avcodec, self.avformat))

    def _detect_runtime_versions(self):
        """
        通过 FFmpeg 运行时函数获取精确版本号

        avutil_version() 返回 (major << 16 | minor << 8 | micro)
        如果文件名没有提取到版本，用运行时版本补充
        """
        try:
            if self.avutil:
                self.avutil.avutil_version.argtypes = []
                self.avutil.avutil_version.restype = ctypes.c_uint
                ver = self.avutil.avutil_version()
                runtime_major = (ver >> 16) & 0xFF
                if self.avutil_version == 0:
                    self.avutil_version = runtime_major
        except Exception:
            pass

        try:
            if self.avcodec:
                self.avcodec.avcodec_version.argtypes = []
                self.avcodec.avcodec_version.restype = ctypes.c_uint
                ver = self.avcodec.avcodec_version()
                runtime_major = (ver >> 16) & 0xFF
                if self.avcodec_version == 0:
                    self.avcodec_version = runtime_major
        except Exception:
            pass

        try:
            if self.avformat:
                self.avformat.avformat_version.argtypes = []
                self.avformat.avformat_version.restype = ctypes.c_uint
                ver = self.avformat.avformat_version()
                runtime_major = (ver >> 16) & 0xFF
                if self.avformat_version == 0:
                    self.avformat_version = runtime_major
        except Exception:
            pass

    @property
    def ffmpeg_major(self) -> int:
        """
        推断 FFmpeg 大版本号

        avcodec 版本号与 FFmpeg 版本的对应关系:
          avcodec 58 -> FFmpeg 4.x
          avcodec 59 -> FFmpeg 5.x  (Blender 3.x)
          avcodec 60 -> FFmpeg 6.0
          avcodec 61 -> FFmpeg 6.1+ (Blender 4.x)
        """
        v = self.avcodec_version
        if v >= 61:
            return 6
        elif v >= 60:
            return 6
        elif v >= 59:
            return 5
        elif v >= 58:
            return 4
        return 0

    def version_info(self) -> dict:
        """返回所有版本信息"""
        return {
            "avcodec": self.avcodec_version,
            "avutil": self.avutil_version,
            "avformat": self.avformat_version,
            "ffmpeg_major": self.ffmpeg_major,
        }
