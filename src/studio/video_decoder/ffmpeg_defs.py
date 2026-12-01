import ctypes
import errno

# ── 像素格式常量 ──
AV_PIX_FMT_NONE = -1
AV_PIX_FMT_YUV420P = 0
AV_PIX_FMT_RGB24 = 2
AV_PIX_FMT_RGBA = 26

# ── AVMediaType ──
AVMEDIA_TYPE_VIDEO = 0
AVMEDIA_TYPE_AUDIO = 1

# ── AV_TIME_BASE ──
AV_TIME_BASE = 1000000

# ── SWS flags ──
SWS_BILINEAR = 2

# ── av_seek flags ──
AVSEEK_FLAG_BACKWARD = 1

# ── AV_NOPTS_VALUE ──
AV_NOPTS_VALUE = -0x8000000000000000  # int64 min
AVERROR_EAGAIN = -errno.EAGAIN
AVERROR_EOF = -541478725  # FFERRTAG('E', 'O', 'F', ' ')

# ── AV_NUM_DATA_POINTERS ──
AV_NUM_DATA_POINTERS = 8


# ── 不透明结构体 (仅用作指针目标) ──
class SwsContext(ctypes.Structure):
    pass


class AVCodec(ctypes.Structure):
    pass


class AVDictionary(ctypes.Structure):
    pass


class AVClass(ctypes.Structure):
    pass


class AVIOContext(ctypes.Structure):
    pass


class AVInputFormat(ctypes.Structure):
    pass


class AVOutputFormat(ctypes.Structure):
    pass


class AVProgram(ctypes.Structure):
    pass


class AVCodecInternal(ctypes.Structure):
    pass


class AVBufferRef(ctypes.Structure):
    pass


# ── AVRational ──
class AVRational(ctypes.Structure):
    _fields_ = [
        ("num", ctypes.c_int),
        ("den", ctypes.c_int),
    ]


# ── AVCodecParameters ──
# 来自 codec_par.h (FFmpeg 6.1)
# 字段顺序严格按照头文件: codec_type, codec_id, codec_tag,
# extradata, extradata_size, format, bit_rate,
# bits_per_coded_sample, bits_per_raw_sample, profile, level,
# width, height, ...
class AVCodecParameters(ctypes.Structure):
    _fields_ = [
        ("codec_type", ctypes.c_int),            # enum AVMediaType
        ("codec_id", ctypes.c_int),               # enum AVCodecID
        ("codec_tag", ctypes.c_uint32),
        ("extradata", ctypes.c_void_p),           # uint8_t*
        ("extradata_size", ctypes.c_int),
        ("format", ctypes.c_int),                 # 像素格式或采样格式
        ("bit_rate", ctypes.c_int64),
        ("bits_per_coded_sample", ctypes.c_int),
        ("bits_per_raw_sample", ctypes.c_int),
        ("profile", ctypes.c_int),
        ("level", ctypes.c_int),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        # ... 后续字段不需要
    ]


# ── AVStream ──
# 来自 avformat.h (FFmpeg 6.1)
# 字段顺序: av_class, index, id, codecpar, priv_data, time_base, ...
class AVStream(ctypes.Structure):
    _fields_ = [
        ("av_class", ctypes.POINTER(AVClass)),
        ("index", ctypes.c_int),
        ("id", ctypes.c_int),
        ("codecpar", ctypes.POINTER(AVCodecParameters)),
        ("priv_data", ctypes.c_void_p),
        ("time_base", AVRational),
        ("start_time", ctypes.c_int64),
        ("duration", ctypes.c_int64),
        ("nb_frames", ctypes.c_int64),
        ("disposition", ctypes.c_int),
        ("discard", ctypes.c_int),          # enum AVDiscard
        ("sample_aspect_ratio", AVRational),
        ("metadata", ctypes.c_void_p),      # AVDictionary*
        ("avg_frame_rate", AVRational),
        # ... 后续字段不需要
    ]


# ── AVFormatContext ──
# 来自 avformat.h (FFmpeg 6.1)
# 字段顺序严格按照头文件定义
class AVFormatContext(ctypes.Structure):
    _fields_ = [
        ("av_class", ctypes.POINTER(AVClass)),
        ("iformat", ctypes.POINTER(AVInputFormat)),
        ("oformat", ctypes.POINTER(AVOutputFormat)),
        ("priv_data", ctypes.c_void_p),
        ("pb", ctypes.POINTER(AVIOContext)),
        ("ctx_flags", ctypes.c_int),
        ("nb_streams", ctypes.c_uint),
        ("streams", ctypes.POINTER(ctypes.POINTER(AVStream))),
        ("url", ctypes.c_char_p),
        ("start_time", ctypes.c_int64),
        ("duration", ctypes.c_int64),
        ("bit_rate", ctypes.c_int64),
        ("packet_size", ctypes.c_uint),
        ("max_delay", ctypes.c_int),
        ("flags", ctypes.c_int),
        # ... 后续字段不需要
    ]


# ── AVPacket ──
# 来自 avcodec.h (FFmpeg 6.1)
class AVPacket(ctypes.Structure):
    _fields_ = [
        ("buf", ctypes.POINTER(AVBufferRef)),
        ("pts", ctypes.c_int64),
        ("dts", ctypes.c_int64),
        ("data", ctypes.POINTER(ctypes.c_uint8)),
        ("size", ctypes.c_int),
        ("stream_index", ctypes.c_int),
        ("flags", ctypes.c_int),
        # ... 后续字段不需要
    ]


# ── AVFrame ──
# 来自 frame.h (FFmpeg 6.1)
# data 和 linesize 是最前面的字段
class AVFrame(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_uint8) * AV_NUM_DATA_POINTERS),
        ("linesize", ctypes.c_int * AV_NUM_DATA_POINTERS),
        ("extended_data", ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8))),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("nb_samples", ctypes.c_int),
        ("format", ctypes.c_int),
        ("key_frame", ctypes.c_int),
        ("pict_type", ctypes.c_int),        # enum AVPictureType
        ("sample_aspect_ratio", AVRational),
        ("pts", ctypes.c_int64),
        ("pkt_dts", ctypes.c_int64),
        ("time_base", AVRational),
        # ... 后续字段不需要
    ]


# ── AVCodecContext ──
# 来自 avcodec.h (FFmpeg 6.1)
# 字段顺序严格按照头文件
class AVCodecContext(ctypes.Structure):
    _fields_ = [
        ("av_class", ctypes.POINTER(AVClass)),
        ("log_level_offset", ctypes.c_int),
        ("codec_type", ctypes.c_int),       # enum AVMediaType
        ("codec", ctypes.POINTER(AVCodec)),
        ("codec_id", ctypes.c_int),         # enum AVCodecID
        ("codec_tag", ctypes.c_uint),
        ("priv_data", ctypes.c_void_p),
        ("internal", ctypes.POINTER(AVCodecInternal)),
        ("opaque", ctypes.c_void_p),
        ("bit_rate", ctypes.c_int64),
        ("bit_rate_tolerance", ctypes.c_int),
        ("global_quality", ctypes.c_int),
        ("compression_level", ctypes.c_int),
        ("flags", ctypes.c_int),
        ("flags2", ctypes.c_int),
        ("extradata", ctypes.POINTER(ctypes.c_uint8)),
        ("extradata_size", ctypes.c_int),
        ("time_base", AVRational),
        ("ticks_per_frame", ctypes.c_int),
        ("delay", ctypes.c_int),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("coded_width", ctypes.c_int),
        ("coded_height", ctypes.c_int),
        ("gop_size", ctypes.c_int),
        ("pix_fmt", ctypes.c_int),          # enum AVPixelFormat
        # ... 后续字段不需要
    ]
