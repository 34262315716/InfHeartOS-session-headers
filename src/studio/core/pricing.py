"""统一定价服务

将价格计算逻辑从 ModelRegistry / UniversalClient / ImageTool 等处
集中到一个独立的服务模块中, 做到:
- 单一数据源 (_pricing_table)
- 声明式定价规格 (PricingSpec)
- 开放扩展的上下文 (ctx: dict)
"""

from __future__ import annotations

import math
import mimetypes
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from typing import TYPE_CHECKING, Any, Dict, Protocol, runtime_checkable

from ...logger import logger
from .asset_list import MediaType

if TYPE_CHECKING:
    from ..config.model_config import ModelConfig

# 价格数值: Tripo 与旧目录是整数积分, DCC 新目录的 priceConfigJson 下发小数
PriceAmount = int | float
# priceConfigJson 里的单个取值(来自 JSON)
PriceTableValue = int | float | str | bool | list | dict | None
_VIDEO_TIER_KEY = re.compile(r"^(?:360P|480P|720P|768P|1080P|2K|4K)-(?:Vid-)?\d+s(?:-img)?$")


def price_amount(value: PriceTableValue) -> PriceAmount | None:
    """非负的有限数值才是价格; 布尔、字符串、NaN 等返回 None。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def round_price(value: PriceAmount | None) -> PriceAmount | None:
    """抹掉小数价格相乘/相加带出的浮点误差(0.1 × 3 → 0.3); 整数与 None 原样返回。"""
    return round(value, 6) if isinstance(value, float) else value


def format_price(value: PriceAmount) -> str:
    """整数原样显示; 小数最多保留 3 位并去掉末尾的 0, 同时抹掉批量相乘带出的浮点误差。"""
    if isinstance(value, int):
        return str(value)
    return f"{value:.3f}".rstrip("0").rstrip(".") or "0"


# ── 上下文 Key 常量 ──────────────────────────────────────────────


class PricingKey:
    """定价上下文的标准 key, 防止拼写错误"""

    RESOLUTION = "resolution"
    BATCH_COUNT = "batch_count"
    MODEL_NAME = "model_name"
    CATEGORY = "category"
    ACTION = "action"
    PARAMS = "params"
    MODEL_CONFIG = "model_config"


@dataclass(frozen=True)
class PricingContext:
    model_name: str = ""
    resolution: str = "1K"
    batch_count: int = 1
    category: str = ""
    action: str = ""
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data[PricingKey.RESOLUTION] = data.pop("resolution")
        data[PricingKey.BATCH_COUNT] = data.pop("batch_count")
        data[PricingKey.MODEL_NAME] = data.pop("model_name")
        data[PricingKey.CATEGORY] = data.pop("category")
        data[PricingKey.ACTION] = data.pop("action")
        data[PricingKey.PARAMS] = data.pop("params")
        return data


@runtime_checkable
class _TypedMediaItem(Protocol):
    """自带媒体类型的参考项(如 MediaAsset); 相机/帧渲染源此时 path 为空, 只能靠它判型。"""

    media_type: MediaType


def _media_type_of(item: object) -> MediaType | None:
    if isinstance(item, _TypedMediaItem):
        raw = item.media_type
    elif isinstance(item, dict):
        raw = item.get("media_type")
    else:
        return None
    try:
        return MediaType(raw)
    except ValueError:
        return None


def _source_value(value: object) -> str:
    """MediaSource enum instances and stored source strings as one plain value."""
    return str(getattr(value, "value", value) or "")


class ModelPricingResolver(ABC):
    @abstractmethod
    def resolve(self, service: "PricingService", model_name: str, ctx: Dict[str, Any]) -> PriceAmount | None:
        """根据模型和上下文解析单次价格。"""


class ResolutionTablePricingResolver(ModelPricingResolver):
    """兼容现有图片模型的按分辨率查表逻辑。

    价格表有 ``auto`` 键且比例选了 auto 时按该键计价(Tripo chat_image 的 size=auto 固定按 2K 档收费),
    没有该键时仍按所选分辨率。
    """

    AUTO_SIZE_PRICE_KEY = "auto"

    def resolve(self, service: "PricingService", model_name: str, ctx: Dict[str, Any]) -> PriceAmount | None:
        params = ctx.get(PricingKey.PARAMS) or {}
        # 与图像构建器一致: 未填比例也按 auto 提交
        aspect_ratio = str(params.get("aspect_ratio", params.get("size")) or self.AUTO_SIZE_PRICE_KEY)
        if aspect_ratio.lower() == self.AUTO_SIZE_PRICE_KEY:
            auto_price = service.lookup_price_exact(model_name, self.AUTO_SIZE_PRICE_KEY)
            if auto_price is not None:
                return auto_price
        resolution = ctx.get(PricingKey.RESOLUTION, "1K")
        return service.lookup_price(model_name, resolution)


class TripoMultiviewPricingResolver(ModelPricingResolver):
    """Fixed per-task pricing for Tripo single-image generation routes."""

    def resolve(self, service: "PricingService", model_name: str, ctx: dict) -> PriceAmount | None:
        config = ctx.get(PricingKey.MODEL_CONFIG)
        defaults = config.pricing.get("defaults", {}) if config is not None else {}
        return service.lookup_price_value(
            model_name, keys=("base", "generate", "default", "price"), default=defaults.get("base", 10)
        )


class TripoModelPricingResolver(ModelPricingResolver):
    """Tripo 3D 模型仅使用插件本地定价, 不读取 DCC 价格表。

    规则：基础值 + 纹理/高清纹理加价 + 可选几何加价
    (quad / smartLowPoly / generateParts / geometryQualityDetailed)。
    yaml ``pricing.defaults`` 声明各模型的 Tripo 积分, 缺键时由本地类常量兜底。
    """

    # Tripo 积分(https://developers.tripo3d.ai/zh/pricing): H 系列图片转 3D 无贴图 20, 标准贴图 +10,
    # 附加项叠加在基础积分上
    DEFAULT_BASE_PRICE = 20
    DEFAULT_TEXTURE_PRICE = 10
    DEFAULT_DETAILED_TEXTURE_PRICE = 10
    DEFAULT_QUAD_PRICE = 5
    DEFAULT_SMART_LOW_POLY_PRICE = 10
    DEFAULT_GENERATE_PARTS_PRICE = 20
    DEFAULT_DETAILED_GEOMETRY_PRICE = 20

    def resolve(self, service: "PricingService", model_name: str, ctx: dict) -> PriceAmount | None:
        params = ctx.get(PricingKey.PARAMS, {}) or {}
        defaults = self._declared_defaults(ctx.get(PricingKey.MODEL_CONFIG))
        texture_type = str(params.get("texture_type", "Default") or "Default")
        texture_quality = str(params.get("texture_quality", "standard") or "standard")
        geometry_quality = str(params.get("geometry_quality", "") or "")

        if params.get("input_mode") == "Text":
            total = defaults.get("textBase")
            if total is None:
                return None
        else:
            total = defaults.get("base", self.DEFAULT_BASE_PRICE)
        texture_enabled = texture_type != "Disable"
        if texture_enabled:
            total += defaults.get("texture", self.DEFAULT_TEXTURE_PRICE)
            if texture_quality == "detailed":
                total += defaults.get("textureHighQuality", self.DEFAULT_DETAILED_TEXTURE_PRICE)
        if params.get("quad"):
            total += defaults.get("quad", self.DEFAULT_QUAD_PRICE)
        if params.get("smart_low_poly"):
            total += defaults.get("smartLowPoly", self.DEFAULT_SMART_LOW_POLY_PRICE)
        if params.get("generate_parts"):
            total += defaults.get("generateParts", self.DEFAULT_GENERATE_PARTS_PRICE)
        if geometry_quality == "detailed":
            total += defaults.get("geometryQualityDetailed", self.DEFAULT_DETAILED_GEOMETRY_PRICE)
        return total

    @staticmethod
    def _declared_defaults(model_config: "ModelConfig | None") -> dict[str, PriceAmount]:
        """yaml ``pricing.defaults`` 里声明的数值价格; 没有声明时为空。"""
        declared = model_config.pricing.get("defaults") if model_config is not None else None
        if not isinstance(declared, dict):
            return {}
        return {key: amount for key, value in declared.items() if (amount := price_amount(value)) is not None}


def precharge_tier_seconds(seconds: float, minimum: int = 6) -> int:
    """预扣档位秒数: 计费时长向上取整到 3 秒档, 最短 ``minimum`` 秒(默认 6)。

    非有限值或负数按 0 处理, 因此结果下限始终是 ``minimum``。后端新增的
    ``{resolution}-{N}s`` / ``{resolution}-Vid-{N}s`` 平价格键即按此档位选择。
    """
    if not math.isfinite(seconds) or seconds < 0:
        seconds = 0.0
    return max(minimum, math.ceil(seconds / 3.0) * 3)


class FixedVideoPricingResolver(ModelPricingResolver):
    """Catalog price for one fixed-duration video, without duration bucketing."""

    def resolve(self, service: PricingService, model_name: str, ctx: dict) -> PriceAmount | None:
        params = ctx.get(PricingKey.PARAMS) or {}
        config = ctx[PricingKey.MODEL_CONFIG]
        definition = config.get_parameter("resolution") or {}
        resolution = params.get("resolution") or ctx.get(PricingKey.RESOLUTION) or definition.get("default")
        key = str(resolution) if definition else "base"
        return service.lookup_price_exact(model_name, key)


@dataclass(frozen=True)
class VideoBillingFacts:
    """What one video request bills, before a resolver maps it onto its model's SKUs."""

    resolution: str
    output_seconds: float
    clip_seconds: float  # materialized reference clips
    frame_range_seconds: float  # frame-range references that are not rendered yet
    has_reference_video: bool

    @property
    def price_key(self) -> str:
        return f"{self.resolution}-Vid" if self.has_reference_video else self.resolution

    @property
    def reference_seconds(self) -> float:
        return self.clip_seconds + self.frame_range_seconds


class SD2PricingResolver(ModelPricingResolver):
    """Seedance2 视频模型定价。"""

    # 最短的预扣档: 输出最短 4 秒的模型从 6 秒档起, 输出更短的模型在子类里放宽。
    MIN_TIER_SECONDS = 6

    def resolve(self, service: PricingService, model_name: str, ctx: dict) -> PriceAmount | None:
        inputs = self._billing_inputs(ctx)
        if inputs is None:
            return None
        key, seconds = inputs
        params = ctx.get(PricingKey.PARAMS, {}) or {}
        tier = precharge_tier_seconds(seconds, self.MIN_TIER_SECONDS)
        tier_key = self._tier_key(key, tier, ctx.get(PricingKey.MODEL_CONFIG), params)
        # New clients must never quote a legacy cap, even when no SKU tiers exist.
        return service.lookup_price_exact(model_name, tier_key)

    def estimate(self, service: PricingService, model_name: str, ctx: dict) -> PriceAmount | None:
        """Estimate settlement separately from the exact precharge used for authorization.

        The catalog exposes rounded integer SKUs, not authoritative second rates.
        Use the longest matching base SKU to reduce its rounding error, then bill
        the unbucketed local duration and the actual extra image count. The backend
        uses IMM duration and only refunds: when the selected precharge exists, the
        final wallet debit cannot exceed it. A complete tier series that merely ends
        below the local duration is billed at its marginal rate instead of hiding
        the estimate. Never infer a rate from legacy caps or ``-img`` SKUs.
        """
        inputs = self._billing_inputs(ctx)
        if inputs is None:
            return None
        key, seconds = inputs
        params = ctx.get(PricingKey.PARAMS, {}) or {}
        model_config = ctx.get(PricingKey.MODEL_CONFIG)
        window = service.video_tier_window(model_name, key)
        extra = self._extra_image_cost(service, model_name, model_config, params)
        if window is None or extra is None:
            return None
        tier = precharge_tier_seconds(seconds, self.MIN_TIER_SECONDS)
        tier_key = self._tier_key(key, tier, model_config, params)
        precharge = service.lookup_price_exact(model_name, tier_key)
        amount = Decimal(str(window[1])) * Decimal(str(seconds)) + Decimal(str(extra))
        if precharge is not None:
            amount = min(amount, Decimal(str(precharge)))
        elif not self._can_extrapolate(window, tier, model_config):
            return None
        return float(amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

    def _can_extrapolate(self, window: tuple[int, PriceAmount], tier: int,
                         model_config: ModelConfig | None) -> bool:
        """Let a display estimate pass the last SKU only for a complete series.

        The largest sample must reach the model's configured output maximum.
        Otherwise a missing tier means the catalog is incomplete rather than
        merely shorter than a locally billable duration.
        """
        max_duration = self._param_max(model_config, "duration")
        return max_duration is not None and tier > window[0] and window[0] >= max_duration

    def _extra_image_cost(self, service: PricingService, model_name: str,
                          model_config: ModelConfig | None, params: dict) -> PriceAmount | None:
        return 0

    def _billing_inputs(self, ctx: dict) -> tuple[str, float] | None:
        facts = self._billing_facts(ctx)
        if facts is None:
            return None
        seconds = facts.output_seconds + facts.clip_seconds + facts.frame_range_seconds
        if not math.isfinite(seconds) or seconds <= 0:
            return None
        return facts.price_key, seconds

    def _billing_facts(self, ctx: dict) -> VideoBillingFacts | None:
        """Read what the request bills; None while a reference video's duration is unknown."""
        params = ctx.get(PricingKey.PARAMS, {}) or {}
        model_config = ctx.get(PricingKey.MODEL_CONFIG)
        resolution = str(params.get(PricingKey.RESOLUTION) or ctx.get(PricingKey.RESOLUTION))
        duration = self._as_float(params.get("duration"), self._param_default(model_config, "duration", 0))

        video_paths: list[str] = []
        frame_range_seconds = 0.0
        if self._multi_source_active(model_config, params):
            references = self._video_references(params)
            if references is None:
                return None
            video_paths, frame_range_seconds = references
        reference_duration = self._reference_video_duration(video_paths)
        if reference_duration is None:
            return None
        return VideoBillingFacts(
            resolution=resolution,
            output_seconds=duration,
            clip_seconds=reference_duration,
            frame_range_seconds=frame_range_seconds,
            has_reference_video=bool(video_paths or frame_range_seconds),
        )

    def _video_references(self, params: dict[str, Any]) -> tuple[list[str], float] | None:
        """Separate materialized videos from frame-range sources billed as video.

        A frame-range source has no rendered MP4 yet, but its configured range
        already fixes the billable duration. Any other pathless video keeps the
        duration unknown, so the quote never falls back to image-only SKUs.
        """
        media = params.get("multi_source_media") or []
        media = [media] if isinstance(media, str) else media
        frame_range_seconds = 0.0
        found_frame_range = False
        for item in media:
            if _media_type_of(item) != MediaType.VIDEO or self._path(item):
                continue
            duration = self._frame_range_duration(item)
            if duration is None:
                return None
            frame_range_seconds += duration
            found_frame_range = True
        paths = self._video_paths(params)
        if found_frame_range:
            return paths, frame_range_seconds
        # Submission params materialize paths and keep virtual sources only in
        # the render-source info for the same parameter.
        for item in self._render_source_media(params):
            if _media_type_of(item) != MediaType.VIDEO:
                continue
            duration = self._frame_range_duration(item)
            if duration is None:
                return None
            frame_range_seconds += duration
        return paths, frame_range_seconds

    def _frame_range_duration(self, item: object) -> float | None:
        """Billable seconds of an unrendered video-frame-range reference.

        Frames-mode sources follow the live scene FPS, matching the clip the
        renderer will materialize; the stored duration is the fallback.
        """
        if _source_value(self._field(item, "source_type")) != "video_frame_range":
            return None
        duration = self._as_float(self._field(item, "duration_seconds"), 0.0)
        mode = str(self._field(item, "frame_range_mode") or "").strip().lower()
        if mode == "time":
            return duration if duration > 0 else None
        fps = self._scene_fps()
        if fps is None:
            return duration if duration > 0 else None
        start = self._as_float(self._field(item, "frame_start"), 0.0)
        end = self._as_float(self._field(item, "frame_end"), 0.0)
        return (abs(end - start) + 1.0) / fps

    def _render_source_media(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        by_param = params.get("__render_source_info_by_param")
        info = by_param.get("multi_source_media") if isinstance(by_param, dict) else None
        if not isinstance(info, dict):
            info = params.get("__render_source_info")
        sources = info.get("render_sources") if isinstance(info, dict) else None
        if not isinstance(sources, list):
            return []
        return [source for source in sources if isinstance(source, dict)]

    @staticmethod
    def _field(item: object, name: str) -> object:
        if isinstance(item, dict):
            return item.get(name)
        return getattr(item, name, None)

    @staticmethod
    def _scene_fps() -> float | None:
        try:
            import bpy  # Blender-only; keeps pricing importable in pure-Python tests

            render = bpy.context.scene.render
            fps = float(render.fps) / float(render.fps_base)
        except Exception:
            return None
        return fps if math.isfinite(fps) and fps > 0 else None

    def _tier_key(self, key: str, tier: int, model_config: ModelConfig | None, params: dict) -> str:
        return f"{key}-{tier}s"

    def _as_float(self, value: Any, default: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            try:
                return float(default)
            except (TypeError, ValueError):
                return 0.0

    def _param(self, model_config: Any, name: str) -> dict[str, Any] | None:
        if model_config is None:
            return None
        get_parameter = getattr(model_config, "get_parameter", None)
        return get_parameter(name) if callable(get_parameter) else None

    def _param_default(self, model_config: Any, name: str, default: Any = None) -> Any:
        param = self._param(model_config, name)
        return param.get("default", default) if isinstance(param, dict) else default

    def _param_max(self, model_config: Any, name: str) -> float | None:
        param = self._param(model_config, name)
        value = param.get("max") if isinstance(param, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        maximum = float(value)
        return maximum if math.isfinite(maximum) and maximum > 0 else None

    def _multi_source_active(self, model_config: Any, params: dict[str, Any]) -> bool:
        param = self._param(model_config, "multi_source_media")
        visible_when = param.get("visible_when") if isinstance(param, dict) else None
        if not isinstance(param, dict):
            return True
        if not isinstance(visible_when, dict):
            return True
        for key, expected in visible_when.items():
            actual = params.get(key, self._param_default(model_config, key))
            if str(actual) != str(expected):
                return False
        return True

    def _video_paths(self, params: dict[str, Any]) -> list[str]:
        media = params.get("multi_source_media") or []
        media = [media] if isinstance(media, str) else media
        return [path for path in (self._path(item) for item in media) if path and self._is_video_path(path)]

    def _path(self, value: Any) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            return str(value.get("path") or "")
        return str(getattr(value, "path", "") or "")

    def _is_video_path(self, path: str) -> bool:
        try:
            from .asset_list import MediaType
            from .media_asset import infer_media_type

            return infer_media_type(path) == MediaType.VIDEO
        except Exception:
            return path.lower().endswith(".mp4")

    def _reference_video_duration(self, paths: list[str]) -> float | None:
        if not paths:
            return 0.0
        try:
            from ...utils.mp4_info import get_mp4_info
        except Exception:
            logger.warning("MP4 info reader unavailable for SD2 pricing")
            return None

        total = 0.0
        for path in paths:
            try:
                total += max(get_mp4_info(path).duration, 0.0)
            except Exception as exc:
                logger.warning("Unable to read SD2 reference video duration: %s (%s)", path, exc)
                return None
        return total

    def _lookup_price(self, service: "PricingService", model_name: str, key: str) -> PriceAmount | None:
        entry = service._pricing_table.get(model_name)
        if isinstance(entry, dict):
            return price_amount(entry.get(key))
        return service.lookup_price(model_name, key)


class MiniMaxVideoPricingResolver(SD2PricingResolver):
    """MiniMax-H3 视频定价。

    超出 5 张参考图时选择完整的 ``-img`` 预扣档。``refImage`` 是成功后
    的实扣单价, 不再叠加到预扣档上。首尾帧模式的两张图同样计入参考图。
    目录下发 ``freeRefImages`` 时免费张数以目录为准。
    """

    FREE_REFERENCE_IMAGES = 5

    def _extra_image_cost(self, service: PricingService, model_name: str,
                          model_config: ModelConfig | None, params: dict) -> PriceAmount | None:
        free = self._free_reference_images(model_config)
        count = max(0, self._reference_image_count(model_config, params) - free)
        if not count:
            return 0
        price = service.lookup_price_exact(model_name, "refImage")
        return round_price(price * count) if price is not None else None

    def _tier_key(self, key: str, tier: int, model_config: ModelConfig | None, params: dict) -> str:
        free = self._free_reference_images(model_config)
        suffix = "-img" if self._reference_image_count(model_config, params) > free else ""
        return f"{key}-{tier}s{suffix}"

    def _free_reference_images(self, model_config: ModelConfig | None) -> int:
        declared = model_config.pricing.get("free_reference_images") if model_config is not None else None
        if isinstance(declared, bool) or not isinstance(declared, int) or declared < 0:
            return self.FREE_REFERENCE_IMAGES
        return declared

    def _reference_image_count(self, model_config: ModelConfig | None, params: dict) -> int:
        key = "multi_source_media" if self._multi_source_active(model_config, params) else "start_end_frames"
        media = params.get(key)
        if isinstance(media, str):
            media = [media]
        if not isinstance(media, Iterable):
            return 0
        return sum(1 for item in media if self._is_image_item(item))

    def _is_image_item(self, item: object) -> bool:
        """MediaAsset 按自带 media_type 计数(相机/帧渲染源 path 为空), 纯路径再按后缀推断。"""
        media_type = _media_type_of(item)
        if media_type is not None:
            return media_type == MediaType.IMAGE
        return self._is_image_path(self._path(item))

    @staticmethod
    def _is_image_path(path: str) -> bool:
        """非视频/音频的参考素材都按图片计数(与 infer_media_type 的 mimetypes 回退口径一致)。"""
        mime_type = mimetypes.guess_type(path)[0] or ""
        return bool(path) and not mime_type.startswith(("video/", "audio/"))


class MiniMaxH3MaxPricingResolver(MiniMaxVideoPricingResolver):
    """MiniMax-H3-Max 视频定价。

    与 MiniMax-H3 的差异: 前 2 张参考图免费; 只按输出时长选档, 参考视频不并入计费时长。
    有参考视频时走 ``-Vid`` 档, 它比同时长的普通档多出一笔固定预扣; 成功后参考视频按
    实际时长和独立单价结算。目录不下发这个单价, 预估时把那笔固定预扣视为参考视频
    合计上限(15s)的整段费用反推。
    """

    FREE_REFERENCE_IMAGES = 2
    REFERENCE_VIDEO_PRECHARGE_SECONDS = 15

    def estimate(self, service: PricingService, model_name: str, ctx: dict) -> PriceAmount | None:
        """Bill output and reference seconds at their own rates, capped by the selected precharge."""
        facts = self._output_facts(ctx)
        if facts is None:
            return None
        params = ctx.get(PricingKey.PARAMS, {}) or {}
        model_config = ctx.get(PricingKey.MODEL_CONFIG)
        tier = precharge_tier_seconds(facts.output_seconds, self.MIN_TIER_SECONDS)
        tier_key = self._tier_key(facts.price_key, tier, model_config, params)
        precharge = service.lookup_price_exact(model_name, tier_key)
        window = service.video_tier_window(model_name, facts.resolution)
        extra = self._extra_image_cost(service, model_name, model_config, params)
        reference = self._reference_video_cost(service, model_name, facts)
        if precharge is None or window is None or extra is None or reference is None:
            return None
        amount = (Decimal(str(window[1])) * Decimal(str(facts.output_seconds))
                  + Decimal(str(extra)) + Decimal(str(reference)))
        amount = min(amount, Decimal(str(precharge)))
        return float(amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

    def _billing_inputs(self, ctx: dict) -> tuple[str, float] | None:
        facts = self._output_facts(ctx)
        return (facts.price_key, facts.output_seconds) if facts is not None else None

    def _output_facts(self, ctx: dict) -> VideoBillingFacts | None:
        facts = self._billing_facts(ctx)
        if facts is None or not math.isfinite(facts.output_seconds) or facts.output_seconds <= 0:
            return None
        return facts

    def _reference_video_cost(self, service: PricingService, model_name: str,
                              facts: VideoBillingFacts) -> PriceAmount | None:
        if not facts.has_reference_video:
            return 0
        rate = self._reference_video_rate(service, model_name, facts.resolution)
        return rate * facts.reference_seconds if rate is not None else None

    def _reference_video_rate(self, service: PricingService, model_name: str, resolution: str) -> float | None:
        """Second rate implied by the flat part of the longest ``-Vid`` tier."""
        window = service.video_tier_window(model_name, resolution)
        if window is None:
            return None
        plain = service.lookup_price_exact(model_name, f"{resolution}-{window[0]}s")
        with_video = service.lookup_price_exact(model_name, f"{resolution}-Vid-{window[0]}s")
        if plain is None or with_video is None or with_video < plain:
            return None
        return (with_video - plain) / self.REFERENCE_VIDEO_PRECHARGE_SECONDS


class Seedance25FlashPricingResolver(SD2PricingResolver):
    """Seedance 2.5 Flash 视频定价。

    与 Seedance 2.5 的差异: 只按输出时长选档, 参考视频不并入选档时长。有参考视频时走
    ``-Vid`` 档, 它按输出时长加参考视频合计上限(30s)乘带视频秒价预扣; 成功后按带视频
    秒价乘输出与参考视频实际总秒数结算。目录不下发这个秒价, 预估时从最长的 ``-Vid`` 档反推。
    """

    REFERENCE_VIDEO_PRECHARGE_SECONDS = 30

    def estimate(self, service: PricingService, model_name: str, ctx: dict) -> PriceAmount | None:
        """Bill output plus reference seconds at the route's second rate, capped by the selected precharge."""
        facts = self._output_facts(ctx)
        if facts is None:
            return None
        params = ctx.get(PricingKey.PARAMS, {}) or {}
        tier = precharge_tier_seconds(facts.output_seconds, self.MIN_TIER_SECONDS)
        tier_key = self._tier_key(facts.price_key, tier, ctx.get(PricingKey.MODEL_CONFIG), params)
        precharge = service.lookup_price_exact(model_name, tier_key)
        rate = self._second_rate(service, model_name, facts)
        if precharge is None or rate is None:
            return None
        seconds = facts.output_seconds + facts.reference_seconds
        amount = min(Decimal(str(rate)) * Decimal(str(seconds)), Decimal(str(precharge)))
        return float(amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

    def _billing_inputs(self, ctx: dict) -> tuple[str, float] | None:
        facts = self._output_facts(ctx)
        return (facts.price_key, facts.output_seconds) if facts is not None else None

    def _output_facts(self, ctx: dict) -> VideoBillingFacts | None:
        facts = self._billing_facts(ctx)
        if facts is None or not math.isfinite(facts.output_seconds) or facts.output_seconds <= 0:
            return None
        return facts

    def _second_rate(self, service: PricingService, model_name: str,
                     facts: VideoBillingFacts) -> PriceAmount | None:
        """Longest SKU rate of the route; a ``-Vid`` SKU also precharges the full reference allowance."""
        window = service.video_tier_window(model_name, facts.price_key)
        if window is None:
            return None
        tier_seconds, rate = window
        if not facts.has_reference_video:
            return rate
        return rate * tier_seconds / (tier_seconds + self.REFERENCE_VIDEO_PRECHARGE_SECONDS)


class MuseVideoPricingResolver(SD2PricingResolver):
    """Muse Video 视频定价。

    只有输出时长计费, 参考图不加价。输出最短 2 秒, 预扣按输出秒数向上取 3 秒档,
    所以最短档是 3 秒; 成功后按实际输出秒数结算。
    """

    MIN_TIER_SECONDS = 3


class GeminiOmniVideoPricingResolver(SD2PricingResolver):
    """Gemini Omni 1.2 Flash 视频定价。

    只有输出时长计费, 参考图与首尾帧不加价。输出最短 3 秒, 预扣按输出秒数向上取 3 秒档,
    所以最短档是 3 秒; 成功后按实际输出秒数结算。
    """

    MIN_TIER_SECONDS = 3


# ── PricingService 单例 ──────────────────────────────────────────


class PricingService:
    """定价服务 (单例)

    职责:
    - 持有后端动态定价表 (唯一数据源)
    - 提供统一的价格计算入口
    """

    _instance = None

    def __init__(self):
        self._pricing_table: Dict[str, Any] = {}
        self._video_rate_cache: dict[tuple[str, str], tuple[int, PriceAmount] | None] = {}
        self._version = 0  # 价格表版本, 每次更新自增, 供消费方做缓存失效
        self._resolver_registry: Dict[str, ModelPricingResolver] = {
            "ResolutionTablePricingResolver": ResolutionTablePricingResolver(),
            "TripoModelPricingResolver": TripoModelPricingResolver(),
            "TripoMultiviewPricingResolver": TripoMultiviewPricingResolver(),
            "SD2PricingResolver": SD2PricingResolver(),
            "FixedVideoPricingResolver": FixedVideoPricingResolver(),
            "MiniMaxVideoPricingResolver": MiniMaxVideoPricingResolver(),
            "MiniMaxH3MaxPricingResolver": MiniMaxH3MaxPricingResolver(),
            "Seedance25FlashPricingResolver": Seedance25FlashPricingResolver(),
            "MuseVideoPricingResolver": MuseVideoPricingResolver(),
            "GeminiOmniVideoPricingResolver": GeminiOmniVideoPricingResolver(),
        }

    @classmethod
    def get_instance(cls) -> "PricingService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @property
    def version(self) -> int:
        """价格表版本号, 价格表变化时自增, 供 UniversalClient.calc_price 失效缓存。"""
        return self._version

    def update_from_backend(self, pricing_data: Dict[str, Any]) -> None:
        """由 Account.fetch_model_list() 注入后端定价数据

        pricing_data 结构: {model_name: price_config}
        """
        self._pricing_table = pricing_data
        self._video_rate_cache.clear()
        self._version += 1
        logger.info(f"Pricing data updated: {len(self._pricing_table)} models")

    def set_model_pricing(self, model_name: str, price_config: Dict[str, Any]) -> None:
        """更新单个模型的价格表(用于运行时渠道切换)。"""
        self._pricing_table[model_name] = deepcopy(price_config)
        self._video_rate_cache.clear()
        self._version += 1

    def calc_price(self, model_name: str, resolution: str = "1K") -> PriceAmount:
        """兼容旧调用的单次价格查询。"""
        price = self.lookup_price(model_name, resolution)
        return price if price is not None else 9999999

    def lookup_price(self, model_name: str, key: str | None = None) -> PriceAmount | None:
        """从后端价格表中解析价格。

        兼容几种常见结构(价格可以是整数积分或小数)：
        - resolution -> 数值
        - action/default/price -> 数值
        - 数值
        """
        entry = self._pricing_table.get(model_name)
        if entry is None:
            return None
        if not isinstance(entry, dict):
            return price_amount(entry)

        if key is not None:
            value = price_amount(entry.get(key))
            if value is not None:
                return value

        for fallback_key in ("default", "price", "base", "basePrice"):
            value = price_amount(entry.get(fallback_key))
            if value is not None:
                return value

        for raw in entry.values():
            value = price_amount(raw)
            if value is not None:
                return value
        return None

    def lookup_price_exact(self, model_name: str, key: str) -> PriceAmount | None:
        """仅按精确键查价, 不做 default/base 回退。

        用于附加项(纹理/quad/smartLowPoly 等)查价:
        回退到 base 会把加价项错误地算成基础价。
        数值条目视作 {"base": 价格}。
        """
        entry = self._pricing_table.get(model_name)
        if price_amount(entry) is not None:
            entry = {"base": entry}
        if isinstance(entry, dict):
            return price_amount(entry.get(key))
        return None

    def has_video_precharge_tiers(self, model_name: str) -> bool:
        """A partially populated tier catalog must not fall back to legacy cap keys."""
        entry = self._pricing_table.get(model_name)
        return isinstance(entry, dict) and any(_VIDEO_TIER_KEY.fullmatch(key) for key in entry)

    def estimate_video_second_price(self, model_name: str, prefix: str) -> PriceAmount | None:
        """Approximate a second rate from the longest plain SKU of the selected route.

        Integer SKU rounding loses precision; e.g. 4K-15s=1205 implies about
        80.333/s, while the documented rate is 80.3/s. This is display-only and
        must never replace the exact precharge or a historical settled amount.
        """
        window = self.video_tier_window(model_name, prefix)
        return window[1] if window is not None else None

    def video_tier_window(self, model_name: str, prefix: str) -> tuple[int, PriceAmount] | None:
        """Longest plain SKU tier for the route and its inferred second rate.

        The tier ceiling lets the settlement estimate tell a complete series
        that is merely shorter than the local duration from an incomplete
        catalog, without ever treating a legacy cap as a current price.
        """
        cache_key = model_name, prefix
        if cache_key in self._video_rate_cache:
            return self._video_rate_cache[cache_key]
        longest, window = 0, None
        entry = self._pricing_table.get(model_name)
        if isinstance(entry, dict):
            for key, raw in entry.items():
                if not key.startswith(prefix + "-") or key.endswith("-img") or not _VIDEO_TIER_KEY.fullmatch(key):
                    continue
                seconds_text = key[len(prefix) + 1:-1]
                if not seconds_text.isdigit():
                    continue
                seconds = int(seconds_text)
                amount = price_amount(raw)
                if seconds > longest and seconds >= 6 and seconds % 3 == 0 and amount is not None:
                    longest, window = seconds, (seconds, amount / seconds)
        self._video_rate_cache[cache_key] = window
        return window

    def estimate_video_price(self, model_name: str, ctx: dict, model_config: ModelConfig) -> PriceAmount | None:
        resolver = self._resolver_registry.get(model_config.pricing.get("resolver"))
        if isinstance(resolver, FixedVideoPricingResolver):
            return resolver.resolve(self, model_name, {**ctx, PricingKey.MODEL_CONFIG: model_config})
        if not isinstance(resolver, SD2PricingResolver):
            return None
        return resolver.estimate(self, model_name, {**ctx, PricingKey.MODEL_CONFIG: model_config})

    def lookup_price_value(
        self,
        model_name: str,
        keys: tuple[str, ...],
        default: PriceAmount,
    ) -> PriceAmount:
        for key in keys:
            value = self.lookup_price_exact(model_name, key)
            if value is not None:
                return value
        return default

    def register_resolver(self, name: str, resolver: ModelPricingResolver) -> None:
        self._resolver_registry[name] = resolver

    def resolve_model_price(self, model_name: str, ctx: Dict[str, Any], model_config=None) -> PriceAmount | None:
        if model_config is None:
            try:
                from ..config.model_registry import ModelRegistry

                model_config = ModelRegistry.get_instance().get_model(model_name)
            except Exception:
                model_config = None

        pricing_cfg = getattr(model_config, "pricing", None) or {}
        price_key = pricing_cfg.get("price_key")
        if price_key:
            return round_price(self.lookup_price_exact(model_name, price_key))
        resolver_name = pricing_cfg.get("resolver") or "ResolutionTablePricingResolver"
        resolver = self._resolver_registry.get(resolver_name)
        if not resolver:
            logger.warning("Pricing resolver not found: %s", resolver_name)
            resolver = self._resolver_registry["ResolutionTablePricingResolver"]
        if model_config is not None:
            ctx = dict(ctx)
            ctx[PricingKey.MODEL_CONFIG] = model_config
        return round_price(resolver.resolve(self, model_name, ctx))

    def calc_batch_price(
        self,
        model_name: str,
        resolution: str,
        batch_count: int,
    ) -> PriceAmount | None:
        """含批次的价格计算"""
        unit = self.resolve_model_price(
            model_name,
            {
                PricingKey.RESOLUTION: resolution,
                PricingKey.BATCH_COUNT: batch_count,
            },
        )
        return unit * batch_count if unit is not None else None


# ── PricingSpec 声明式定价 ───────────────────────────────────────


class PricingSpec(ABC):
    """定价规格基类

    子类通过 resolve / display 两个方法声明自己的定价逻辑,
    每个 PricingSpec 按需从 ctx: dict 中获取所需的运行时上下文.
    """

    @abstractmethod
    def resolve(self, service: PricingService, ctx: Dict[str, Any]) -> PriceAmount | None:
        """计算价格数值"""

    @abstractmethod
    def display(self, service: PricingService, ctx: Dict[str, Any]) -> str:
        """格式化为 UI 显示文本"""


@dataclass(frozen=True)
class FixedPricing(PricingSpec):
    """固定价格 (如 RemoveBackground -> 3)"""

    price: int

    def resolve(self, service, ctx) -> int | None:
        return self.price

    def display(self, service, ctx) -> str:
        return str(self.price)


@dataclass(frozen=True)
class RangePricing(PricingSpec):
    """范围价格 (如 EditImage -> 0~2)"""

    min_price: int
    max_price: int

    def resolve(self, service, ctx) -> int | None:
        return self.max_price

    def display(self, service, ctx) -> str:
        return f"{self.min_price}-{self.max_price}"


@dataclass(frozen=True)
class ModelPricing(PricingSpec):
    """基于模型的动态价格 (如 ExtractLineart -> 查 NanoBanana2 的表)"""

    model_name: str

    def resolve(self, service, ctx) -> PriceAmount | None:
        return service.resolve_model_price(self.model_name, ctx)

    def display(self, service, ctx) -> str:
        price = self.resolve(service, ctx)
        return format_price(price) if price is not None else "?"


@dataclass(frozen=True)
class FreePricing(PricingSpec):
    """免费"""

    def resolve(self, service, ctx) -> int | None:
        return 0

    def display(self, service, ctx) -> str:
        return ""
