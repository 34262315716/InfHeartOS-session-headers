from __future__ import annotations

from typing import Any, TYPE_CHECKING

from ..core.pricing import PriceAmount, PricingContext, PricingKey, PricingService, round_price
from ..image_tools.registry import ImageToolRegistry

if TYPE_CHECKING:
    from ..config.model_registry import ModelConfig


def build_pricing_context(
    model_name: str,
    model_config: "ModelConfig",
    params: dict[str, Any],
    batch_count: int,
) -> PricingContext:
    resolution = params.get(PricingKey.RESOLUTION) or "1K"
    return PricingContext(
        model_name=model_name,
        resolution=resolution,
        batch_count=batch_count,
        category=model_config.category if model_config else "",
        action=params.get("__action", model_config.default_action if model_config else "generate"),
        params=params,
    )


def calc_post_process_cost(post_process: str, resolution: str) -> int:
    if post_process == "None":
        return 0

    tool = ImageToolRegistry.get_post_process_tool(post_process)
    if not tool:
        return 0
    ctx = {PricingKey.RESOLUTION: resolution}
    return tool.cost(ctx) or 0


def compute_price(
    pricing_service: PricingService,
    model_name: str,
    model_config: "ModelConfig",
    params: dict[str, Any],
    batch_count: int,
    post_process: str,
) -> PriceAmount | None:
    pricing_context = build_pricing_context(model_name, model_config, params, batch_count).to_dict()
    price = pricing_service.resolve_model_price(model_name, pricing_context, model_config)
    if price is None:
        return None

    total = price * batch_count
    total += calc_post_process_cost(post_process, pricing_context[PricingKey.RESOLUTION]) * batch_count
    return round_price(total)
