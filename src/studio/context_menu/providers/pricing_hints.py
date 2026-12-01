"""Cost labels and hover lines for context-menu items that submit paid tasks.

``get_menu_items`` runs every frame while a menu is open, so the price lookups here are cached:
regenerate per history task (invalidated by the price table version and the selected channel),
generate-model on a short TTL because its default model is read from the agent config.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ...clients.client_pricing import compute_price
from ...config.model_registry import ModelRegistry
from ...core.common import GenerationType
from ...core.pricing import PriceAmount, PricingKey, PricingService, format_price
from ....i18n import _T
from ....logger import logger

if TYPE_CHECKING:
    from ...clients.history.history import StudioHistoryItem
    from ...studio import AIStudio


CostDisplay = Callable[[dict[str, str]], str]


@dataclass(frozen=True)
class CostHint:
    """``cost`` is the menu-label price ("" when unknown); ``tooltips`` are the hover lines."""

    cost: str
    tooltips: list[str]

    def cost_display(self) -> CostDisplay | None:
        cost = self.cost
        return (lambda _ctx: cost) if cost else None


def _price_text(price: PriceAmount | None) -> str:
    return format_price(price) if price is not None else ""


_REGENERATE_CACHE: dict[str, tuple[tuple[int, str, bool], str, str]] = {}
_REGENERATE_CACHE_LIMIT = 256


def _regenerate_price(item: StudioHistoryItem, registry: ModelRegistry, channel: str) -> tuple[str, str]:
    """(price, resolution) of resubmitting *item* the way ``regenerate_from_history`` would."""
    spec = item.spec
    key = (PricingService.get_instance().version, channel, bool(item.resolved_params))
    cached = _REGENERATE_CACHE.get(item.task_id)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]
    price = ""
    resolution = ""
    if registry.has_model(spec.model_name):
        try:
            params = dict(item.resolved_params) if item.resolved_params else spec.decoded_params()
            if spec.action:
                params.setdefault("__action", spec.action)
            resolution = str(params.get("resolution") or "1K")
            model_config = registry.get_model(spec.model_name)
            price = _price_text(compute_price(PricingService.get_instance(), spec.model_name, model_config,
                                              params, 1, "None"))
        except Exception:
            logger.debug("Regenerate price estimate failed", exc_info=True)
    if not price and item.estimated_cost is not None:
        price = format_price(item.estimated_cost)
    if len(_REGENERATE_CACHE) >= _REGENERATE_CACHE_LIMIT:
        _REGENERATE_CACHE.clear()
    _REGENERATE_CACHE[item.task_id] = (key, price, resolution)
    return price, resolution


def regenerate_hint(item: StudioHistoryItem) -> CostHint:
    spec = item.spec
    if not spec.is_valid():
        return CostHint("", [_T("Resubmit this task with the same model and parameters")])
    registry = ModelRegistry.get_instance()
    channel = registry.get_selected_channel(spec.model_name) if registry.has_model(spec.model_name) else ""
    channel = channel or spec.channel
    price, resolution = _regenerate_price(item, registry, channel)
    is_image = item.generation_type == GenerationType.IMAGE
    lines = [
        (_T("Image generation model: %s") if is_image else _T("Generation model: %s")) % spec.model_name,
        _T("Generation channel: %s") % (channel or _T("Default")),
    ]
    if is_image and resolution:
        lines.append(_T("Usage: 1 image at %s") % resolution)
    if price:
        lines.append(_T("Costs %s credits") % price)
    lines.append(_T("Resubmit this task with the same model and parameters"))
    return CostHint(price, lines)


_GENERATE_MODEL_TTL = 2.0
_generate_model_cache: tuple[float, str, str] | None = None


def generate_model_hint(app: AIStudio) -> CostHint:
    """Model and price ``add_generate_model_task`` would submit with right now."""
    global _generate_model_cache
    now = time.monotonic()
    cached = _generate_model_cache
    if cached is None or now - cached[0] > _GENERATE_MODEL_TTL:
        model_name, price = "", ""
        try:
            model_name, amount = app.client.generate_model_estimate()
            price = _price_text(amount)
        except Exception:
            logger.debug("Generate-model price estimate failed", exc_info=True)
        cached = _generate_model_cache = (now, model_name, price)
    _stamp, model_name, price = cached
    lines: list[str] = []
    if model_name:
        lines.append(_T("Generation model: %s") % model_name)
    if price:
        lines.append(_T("Costs %s credits") % price)
    lines.append(_T("Generate a 3D model from this image with the default model"))
    return CostHint(price, lines)


def menu_pricing_ctx(app: AIStudio) -> dict[str, str]:
    """Pricing context for tool items, matching what the tools submit with."""
    return {PricingKey.RESOLUTION: app.get_resolution()}
