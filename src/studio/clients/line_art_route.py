"""Channel-specific extraction quotes and scoped submission routing."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..config.backend_models import BackendModelChannel
from ..config.model_config import ModelConfig
from ..config.model_registry import ModelRegistry
from ..core.pricing import ModelPricing, PriceAmount, PricingService
from ...i18n import _T

if TYPE_CHECKING:
    from ..studio import AIStudio


LINE_ART_RESOLUTION = "1K"


@dataclass
class _ChannelQuote:
    registry: ModelRegistry
    base_config: ModelConfig
    channel: BackendModelChannel
    config: ModelConfig
    pricing: PricingService


_channel_quotes: dict[tuple[str, str], _ChannelQuote] = {}


def extraction_channel(model_name: str, channel_name: str) -> str:
    return channel_name or ModelRegistry.get_instance().get_selected_channel(model_name)


@dataclass(frozen=True)
class LineArtPricing(ModelPricing):
    channel_name: str = ""

    def resolve(self, service: PricingService, ctx: dict) -> PriceAmount | None:
        # Extraction always submits one 1K image with Auto aspect ratio. The
        # active video/image panel's batch, size and aspect ratio do not apply.
        ctx = {"resolution": LINE_ART_RESOLUTION, "batch_count": 1,
               "params": {"aspect_ratio": "Auto"}}
        if not self.channel_name:
            return super().resolve(service, ctx)
        registry = ModelRegistry.get_instance()
        channel = registry.get_channel(self.model_name, self.channel_name)
        if channel is None:
            return None
        try:
            base_config = registry.get_model(self.model_name)
            key = (self.model_name, self.channel_name)
            cached = _channel_quotes.get(key)
            if (cached is None or cached.registry is not registry
                    or cached.base_config is not base_config or cached.channel is not channel):
                config = registry.get_channel_model(self.model_name, self.channel_name)
                pricing = PricingService()
                pricing.set_model_pricing(self.model_name, channel.price_config)
                cached = _ChannelQuote(registry, base_config, channel, config, pricing)
                _channel_quotes[key] = cached
        except ValueError:
            return None
        return cached.pricing.resolve_model_price(self.model_name, ctx, cached.config)


@contextmanager
def line_art_route(app: AIStudio, model_name: str, channel_name: str) -> Iterator[None]:
    registry = app.model_registry
    # Resolve explicitly before the client's generic model fallback can run.
    config = registry.get_model(model_name)
    if config.category != "IMAGE_GENERATION":
        raise ValueError(_T("View extraction requires an image generation model"))
    if config.image_text_only:
        raise ValueError(_T("This model supports text-to-image only.", None))
    original_channel = registry.get_selected_channel(model_name)
    selected_channel = channel_name or original_channel
    if selected_channel:
        registry.get_channel_model(model_name, selected_channel)
    # Restore the registry before the outer scope refreshes the original client.
    with app.temporary_client_model(model_name):
        try:
            if channel_name and channel_name != original_channel:
                if not registry.select_channel(model_name, channel_name):
                    raise ValueError(_T("Extraction channel unavailable: %s") % channel_name)
                app.client._update_model_config()
            yield
        finally:
            if registry.get_selected_channel(model_name) != original_channel:
                registry.select_channel(model_name, original_channel)
                app.client._update_model_config()
