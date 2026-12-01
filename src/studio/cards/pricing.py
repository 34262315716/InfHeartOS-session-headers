"""Read-only card price presentation. Never prepares/uploads/submits a request."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time


def _is_credits(value):
    """非负有限数值才是报价: 目录价格可以是小数, 布尔不算。"""
    return type(value) in {int, float} and math.isfinite(value) and value >= 0


@dataclass(frozen=True)
class CardCost:
    state: str  # local, estimate, confirmed, pending, unknown, metered
    amount: int | float | None = None
    stages: tuple[tuple[str, int | float | None], ...] = ()
    count: int = 1

    def label(self, translate=lambda text: text):
        if self.state == "local":
            return translate("Local · 0 credits")
        if self.amount is not None:
            key = "Quoted {credits} credits" if self.state == "confirmed" else "Est. {credits} credits"
            return translate(key).format(credits=self.amount)
        return translate({"pending": "Estimating cost…", "metered": "Usage-based cost",
                          "unknown": "Price unavailable"}.get(self.state, "Choose settings to estimate"))

    def detail(self, translate=lambda text: text):
        rows = [self.label(translate)]
        if self.state == "estimate":
            rows.append(translate("Default settings estimate; the drop quote uses the actual inputs."))
        for kind, amount in self.stages:
            label = translate({"image": "Image", "video": "Video", "model": "Model"}.get(kind, kind))
            rows.append(label + ": " + (str(amount) if amount is not None else translate("Price unavailable")))
        if self.count > 1:
            rows.append(translate("Batch total for {count} casts").format(count=self.count))
        return "\n".join(rows)


def task_cost(engine):
    amount = getattr(engine, "estimated_credits", None)
    stages = tuple(getattr(engine, "_stage_prices", {}).items())
    if _is_credits(amount):
        return CardCost("confirmed", amount, stages)
    phase = getattr(engine, "phase", "")
    return CardCost("pending" if phase in {"preparing", "quoting", "model_preparing", "model_quoting"} else "unknown")


def estimate_card(card, models, pricing, preferred=None, *, count=1):
    """Pure estimation from existing schema/prices, without materializing inputs."""
    kind = getattr(card, "kind", "generation")
    action = getattr(card, "action_id", "") or card.id
    if kind in {"local", "prompt", "preset"} or action == "freeze_frame":
        return CardCost("local", 0)
    if kind in {"agent", "workflow", "image_edit"}:
        return CardCost("metered")
    stages = {"replicate": ("image",), "subtle_motion": ("video",), "summon_model": ("model",),
              "preserve_refine": ("image", "model"), "accelerated_evolution": ("image", "model")}.get(action, ())
    if not stages or pricing is None:
        return CardCost("unknown")
    selected, preferred = [], preferred or {}
    for stage in stages:
        available = [model for model in models if str(getattr(getattr(model, "category", ""), "value", getattr(model, "category", ""))).lower() == stage + "_generation"]
        if stage == "image":
            available = [model for model in available if any(p.get("name") == "reference_images" for p in getattr(model, "parameters", ()))]
        key = preferred.get(stage, "")
        model = next((model for model in available if key in {getattr(model, "catalog_key", ""), getattr(model, "model_name", ""), getattr(model, "model_id", "")}), None) if key else next(iter(available), None)
        if model is None:
            selected.append((stage, None))
            continue
        params = {p["name"]: p.get("default") for p in getattr(model, "parameters", ())
                  if p.get("name") and type(p.get("default")) in {str, int, float, bool}}
        # Reference paths, credentials and live panel fields never enter this
        # calculator. All cards here consume one prepared still reference.
        overrides = dict(getattr(card, "parameters", {}) or {})
        params.update({key: value for key, value in overrides.items() if key in params})
        params["reference_images"] = [{"media_type": "image"}]
        price = pricing.resolve_model_price(model.model_name,
            {"params": params, "resolution": params.get("resolution") or "1K", "batch_count": 1}, model)
        selected.append((stage, price if _is_credits(price) else None))
    count = max(1, int(count))
    known = all(value is not None for _, value in selected)
    # 小数价格相加相乘会带出浮点误差, 按 6 位小数收口
    amount = round(sum(value for _, value in selected) * count, 6) if known else None
    return CardCost("estimate" if known else "unknown", amount, tuple(selected), count)


def card_cost(card, app, target=None):
    """Cached public view for hand/library/details. No singleton construction."""
    try:
        from ..config.model_registry import ModelRegistry
        from ..core.pricing import PricingService
        from ..refinement.preferences import preferred_model_key
        registry, pricing = ModelRegistry._instance, PricingService._instance
        config = getattr(getattr(getattr(app, "agent_panel", None), "service", None), "config", None)
        preferred = {kind: preferred_model_key(config, kind) for kind in ("image", "model", "video")}
        signature = (card.id, getattr(card, "kind", ""), getattr(card, "action_id", ""),
                     tuple(sorted(dict(getattr(card, "parameters", {}) or {}).items())),
                     tuple(preferred.items()), getattr(pricing, "version", 0), id(registry))
        cache = getattr(app, "_card_price_views", None)
        if cache is None:
            cache = app._card_price_views = {}
        now = time.monotonic()
        cached = cache.get(signature)
        if cached and now - cached[0] < .5:
            return cached[1]
        value = estimate_card(card, tuple(getattr(registry, "models", {}).values()), pricing, preferred)
        if len(cache) > 128:
            cache.clear()
        cache[signature] = (now, value)
        return value
    except (ImportError, AttributeError, TypeError, ValueError, KeyError):
        return estimate_card(card, (), None)
