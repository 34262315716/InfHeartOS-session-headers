"""Shared cached model chooser for settings and lightweight creative tools."""
from __future__ import annotations

from ...i18n import _T, _translation_state
from ..agent.config import AgentConfig, ModelOption, OFFICIAL_PROVIDER_NAME
from ..gui.controls import Dropdown, dropdown_style
from ..gui.tooltip import request_item_tooltip
from .config import resolve_for_purpose


def model_choices(models: list[ModelOption], *, vision: bool = False,
                  image_output: bool = False) -> list[tuple[str, str]]:
    return [(model.key, f"{model.provider} / {model.label}")
            for model in models if (not vision or model.supports_vision)
            and (not image_output or (model.supports_image_output and model.api_mode == "responses"))]


def billing_source(model: ModelOption) -> str:
    """The official models settle in Genesis CP (bought with Tripo credits), never in Tripo credits directly."""
    return _T("Genesis CP") if model.provider == OFFICIAL_PROVIDER_NAME else _T("Your API provider")


def effective_label(config: AgentConfig, purpose: str, *, has_images: bool = False,
                    session_model_key: str = "") -> str:
    try:
        model = resolve_for_purpose(config, purpose, has_images=has_images,
                                    session_model_key=session_model_key)
    except ValueError as exc:
        return _T(str(exc))
    return f"{model.provider} / {model.label} · {billing_source(model)}"


class ModelPicker:
    """Uses the same Dropdown as Genesis; model rows cache on registry identity."""
    def __init__(self, identifier: str) -> None:
        self.dropdown = Dropdown(dropdown_style(), identifier)
        self._source: list[ModelOption] | None = None
        self._cache_key: tuple = ()
        self._items: list[tuple[str, str]] = []
        self._labels: dict[str, str] = {}

    def draw(self, config: AgentConfig, selected: str, *, width: float, height: float,
             vision: bool = False, image_output: bool = False, inherit: bool = True, session: bool = False,
             inherit_label: str = "") -> tuple[bool, str]:
        source = config.list_models()
        key = (vision, image_output, inherit, session, inherit_label, _translation_state())
        if source is not self._source or key != self._cache_key:
            self._source, self._cache_key = source, key
            self._items = []
            if inherit:
                label = inherit_label or ("Follow default vision model" if vision else "Follow default text model")
                self._items.append(("", _T(label)))
            if session:
                self._items.append(("@session", _T("Follow current conversation (legacy)")))
            self._items.extend(model_choices(source, vision=vision, image_output=image_output))
            self._labels = dict(self._items)
        preview = self._labels.get(selected, _T("Unavailable: {model}").format(model=selected) if selected else _T("Choose model"))
        changed, value = self.dropdown.style(dropdown_style()).size(width, height).render(preview, self._items, selected)
        if self.dropdown.trigger_hovered:
            request_item_tooltip(preview)
        return changed, str(value)
