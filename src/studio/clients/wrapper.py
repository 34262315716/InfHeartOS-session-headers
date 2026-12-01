from __future__ import annotations

from ..clients.universal_client import UniversalClient
from ..core.common import WidgetName
from ..core.image_asset import ImageAssetList, build_image_ref
from ..core.media_asset import MediaAsset, MediaAssetList, build_media_ref
from ..assets.models import PromptAssetBinding
from ..assets.bindings import prompt_has_asset_binding, prompt_has_atomic_reference
from ..descriptors.base import BaseAdapter, PropertyType, WidgetDescriptor
from ..descriptors.factory import DescriptorFactory, StringDescriptor
from ..descriptors.images import StudioImagesDescriptor


WidgetCategoryMap = dict[str, list[WidgetDescriptor]]
WidgetCatalog = dict[str, WidgetCategoryMap]
WidgetNameIndex = dict[str, dict[str, WidgetDescriptor]]
WidgetTypeIndex = dict[str, dict[PropertyType, list[WidgetDescriptor]]]


class StudioWrapper:
    """Descriptor catalog for the active studio model.

    The historical name is kept because many UI/tool modules import
    ``StudioWrapper`` directly. Its current responsibilities are intentionally
    narrow:
    - bind the active ``UniversalClient`` while descriptors are being created;
    - cache widget descriptors per model name;
    - expose small lookup helpers used by prompt tokens and image tools;
    - keep transient tool-running flags until those move to a session state.
    """

    def __init__(self):
        self.studio_client: UniversalClient | None = None
        self.display_name: str = ""
        self.model_name: str = ""
        self.widgets: WidgetCatalog = {}
        self.widgets_by_name: WidgetNameIndex = {}
        self.widgets_by_type: WidgetTypeIndex = {}
        self.adapter: BaseAdapter | None = None
        self._fast_render_running: dict[str, bool] = {}
        self._three_view_render_running: dict[str, bool] = {}
        self._line_art_render_running: dict[str, bool] = {}
        self._prompt_reverse_running: dict[str, bool] = {}

    def set_fast_render_running(self, model_name: str, running: bool):
        self._fast_render_running[model_name] = running

    def get_fast_render_running(self, model_name: str):
        return self._fast_render_running.get(model_name, False)

    def set_three_view_render_running(self, model_name: str, running: bool):
        self._three_view_render_running[model_name] = running

    def get_three_view_render_running(self, model_name: str):
        return self._three_view_render_running.get(model_name, False)

    def set_line_art_render_running(self, model_name: str, running: bool):
        self._line_art_render_running[model_name] = running

    def get_line_art_render_running(self, model_name: str):
        return self._line_art_render_running.get(model_name, False)

    def set_prompt_reverse_running(self, model_name: str, running: bool):
        self._prompt_reverse_running[model_name] = running

    def get_prompt_reverse_running(self, model_name: str):
        return self._prompt_reverse_running.get(model_name, False)

    @property
    def title(self):
        return self.studio_client.model_name if self.studio_client else ""

    def load(self, client: UniversalClient):
        """Ensure widget descriptors exist for ``client.model_name``."""
        self._set_active_client(client)
        if self.model_name in self.widgets:
            self._ensure_widget_indexes(self.model_name)
            return
        widgets = self._build_widget_catalog(client)
        self.widgets[self.model_name] = widgets
        self._index_widget_catalog(self.model_name, widgets)

    def ensure_loaded(self, client: UniversalClient):
        if self.studio_client is client and self.model_name == client.model_name and self.model_name in self.widgets:
            return
        self.load(client)

    def _set_active_client(self, client: UniversalClient):
        self.studio_client = client
        self.display_name = client.model_name
        self.model_name = client.model_name

    def _build_widget_catalog(self, client: UniversalClient) -> WidgetCategoryMap:
        widgets: WidgetCategoryMap = {}
        self.adapter = client
        try:
            for prop_name in client.get_properties():
                meta = client.get_meta(prop_name)
                widget_type = meta.get("type", "UNKOWN")
                if widget_type == PropertyType.STRING.value and (meta.get("ui_style") or {}).get("plain_text"):
                    widget = StringDescriptor(prop_name, self)
                else:
                    widget = DescriptorFactory.create(prop_name, widget_type, self)
                widget.adapter = client
                widget.widget_def = meta
                category = widget.category
                if category not in widgets:
                    widgets[category] = []
                widgets[category].append(widget)
        finally:
            self.adapter = None
        return widgets

    @staticmethod
    def _iter_widgets(widgets: WidgetCategoryMap):
        for category_widgets in widgets.values():
            yield from category_widgets

    def _index_widget_catalog(self, model_name: str, widgets: WidgetCategoryMap):
        by_name: dict[str, WidgetDescriptor] = {}
        by_type: dict[PropertyType, list[WidgetDescriptor]] = {}
        for widget in self._iter_widgets(widgets):
            by_name[widget.widget_name] = widget
            by_type.setdefault(widget.ptype, []).append(widget)
        self.widgets_by_name[model_name] = by_name
        self.widgets_by_type[model_name] = by_type

    def _ensure_widget_indexes(self, model_name: str):
        if model_name in self.widgets_by_name and model_name in self.widgets_by_type:
            return
        self._index_widget_catalog(model_name, self.widgets.get(model_name, {}))

    def _current_widgets(self) -> WidgetCategoryMap:
        return self.widgets.get(self.model_name, {})

    def _iter_current_widgets(self):
        yield from self._iter_widgets(self._current_widgets())

    def _current_widgets_by_name(self) -> dict[str, WidgetDescriptor]:
        self._ensure_widget_indexes(self.model_name)
        return self.widgets_by_name.get(self.model_name, {})

    def _current_widgets_by_type(self, ptype: PropertyType) -> list[WidgetDescriptor]:
        self._ensure_widget_indexes(self.model_name)
        return self.widgets_by_type.get(self.model_name, {}).get(ptype, [])

    def get_widgets_by_category(self, category: str):
        return self._current_widgets().get(category, [])

    def get_image_list(self) -> ImageAssetList:
        widgets = self._current_widgets_by_type(StudioImagesDescriptor.ptype)
        if widgets:
            return widgets[0].value
        return ImageAssetList()

    def get_prompt_asset_list(self) -> ImageAssetList | MediaAssetList:
        widget = self.get_prompt_asset_widget()
        return widget.value if widget is not None else ImageAssetList()

    def get_prompt_asset_widget(self) -> WidgetDescriptor | None:
        fallback = None
        for w in self._iter_current_widgets():
            if w.ptype not in (PropertyType.IMAGE_LIST, PropertyType.MEDIA_LIST):
                continue
            fallback = fallback or w
            if w.is_visible():
                return w
        return fallback

    def is_prompt_input_active(self) -> bool:
        widget = self._current_widgets_by_name().get(WidgetName.PROMPT)
        is_input_active = getattr(widget, "is_input_active", None)
        return bool(is_input_active()) if callable(is_input_active) else False

    def cancel_prompt_input_session(self, *, keep_pinned: bool = True) -> None:
        widget = self._current_widgets_by_name().get(WidgetName.PROMPT)
        cancel_input_session = getattr(widget, "cancel_input_session", None)
        if callable(cancel_input_session):
            cancel_input_session(keep_pinned=keep_pinned)

    def prompt_input_session_hit_test(
        self,
        position: tuple[float, float],
    ) -> bool:
        widget = self._current_widgets_by_name().get(WidgetName.PROMPT)
        hit_test = getattr(widget, "input_session_hit_test", None)
        return bool(hit_test(position)) if callable(hit_test) else False

    def get_asset_bindings(self) -> list[PromptAssetBinding]:
        if self.studio_client is None:
            return []
        return self.studio_client.get_asset_bindings()

    @property
    def asset_bindings_token(self):
        client = self.studio_client
        token = getattr(client, "asset_bindings_token", None)
        return (client, token) if token is not None else None

    def persist_state(self) -> None:
        if self.studio_client is None:
            return
        persist = getattr(self.studio_client, "persist_state", None)
        if callable(persist):
            persist()

    def find_asset_binding(self, source_kind: str, source_id: str) -> PromptAssetBinding | None:
        if self.studio_client is None:
            return None
        return self.studio_client.find_asset_binding(source_kind, source_id)

    def upsert_asset_binding(self, binding: PromptAssetBinding) -> None:
        if self.studio_client is not None:
            self.studio_client.upsert_asset_binding(binding)

    def prune_asset_bindings(self, prompt_text: str) -> None:
        if self.studio_client is None:
            return
        asset_list = self.get_prompt_asset_list()
        removed_ids: set[str] = set()
        for binding in self.get_asset_bindings():
            if prompt_has_asset_binding(prompt_text, binding):
                continue
            removed = self.studio_client.remove_asset_binding(binding.id)
            if removed is not None:
                removed_ids.update(ref.list_asset_id for ref in removed.refs if ref.list_asset_id)
        if not removed_ids:
            return
        still_referenced_ids = {
            ref.list_asset_id
            for binding in self.get_asset_bindings()
            for ref in binding.refs
            if ref.list_asset_id
        }
        for index in range(len(asset_list) - 1, -1, -1):
            asset = asset_list[index]
            canonical_ref = (
                build_media_ref(asset)
                if isinstance(asset, MediaAsset)
                else build_image_ref(asset.seq)
            )
            if (
                getattr(asset, "id", "") in removed_ids
                and getattr(asset, "id", "") not in still_referenced_ids
                and not prompt_has_atomic_reference(prompt_text, canonical_ref)
            ):
                asset_list.remove(index)
        self.persist_state()

    def get_resolution(self) -> str:
        widget = self._current_widgets_by_name().get(WidgetName.RESOLUTION)
        if widget:
            return widget.value
        return "1K"
