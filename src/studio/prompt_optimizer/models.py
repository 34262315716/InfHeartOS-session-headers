"""Pure data models for the prompt optimizer.

Everything in this module is plain Python so catalogs, requests, history
records, and drafts can cross the worker-thread boundary and be unit tested
without Blender.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..agent.config import ModelOption


OPTIMIZER_MODE_IMAGE = "image"
OPTIMIZER_MODE_VIDEO = "video"
OPTIMIZER_MODE_MODEL = "model"
OPTIMIZER_MODES = (OPTIMIZER_MODE_IMAGE, OPTIMIZER_MODE_VIDEO, OPTIMIZER_MODE_MODEL)

# The six parent categories are fixed by design; every catalog must declare
# exactly these ids in this order.
CATEGORY_IDS = (
    "subject",
    "attributes",
    "scene",
    "lighting",
    "style",
    "composition",
)

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL_ID = "deepseek-v4-flash"

HISTORY_SCHEMA_VERSION = 1
MAX_HISTORY_ITEMS = 100

LIBRARY_SCHEMA_VERSION = 1
MAX_PRESETS = 500
MAX_PRESET_GROUPS = 50
MAX_PRESET_TITLE_CHARS = 80
MAX_GROUP_LABEL_CHARS = 32
MAX_PRESET_TEXT_CHARS = 8000
MAX_CUSTOM_RULES_CHARS = 4000
# Built-in preset groups are never stored; their labels are translation msgids.
BUILTIN_PRESET_GROUPS = (
    ("character", "Characters"),
    ("scene", "Scenes"),
    ("prop", "Props"),
)
BUILTIN_PRESET_GROUP_IDS = frozenset(group_id for group_id, _label in BUILTIN_PRESET_GROUPS)

# User additions to a mode's writing reference: extra categories, extra points
# and edited wording of built-in points. ``origin`` marks catalog entries that
# carry user text, which is shown as typed instead of being translated.
MAX_OPTIMIZER_GROUPS = 30
MAX_OPTIMIZER_ITEMS = 300
MAX_ITEM_LABEL_CHARS = 40
MAX_ITEM_NOTE_CHARS = 300
MAX_ITEM_EXAMPLE_CHARS = 1000
ITEM_ORIGIN_BUILTIN = ""
ITEM_ORIGIN_EDITED = "edited"
ITEM_ORIGIN_USER = "user"

_ITEM_ID_RE = re.compile(r"^[a-z0-9_]+$")


class CatalogError(ValueError):
    """A packaged catalog file is missing, malformed, or inconsistent."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class CatalogItem:
    id: str
    label: str
    note: str = ""
    example: str = ""
    origin: str = ITEM_ORIGIN_BUILTIN
    # Library image the user picked to replace the packaged card image.
    image_asset_id: str = ""


@dataclass(frozen=True)
class CatalogCategory:
    id: str
    label: str
    items: tuple[CatalogItem, ...]
    origin: str = ITEM_ORIGIN_BUILTIN


@dataclass(frozen=True)
class PromptCatalog:
    mode: str
    categories: tuple[CatalogCategory, ...]

    def category(self, category_id: str) -> CatalogCategory:
        for category in self.categories:
            if category.id == category_id:
                return category
        raise KeyError(category_id)

    def find_item(self, item_id: str) -> tuple[CatalogCategory, CatalogItem] | None:
        for category in self.categories:
            for item in category.items:
                if item.id == item_id:
                    return category, item
        return None

    def item_ids(self) -> frozenset[str]:
        return frozenset(
            item.id for category in self.categories for item in category.items
        )

    @classmethod
    def from_dict(cls, raw: object, *, expected_mode: str) -> "PromptCatalog":
        if expected_mode not in OPTIMIZER_MODES:
            raise CatalogError(f"Unknown optimizer mode: {expected_mode!r}")
        if not isinstance(raw, dict):
            raise CatalogError("Catalog root must be an object")
        schema = raw.get("schema_version")
        if schema != 1:
            raise CatalogError(f"Unsupported catalog schema_version: {schema!r}")
        if raw.get("mode") != expected_mode:
            raise CatalogError(
                f"Catalog mode {raw.get('mode')!r} does not match {expected_mode!r}"
            )
        raw_categories = raw.get("categories")
        if not isinstance(raw_categories, list):
            raise CatalogError("Catalog categories must be a list")
        if len(raw_categories) != len(CATEGORY_IDS):
            raise CatalogError(
                f"Catalog must declare exactly {len(CATEGORY_IDS)} categories"
            )

        seen_item_ids: set[str] = set()
        categories: list[CatalogCategory] = []
        for index, raw_category in enumerate(raw_categories):
            if not isinstance(raw_category, dict):
                raise CatalogError("Catalog category must be an object")
            category_id = raw_category.get("id")
            if category_id != CATEGORY_IDS[index]:
                raise CatalogError(
                    f"Category #{index} must be {CATEGORY_IDS[index]!r}, "
                    f"got {category_id!r}"
                )
            label = raw_category.get("label")
            if not isinstance(label, str) or not label.strip():
                raise CatalogError(f"Category {category_id!r} label must be nonempty")
            raw_items = raw_category.get("items")
            if not isinstance(raw_items, list) or not raw_items:
                raise CatalogError(f"Category {category_id!r} items must be nonempty")
            items: list[CatalogItem] = []
            for raw_item in raw_items:
                if not isinstance(raw_item, dict):
                    raise CatalogError("Catalog item must be an object")
                item_id = raw_item.get("id")
                if not isinstance(item_id, str) or not _ITEM_ID_RE.fullmatch(item_id):
                    raise CatalogError(f"Invalid catalog item id: {item_id!r}")
                if item_id in seen_item_ids:
                    raise CatalogError(f"Duplicate catalog item id: {item_id!r}")
                seen_item_ids.add(item_id)
                item_label = raw_item.get("label")
                if not isinstance(item_label, str) or not item_label.strip():
                    raise CatalogError(f"Item {item_id!r} label must be nonempty")
                note = raw_item.get("note", "")
                if not isinstance(note, str):
                    raise CatalogError(f"Item {item_id!r} note must be a string")
                example = raw_item.get("example", "")
                if not isinstance(example, str):
                    raise CatalogError(f"Item {item_id!r} example must be a string")
                items.append(
                    CatalogItem(
                        id=item_id,
                        label=item_label.strip(),
                        note=note.strip(),
                        example=example.strip(),
                    )
                )
            categories.append(
                CatalogCategory(id=category_id, label=label.strip(), items=tuple(items))
            )
        return cls(mode=expected_mode, categories=tuple(categories))


@dataclass(frozen=True)
class UpstreamConfig:
    """Plain snapshot of the upstream LLM endpoint configuration.

    Captured on Blender's main thread from add-on preferences and handed to
    worker threads as-is. The API key must never be logged or persisted.
    """

    base_url: str = DEFAULT_BASE_URL
    api_key: str = field(default="", repr=False)
    model: str = DEFAULT_MODEL_ID
    model_option: ModelOption | None = field(default=None, repr=False)
    revision: str = ""


@dataclass(frozen=True)
class SelectedPoint:
    """One selected catalog item resolved for a request."""

    id: str
    category_label: str
    label: str
    note: str = ""


@dataclass(frozen=True)
class OptimizationRequest:
    mode: str
    source_prompt: str
    direction: str
    points: tuple[SelectedPoint, ...]
    config: UpstreamConfig
    # User-authored extra rules for this mode; appended after the built-in rules.
    custom_rules: str = ""

    def point_ids(self) -> tuple[str, ...]:
        return tuple(point.id for point in self.points)


@dataclass
class HistoryRecord:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: str = field(default_factory=utc_now_iso)
    mode: str = OPTIMIZER_MODE_IMAGE
    source_prompt: str = ""
    direction: str = ""
    points: tuple[str, ...] = ()
    optimized_text: str = ""
    final_text: str | None = None
    applied: bool = False
    applied_at: str | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "created_at": self.created_at,
            "mode": self.mode,
            "source_prompt": self.source_prompt,
            "direction": self.direction,
            "points": list(self.points),
            "optimized_text": self.optimized_text,
            "final_text": self.final_text,
            "applied": self.applied,
            "applied_at": self.applied_at,
        }

    @classmethod
    def from_dict(cls, raw: object) -> "HistoryRecord":
        if not isinstance(raw, dict):
            raise ValueError("History record must be an object")
        record_id = raw.get("id")
        if not isinstance(record_id, str) or not record_id:
            raise ValueError("History record id must be a nonempty string")
        mode = raw.get("mode")
        if mode not in OPTIMIZER_MODES:
            raise ValueError(f"Unknown history record mode: {mode!r}")
        raw_points = raw.get("points", [])
        if not isinstance(raw_points, list) or any(
            not isinstance(point, str) for point in raw_points
        ):
            raise ValueError("History record points must be a list of strings")
        final_text = raw.get("final_text")
        if final_text is not None and not isinstance(final_text, str):
            raise ValueError("History record final_text must be a string or null")
        applied_at = raw.get("applied_at")
        if applied_at is not None and not isinstance(applied_at, str):
            raise ValueError("History record applied_at must be a string or null")
        return cls(
            id=record_id,
            created_at=str(raw.get("created_at") or ""),
            mode=mode,
            source_prompt=str(raw.get("source_prompt") or ""),
            direction=str(raw.get("direction") or ""),
            points=tuple(raw_points),
            optimized_text=str(raw.get("optimized_text") or ""),
            final_text=final_text,
            applied=bool(raw.get("applied", False)),
            applied_at=applied_at,
        )

    def applied_copy(self, final_text: str) -> "HistoryRecord":
        return replace(
            self,
            final_text=final_text,
            applied=True,
            applied_at=utc_now_iso(),
        )


@dataclass
class HistorySnapshot:
    schema_version: int = HISTORY_SCHEMA_VERSION
    revision: int = 0
    items: list[HistoryRecord] = field(default_factory=list)
    read_only: bool = False
    diagnostics: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "revision": self.revision,
            "items": [item.to_dict() for item in self.items],
        }

    @classmethod
    def from_dict(cls, raw: object) -> "HistorySnapshot":
        if not isinstance(raw, dict):
            raise ValueError("History root must be an object")
        schema = int(raw.get("schema_version") or 0)
        revision = int(raw.get("revision") or 0)
        raw_items = raw.get("items", [])
        if not isinstance(raw_items, list):
            raise ValueError("History items must be a list")
        items = [HistoryRecord.from_dict(item) for item in raw_items]
        return cls(schema_version=schema, revision=revision, items=items)


@dataclass(frozen=True)
class PendingOptimizationResult:
    """Keep a completed response separate from a preview edited during a request."""

    record: HistoryRecord
    source_revision: int


@dataclass
class OptimizationDraft:
    """Per-target in-memory editing state.

    One draft exists per ``(generation category, model name)`` target. Closing
    the window keeps the draft; reopening the same target restores it.
    """

    mode: str
    model_name: str
    source_prompt: str = ""
    direction: str = ""
    selected: set[str] = field(default_factory=set)
    optimized_text: str = ""
    result_record_id: str = ""
    last_error: str = ""
    history_warning: str = ""
    running: bool = False
    source_revision: int = 0
    result_revision: int = -1
    result_direction: str = ""
    result_points: frozenset[str] = field(default_factory=frozenset)
    preview_revision: int = 0
    request_serial: int = 0
    pending_result: PendingOptimizationResult | None = None

    def refresh_source(self, source_prompt: str) -> bool:
        """Follow ordinary prompt edits without destroying work or cancelling a request."""

        source_prompt = str(source_prompt or "")
        if source_prompt == self.source_prompt:
            return False
        self.source_prompt = source_prompt
        self.source_revision += 1
        return True

    @property
    def result_is_stale(self) -> bool:
        return (self.result_revision != self.source_revision
                or self.result_direction != self.direction.strip()
                or self.result_points != frozenset(self.selected))

    def edit_result(self, value: str) -> None:
        if value != self.optimized_text:
            self.optimized_text = value
            self.preview_revision += 1

    def accept_result(self, record: HistoryRecord, source_revision: int) -> None:
        self.optimized_text = record.optimized_text
        self.result_record_id = record.id
        self.result_revision = source_revision
        self.result_direction = record.direction
        self.result_points = frozenset(record.points)
        self.preview_revision += 1

    def selected_in_category(self, category: CatalogCategory) -> list[CatalogItem]:
        return [item for item in category.items if item.id in self.selected]

    def total_points(self) -> int:
        return len(self.selected)


def _bounded_text(raw: str | None, limit: int) -> str:
    return str(raw or "")[:limit]


MAX_ASSET_ID_CHARS = 128


def clean_asset_id(raw: str | None) -> str:
    """A stored asset id, or "" when missing or malformed."""
    if not isinstance(raw, str) or len(raw) > MAX_ASSET_ID_CHARS or raw != raw.strip():
        return ""
    return raw


@dataclass
class PromptPresetGroup:
    id: str
    label: str

    def to_dict(self) -> dict:
        return {"id": self.id, "label": self.label}

    @classmethod
    def from_dict(cls, raw: object) -> "PromptPresetGroup":
        if not isinstance(raw, dict):
            raise ValueError("Preset group must be an object")
        group_id = raw.get("id")
        if not isinstance(group_id, str) or not group_id or group_id in BUILTIN_PRESET_GROUP_IDS:
            raise ValueError("Preset group id must be a nonempty custom id")
        return cls(id=group_id, label=_bounded_text(raw.get("label"), MAX_GROUP_LABEL_CHARS))


PRESET_REFERENCE_KINDS = ("image", "video", "audio", "model")
MAX_PRESET_REFERENCES = 16
# Preset markers number references per prompt slot inside the preset; models
# share the image slot because the destination converts them to images.
_MARKER_SLOT = {"image": "图片", "model": "图片", "video": "视频", "audio": "音频"}
_MARKER_LABEL_SLOT = {
    "图片": "图片", "Picture": "图片", "Img": "图片",
    "视频": "视频", "Vid": "视频",
    "音频": "音频", "Aud": "音频",
}
PRESET_MARKER_RE = re.compile(r"\[#(图片|Picture|Img|视频|Vid|音频|Aud)(\d+)#\]")


@dataclass(frozen=True)
class PresetReference:
    """A library asset a preset brings into the destination's references."""

    asset_id: str
    media_kind: str
    label: str = ""

    def to_dict(self) -> dict:
        return {"asset_id": self.asset_id, "media_kind": self.media_kind, "label": self.label}

    @classmethod
    def from_dict(cls, raw: object) -> "PresetReference":
        if not isinstance(raw, dict):
            raise ValueError("Preset reference must be an object")
        asset_id = raw.get("asset_id")
        media_kind = raw.get("media_kind")
        if not isinstance(asset_id, str) or not asset_id:
            raise ValueError("Preset reference asset id must be a nonempty string")
        if media_kind not in PRESET_REFERENCE_KINDS:
            raise ValueError("Preset reference media kind is not supported")
        return cls(asset_id=asset_id, media_kind=str(media_kind),
                   label=_bounded_text(raw.get("label"), MAX_PRESET_TITLE_CHARS))


def preset_reference_slots(references: "list[PresetReference] | tuple[PresetReference, ...]") -> list[str]:
    """The marker label (``图片1``, ``视频1`` ...) of each reference, numbered per slot."""
    counts: dict[str, int] = {}
    labels: list[str] = []
    for reference in references:
        slot = _MARKER_SLOT.get(reference.media_kind, "图片")
        counts[slot] = counts.get(slot, 0) + 1
        labels.append(f"{slot}{counts[slot]}")
    return labels


def preset_reference_marker(
    references: "list[PresetReference] | tuple[PresetReference, ...]", index: int
) -> str:
    """The text marker for ``references[index]``, e.g. ``[#图片2#]``."""
    return f"[#{preset_reference_slots(references)[index]}#]"


def remap_preset_markers(
    text: str,
    references: "list[PresetReference] | tuple[PresetReference, ...]",
    tokens: "dict[int, str]",
) -> str:
    """Replace each marker of a mapped reference with its destination token in one pass.

    ``tokens`` maps reference indexes to destination tokens; markers of other
    references (or with no reference at all) are removed, together with one
    adjacent space, so the inserted text never points at a wrong reference.
    """
    index_by_label = {label: index for index, label in enumerate(preset_reference_slots(references))}

    def replace_marker(match: "re.Match[str]") -> str:
        label = f"{_MARKER_LABEL_SLOT[match.group(1)]}{int(match.group(2))}"
        index = index_by_label.get(label)
        return tokens.get(index, "") if index is not None else ""

    result = PRESET_MARKER_RE.sub(replace_marker, text)
    return re.sub(r"[ \t]{2,}", " ", result) if result != text else result


def strip_preset_markers(text: str) -> str:
    """The preset text without reference markers, for targets that take no references."""
    return remap_preset_markers(text, (), {})


# Prompt-reference tokens copied into a preset wait under a placeholder while
# their assets are imported into the library, then become preset markers.
_PLACEHOLDER_RE = re.compile(r"⟦(\d+)⟧")


def reference_placeholder(index: int) -> str:
    return f"⟦{index}⟧"


def placeholder_prompt_references(text: str, pending: "dict[str, int]") -> str:
    """Swap prompt tokens with known payloads for placeholders; drop every other token."""

    def replace_token(match: "re.Match[str]") -> str:
        index = pending.get(match.group(0))
        return reference_placeholder(index) if index is not None else ""

    result = PRESET_MARKER_RE.sub(replace_token, text)
    return re.sub(r"[ \t]{2,}", " ", result) if result != text else result


def fill_reference_placeholders(text: str, markers: "dict[int, str]") -> str:
    """Replace placeholders with their preset markers; unresolved ones are removed."""
    result = _PLACEHOLDER_RE.sub(lambda match: markers.get(int(match.group(1)), ""), text)
    return re.sub(r"[ \t]{2,}", " ", result) if result != text else result


def inserted_range(before: str, after: str) -> tuple[int, int]:
    """The ``after`` span that replaced text in ``before``, widened to whole markers."""
    limit = min(len(before), len(after))
    start = 0
    while start < limit and before[start] == after[start]:
        start += 1
    end = len(after)
    tail = len(before)
    while end > start and tail > start and before[tail - 1] == after[end - 1]:
        end -= 1
        tail -= 1
    for match in PRESET_MARKER_RE.finditer(after):
        if match.start() < start < match.end():
            start = match.start()
        if match.start() < end < match.end():
            end = match.end()
    return start, end


def remove_reference_markers(
    text: str, references: "list[PresetReference] | tuple[PresetReference, ...]", index: int
) -> str:
    """Drop ``references[index]``'s markers and renumber the following ones in its slot."""
    remaining = [reference for position, reference in enumerate(references) if position != index]
    new_labels = preset_reference_slots(remaining)
    tokens = {
        position: f"[#{new_labels[position - (position > index)]}#]"
        for position in range(len(references)) if position != index
    }
    return remap_preset_markers(text, references, tokens).strip()


@dataclass
class PromptPreset:
    """One reusable prompt snippet; ``group_id`` empty means ungrouped."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    group_id: str = ""
    title: str = ""
    text: str = ""
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    references: list[PresetReference] = field(default_factory=list)
    # Library image shown on the preset card; empty falls back to the first visual reference.
    cover_asset_id: str = ""

    def to_dict(self) -> dict:
        data = {
            "id": self.id,
            "group_id": self.group_id,
            "title": self.title,
            "text": self.text,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
        if self.references:
            data["references"] = [reference.to_dict() for reference in self.references]
        if self.cover_asset_id:
            data["cover_asset_id"] = self.cover_asset_id
        return data

    @classmethod
    def from_dict(cls, raw: object) -> "PromptPreset":
        if not isinstance(raw, dict):
            raise ValueError("Preset must be an object")
        preset_id = raw.get("id")
        if not isinstance(preset_id, str) or not preset_id:
            raise ValueError("Preset id must be a nonempty string")
        raw_references = raw.get("references", [])
        if not isinstance(raw_references, list):
            raise ValueError("Preset references must be a list")
        references: list[PresetReference] = []
        for item in raw_references[:MAX_PRESET_REFERENCES]:
            try:
                references.append(PresetReference.from_dict(item))
            except ValueError:
                continue
        return cls(
            id=preset_id,
            group_id=str(raw.get("group_id") or ""),
            title=_bounded_text(raw.get("title"), MAX_PRESET_TITLE_CHARS),
            text=_bounded_text(raw.get("text"), MAX_PRESET_TEXT_CHARS),
            created_at=str(raw.get("created_at") or ""),
            updated_at=str(raw.get("updated_at") or ""),
            references=references,
            cover_asset_id=clean_asset_id(raw.get("cover_asset_id")),
        )

    def display_title(self) -> str:
        """The saved title, else the first line of the snippet."""
        title = self.title.strip()
        if title:
            return title
        for line in self.text.splitlines():
            if line.strip():
                return line.strip()
        return ""


def _item_text(raw: dict, owner: str) -> tuple[str, str, str]:
    label = _bounded_text(raw.get("label"), MAX_ITEM_LABEL_CHARS).strip()
    if not label:
        raise ValueError(f"{owner} label must be nonempty")
    return (label, _bounded_text(raw.get("note"), MAX_ITEM_NOTE_CHARS).strip(),
            _bounded_text(raw.get("example"), MAX_ITEM_EXAMPLE_CHARS).strip())


@dataclass
class OptimizerGroup:
    """A user category in one mode's writing reference; ids never clash with built-ins."""

    id: str
    label: str

    def to_dict(self) -> dict:
        return {"id": self.id, "label": self.label}

    @classmethod
    def from_dict(cls, raw: object) -> "OptimizerGroup":
        if not isinstance(raw, dict):
            raise ValueError("Optimizer group must be an object")
        group_id = raw.get("id")
        if not isinstance(group_id, str) or not _ITEM_ID_RE.fullmatch(group_id) or group_id in CATEGORY_IDS:
            raise ValueError("Optimizer group id must be a custom id")
        label = _bounded_text(raw.get("label"), MAX_GROUP_LABEL_CHARS).strip()
        if not label:
            raise ValueError("Optimizer group label must be nonempty")
        return cls(id=group_id, label=label)


@dataclass
class OptimizerItemText:
    """The user's wording that replaces a built-in point's label, note and example."""

    label: str
    note: str = ""
    example: str = ""
    image_asset_id: str = ""

    def to_dict(self) -> dict:
        data = {"label": self.label, "note": self.note, "example": self.example}
        if self.image_asset_id:
            data["image_asset_id"] = self.image_asset_id
        return data

    @classmethod
    def from_dict(cls, raw: object) -> "OptimizerItemText":
        if not isinstance(raw, dict):
            raise ValueError("Optimizer item override must be an object")
        label, note, example = _item_text(raw, "Optimizer item override")
        return cls(label=label, note=note, example=example,
                   image_asset_id=clean_asset_id(raw.get("image_asset_id")))


@dataclass
class OptimizerItem:
    """A point the user added to a built-in or user category."""

    id: str
    category_id: str
    label: str
    note: str = ""
    example: str = ""
    image_asset_id: str = ""

    def to_dict(self) -> dict:
        data = {"id": self.id, "category_id": self.category_id,
                "label": self.label, "note": self.note, "example": self.example}
        if self.image_asset_id:
            data["image_asset_id"] = self.image_asset_id
        return data

    @classmethod
    def from_dict(cls, raw: object) -> "OptimizerItem":
        if not isinstance(raw, dict):
            raise ValueError("Optimizer item must be an object")
        item_id = raw.get("id")
        category_id = raw.get("category_id")
        if not isinstance(item_id, str) or not _ITEM_ID_RE.fullmatch(item_id):
            raise ValueError("Optimizer item id is invalid")
        if not isinstance(category_id, str) or not _ITEM_ID_RE.fullmatch(category_id):
            raise ValueError("Optimizer item category is invalid")
        label, note, example = _item_text(raw, "Optimizer item")
        return cls(id=item_id, category_id=category_id, label=label, note=note, example=example,
                   image_asset_id=clean_asset_id(raw.get("image_asset_id")))


@dataclass
class OptimizerCustomization:
    """One mode's user categories, user points (newest first) and built-in overrides."""

    groups: list[OptimizerGroup] = field(default_factory=list)
    items: list[OptimizerItem] = field(default_factory=list)
    overrides: dict[str, OptimizerItemText] = field(default_factory=dict)

    def is_empty(self) -> bool:
        return not (self.groups or self.items or self.overrides)

    def category_ids(self) -> frozenset[str]:
        return frozenset(CATEGORY_IDS) | {group.id for group in self.groups}

    def to_dict(self) -> dict:
        return {
            "groups": [group.to_dict() for group in self.groups],
            "items": [item.to_dict() for item in self.items],
            "overrides": {item_id: text.to_dict() for item_id, text in self.overrides.items()},
        }

    @classmethod
    def from_dict(cls, raw: object) -> "OptimizerCustomization":
        """Parse leniently: one bad entry is dropped instead of losing the whole mode."""
        if not isinstance(raw, dict):
            raise ValueError("Optimizer customization must be an object")
        custom = cls()
        raw_groups, raw_items, raw_overrides = raw.get("groups", []), raw.get("items", []), raw.get("overrides", {})
        for entry in raw_groups[:MAX_OPTIMIZER_GROUPS] if isinstance(raw_groups, list) else ():
            try:
                group = OptimizerGroup.from_dict(entry)
            except ValueError:
                continue
            if group.id not in {known.id for known in custom.groups}:
                custom.groups.append(group)
        categories = custom.category_ids()
        seen: set[str] = set()
        for entry in raw_items[:MAX_OPTIMIZER_ITEMS] if isinstance(raw_items, list) else ():
            try:
                item = OptimizerItem.from_dict(entry)
            except ValueError:
                continue
            if item.category_id in categories and item.id not in seen:
                seen.add(item.id)
                custom.items.append(item)
        for item_id, entry in raw_overrides.items() if isinstance(raw_overrides, dict) else ():
            if not isinstance(item_id, str) or not _ITEM_ID_RE.fullmatch(item_id):
                continue
            try:
                custom.overrides[item_id] = OptimizerItemText.from_dict(entry)
            except ValueError:
                continue
        return custom


@dataclass
class PromptLibrarySnapshot:
    """User prompt presets plus per-mode custom optimization rules."""

    schema_version: int = LIBRARY_SCHEMA_VERSION
    revision: int = 0
    groups: list[PromptPresetGroup] = field(default_factory=list)
    presets: list[PromptPreset] = field(default_factory=list)
    rules: dict[str, str] = field(default_factory=dict)
    optimizer: dict[str, OptimizerCustomization] = field(default_factory=dict)
    read_only: bool = False
    diagnostics: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        data = {
            "schema_version": self.schema_version,
            "revision": self.revision,
            "groups": [group.to_dict() for group in self.groups],
            "presets": [preset.to_dict() for preset in self.presets],
            "rules": {mode: self.rules[mode] for mode in OPTIMIZER_MODES if self.rules.get(mode)},
        }
        optimizer = {mode: self.optimizer[mode].to_dict() for mode in OPTIMIZER_MODES
                     if mode in self.optimizer and not self.optimizer[mode].is_empty()}
        if optimizer:
            data["optimizer"] = optimizer
        return data

    @classmethod
    def from_dict(cls, raw: object) -> "PromptLibrarySnapshot":
        if not isinstance(raw, dict):
            raise ValueError("Prompt library root must be an object")
        raw_groups = raw.get("groups", [])
        raw_presets = raw.get("presets", [])
        raw_rules = raw.get("rules", {})
        if not isinstance(raw_groups, list) or not isinstance(raw_presets, list):
            raise ValueError("Prompt library groups and presets must be lists")
        if not isinstance(raw_rules, dict):
            raise ValueError("Prompt library rules must be an object")
        groups: list[PromptPresetGroup] = []
        seen_groups: set[str] = set()
        for item in raw_groups[:MAX_PRESET_GROUPS]:
            group = PromptPresetGroup.from_dict(item)
            if group.id not in seen_groups:
                seen_groups.add(group.id)
                groups.append(group)
        presets: list[PromptPreset] = []
        seen_presets: set[str] = set()
        for item in raw_presets[:MAX_PRESETS]:
            preset = PromptPreset.from_dict(item)
            if preset.id not in seen_presets:
                seen_presets.add(preset.id)
                presets.append(preset)
        rules = {
            mode: _bounded_text(raw_rules.get(mode), MAX_CUSTOM_RULES_CHARS)
            for mode in OPTIMIZER_MODES if raw_rules.get(mode)
        }
        raw_optimizer = raw.get("optimizer", {})
        if not isinstance(raw_optimizer, dict):
            raise ValueError("Prompt library optimizer customizations must be an object")
        optimizer = {mode: OptimizerCustomization.from_dict(raw_optimizer[mode])
                     for mode in OPTIMIZER_MODES if isinstance(raw_optimizer.get(mode), dict)}
        return cls(
            schema_version=int(raw.get("schema_version") or 0),
            revision=int(raw.get("revision") or 0),
            groups=groups, presets=presets, rules=rules, optimizer=optimizer,
        )

    def group_ids(self) -> frozenset[str]:
        return BUILTIN_PRESET_GROUP_IDS | {group.id for group in self.groups}

    def rules_for(self, mode: str) -> str:
        return self.rules.get(mode, "")

    def customization(self, mode: str) -> OptimizerCustomization | None:
        """The user's writing-reference changes for ``mode``, if any."""
        return self.optimizer.get(mode)

    def find_preset(self, preset_id: str) -> PromptPreset | None:
        for preset in self.presets:
            if preset.id == preset_id:
                return preset
        return None

    def filtered_presets(self, group_id: str = "", search: str = "") -> tuple[PromptPreset, ...]:
        """Presets in ``group_id`` (empty: every group) whose title or text contains ``search``."""
        needle = search.strip().casefold()
        return tuple(
            preset for preset in self.presets
            if (not group_id or preset.group_id == group_id)
            and (not needle or needle in preset.title.casefold() or needle in preset.text.casefold())
        )


_ASCII_CLAUSE_END = ",.;:!?"
_CJK_CLAUSE_END = "，。；：！？、"


def _is_cjk(char: str) -> bool:
    return "\u2e80" <= char <= "\u9fff" or "\uf900" <= char <= "\ufaff" or char in _CJK_CLAUSE_END


def compose_preset_insert(prompt: str, snippet: str) -> str:
    """Append a preset snippet to ``prompt`` with a separator that fits the existing text.

    Multi-line snippets start on a new line; otherwise a comma joins the clauses
    (full-width after CJK text) unless the prompt already ends a clause.
    """
    addition = snippet.strip()
    base = prompt.rstrip()
    if not addition:
        return prompt
    if not base:
        return addition
    if "\n" in addition:
        return f"{base}\n{addition}"
    last = base[-1]
    if last in _CJK_CLAUSE_END:
        return base + addition
    if last in _ASCII_CLAUSE_END:
        return f"{base} {addition}"
    return base + ("，" if _is_cjk(last) else ", ") + addition
