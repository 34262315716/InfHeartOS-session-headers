"""Visual tag proposals and transactional append/undo on the existing library."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import time
from typing import TYPE_CHECKING
import unicodedata

from .models import AssetLibrarySnapshot

if TYPE_CHECKING:
    from .store import AssetLibraryStore


TAG_LANGUAGE_NAMES = {"zh": "Simplified Chinese", "en": "English", "ja": "Japanese", "ko": "Korean"}
# Common asset/software identifiers keep their spelling across UI languages.
_NEUTRAL_TAG_WORDS = frozenset({"blender", "pbr", "uv", "fbx", "obj", "gltf", "glb", "usd", "usdz", "hdr", "hdri", "rgb", "rgba", "2d", "3d"})
_COLOR_TAGS = frozenset("red orange yellow green blue purple pink gray grey black white brown gold silver beige cyan magenta navy teal 蓝 蓝色 红 红色 橙 橙色 黄 黄色 绿 绿色 紫 紫色 粉 粉色 灰 灰色 黑 黑色 白 白色 棕 棕色 金 金色 银 银色 青 青色 赤 赤色 オレンジ 黄色 緑 緑色 青 紫 ピンク 灰色 黒 白 茶色 金色 銀色 빨강 주황 노랑 초록 파랑 보라 분홍 회색 검정 흰색 갈색 금색 은색 빨간색 파란색 녹색".split())


def plain_color_tag(label: str) -> bool:
    return label.strip().casefold() in _COLOR_TAGS


def resolve_tag_language(preference: str, interface_locale: str) -> str:
    if preference in TAG_LANGUAGE_NAMES:
        return preference
    language = interface_locale.replace("-", "_").split("_", 1)[0].lower()
    return language if language in TAG_LANGUAGE_NAMES else "en"


def tag_matches_language(label: str, language: str) -> bool:
    """Flag obvious script mismatches; unfamiliar names remain reviewable."""
    letters = [unicodedata.name(char, "") for char in label if char.isalpha()]
    if language == "en":
        return bool(letters) and all("LATIN" in name for name in letters)
    if any(not word.isdecimal() and word.casefold() not in _NEUTRAL_TAG_WORDS for word in re.findall(r"[A-Za-z0-9]+", label)):
        return False
    allowed = {"zh": ("CJK",), "ja": ("CJK", "HIRAGANA", "KATAKANA"), "ko": ("HANGUL",)}[language]
    return bool(letters) and all("LATIN" in name or any(script in name for script in allowed) for name in letters)


@dataclass(frozen=True)
class TagOptions:
    language: str = "auto"
    limit: int = 8
    categories: tuple[str, ...] = ("subject", "style", "usage")
    prefer_existing: bool = True
    skip_tagged: bool = False
    auto_apply: bool = False


@dataclass(frozen=True)
class TagCandidate:
    label: str
    category: str
    uncertain: bool = False
    language_mismatch: bool = False


@dataclass
class TagProposal:
    asset_id: str
    candidates: tuple[TagCandidate, ...] = ()
    excluded: set[int] = field(default_factory=set)
    error: str = ""

    @property
    def selected(self) -> list[str]:
        return [tag.label for index, tag in enumerate(self.candidates) if index not in self.excluded]


@dataclass(frozen=True)
class TagReceipt:
    asset_id: str
    added: tuple[str, ...]
    after: tuple[str, ...]


def file_stamp(path: str) -> tuple[int, int, int]:
    source = Path(path)
    stat = source.stat()
    if not source.is_file() or not stat.st_size:
        raise ValueError("Asset file is missing")
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def parse_tags(text: str, options: TagOptions, vocabulary: tuple[str, ...] = ()) -> tuple[TagCandidate, ...]:
    raw = text.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    data = json.loads(raw)
    entries = data.get("tags") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise ValueError("The model returned invalid tags")
    known = {tag.casefold(): tag for tag in vocabulary} if options.prefer_existing else {}
    result, seen = [], set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("The model returned invalid tags")
        label, category = entry.get("label"), entry.get("category")
        if category == "color" and "color" not in options.categories:
            continue
        if not isinstance(label, str) or category not in options.categories or type(entry.get("uncertain", False)) is not bool:
            raise ValueError("The model returned invalid tags")
        label = label.strip()
        if not label or len(label) > 64 or any(char in label for char in ",，\n\r\x00"):
            raise ValueError("The model returned invalid tags")
        label = known.get(label.casefold(), label)
        if "color" not in options.categories and plain_color_tag(label):
            continue
        if label.casefold() not in seen:
            seen.add(label.casefold())
            mismatch = not tag_matches_language(label, options.language)
            result.append(TagCandidate(label, category, entry.get("uncertain", False) or mismatch, mismatch))
        if len(result) >= options.limit:
            break
    if not result:
        raise ValueError("The model returned no usable tags")
    return tuple(result)


def append_tags(store: AssetLibraryStore, proposals: tuple[TagProposal, ...]) -> tuple[TagReceipt, ...]:
    def mutate(snapshot: AssetLibrarySnapshot) -> tuple[TagReceipt, ...]:
        receipts = []
        for proposal in proposals:
            asset = snapshot.assets.get(proposal.asset_id)
            if asset is None or asset.hidden or proposal.error:
                raise ValueError("The asset changed; review tags again")
            seen = {value.casefold() for value in asset.tags}
            added = []
            for label in proposal.selected:
                if label.casefold() not in seen:
                    seen.add(label.casefold())
                    added.append(label)
            if added:
                asset.tags.extend(added)
                asset.updated_at = time.time()
                receipts.append(TagReceipt(asset.id, tuple(added), tuple(asset.tags)))
        return tuple(receipts)
    return store.transaction(mutate)[1]


def undo_tags(store: AssetLibraryStore, receipts: tuple[TagReceipt, ...]) -> tuple[str, ...]:
    """Skip edited tag lists rather than erase a later user decision."""
    def mutate(snapshot: AssetLibrarySnapshot) -> tuple[str, ...]:
        skipped = []
        for receipt in receipts:
            asset = snapshot.assets.get(receipt.asset_id)
            if asset is None or tuple(asset.tags) != receipt.after:
                skipped.append(receipt.asset_id)
                continue
            asset.tags = [tag for tag in asset.tags if tag not in receipt.added]
            asset.updated_at = time.time()
        return tuple(skipped)
    return store.transaction(mutate)[1]
