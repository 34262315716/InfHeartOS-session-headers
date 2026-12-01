"""Typed, task-owned results and exact text handoffs, independent of UI objects."""
from __future__ import annotations

from copy import deepcopy
from collections import Counter
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
import uuid
from ..assets.bindings import ATOMIC_REFERENCE_TOKEN_RE


_TOKEN = re.compile(r"\[\[(?:asset|attachment):[^\]]+\]\]|(?:" + ATOMIC_REFERENCE_TOKEN_RE.pattern + ")")


@dataclass
class CardResult:
    id: str
    card_id: str
    title: str
    kind: str = "text"
    status: str = "prepared"
    created_at: float = field(default_factory=time.time)
    origin: dict = field(default_factory=dict)
    source_text: str = ""
    selection: tuple = ()
    text: str = ""
    assets: list = field(default_factory=list)
    objects: list = field(default_factory=list)
    session_id: str = ""
    run_id: str = ""
    message_id: str = ""
    task_id: str = ""
    upstream_id: str = ""
    configuration: dict = field(default_factory=dict)
    error: str = ""
    references_valid: bool = True
    applied_before: str | None = None
    applied_after: str | None = None
    applied_selection: tuple = ()
    applied_origin: dict = field(default_factory=dict)
    # "rewrite" or "translate": a text action run on its own, applied in place when it returns.
    action: str = ""


_HANGUL = re.compile(r"[\uac00-\ud7af\u1100-\u11ff]")
_KANA = re.compile(r"[\u3040-\u30ff]")
_HAN = re.compile(r"[\u4e00-\u9fff]")
# The language a Translate action writes, by interface language; the instruction names it.
TRANSLATION_LANGUAGES = {"zh_HANS": "Simplified Chinese", "ja_JP": "Japanese", "ko_KR": "Korean",
                         "en_US": "English"}
# Whole sentences per language (not a translated language name in a template), so each reads naturally.
TRANSLATE_INSTRUCTIONS = {
    "Simplified Chinese": "Translate the following text into Simplified Chinese:",
    "Japanese": "Translate the following text into Japanese:",
    "Korean": "Translate the following text into Korean:",
    "English": "Translate the following text into English:",
}
TRANSLATE_TIPS = {
    "Simplified Chinese": "Translate into Simplified Chinese",
    "Japanese": "Translate into Japanese",
    "Korean": "Translate into Korean",
    "English": "Translate into English",
}


def text_language(text: str) -> str:
    """The locale a text is written in, from its script: Korean, Japanese, Chinese, else English."""
    if _HANGUL.search(text):
        return "ko_KR"
    if _KANA.search(text):
        return "ja_JP"
    if _HAN.search(text):
        return "zh_HANS"
    return "en_US"


def translation_target(text: str, locale: str) -> str:
    """Into the interface language; text already in it goes into English (Chinese for English text)."""
    interface = locale if locale in TRANSLATION_LANGUAGES else "zh_HANS"
    if text_language(text) != interface:
        return TRANSLATION_LANGUAGES[interface]
    return "English" if interface != "en_US" else "Simplified Chinese"


def capture_text_source(target):
    """Freeze exact raw offsets; duplicate text is never resolved by searching."""
    text = str(target.read())
    selected = str(target.selection())
    span = target.selection_range()
    if not span or len(span) != 2:
        raise ValueError("Select the text again before starting this action")
    start, end = sorted(map(int, span))
    if not (0 <= start < end <= len(text)) or text[start:end] != selected:
        raise ValueError("The selected text changed; select it again")
    origin = deepcopy(target.origin or {})
    if origin.get("kind") not in {"genesis", "generation", "conversation"}:
        raise ValueError("This input does not support returning results yet")
    references = tuple(getattr(target, "references", lambda: ())() or origin.get("references", ()))
    normalized = []
    for item in references:
        if not isinstance(item, dict):
            continue
        span = item.get("span")
        span = span if isinstance(span, (tuple, list)) and len(span) == 2 else (-1, -1)
        normalized.append(dict(item, start=item.get("start", span[0]), end=item.get("end", span[1]),
            label=item.get("token") or item.get("label", ""), display_label=item.get("label", ""),
            raw_token=item.get("token") or item.get("raw_token", "")))
    references = normalized
    if references:
        origin["references"] = references
    allowed = {(item.get("start"), item.get("end")) for item in references if isinstance(item, dict)}
    if any(start < b and end > a and ((a, b) not in allowed or not start <= a < b <= end)
           for a, b in target.token_spans()):
        raise ValueError("Select each resource reference as a complete label")
    if _TOKEN.search(selected) and not references:
        raise ValueError("Choose text without resource mentions for this action")
    return origin, text, (start, end)


def prepare_reference_text(origin, text, selection):
    """Opaque placeholders preserve a frozen reference exactly once across AI edits."""
    start, end = selection
    value = text[start:end]
    references = []
    for item in origin.get("references", ()):
        a, b = item.get("start", -1), item.get("end", -1)
        if a < end and b > start:
            # Built-in generation references are validated by the prompt
            # projection and normally have no asset-library binding UUID.
            owned = (item.get("item") or item.get("binding_id") or
                     (origin.get("kind") == "generation" and item.get("raw_token")
                      and _TOKEN.fullmatch(item["raw_token"])))
            if (not start <= a < b <= end or text[a:b] != item.get("label")
                    or not owned):
                raise ValueError("The selected resource reference is unavailable")
            references.append(deepcopy(item))
    for index, item in enumerate(references):
        item["placeholder"] = "{{IHO_REF_" + str(index + 1) + "}}"
    if references and re.search(r"\{\{IHO_REF_\d+\}\}", value):
        raise ValueError("The selected text already contains a reserved resource placeholder")
    for item in sorted(references, key=lambda item: item["start"], reverse=True):
        value = value[:item["start"] - start] + item["placeholder"] + value[item["end"] - start:]
    return value, references


def restore_reference_text(origin, value):
    references = origin.get("reference_contract", ())
    if not references:
        return value
    expected = {item["placeholder"] for item in references}
    found = re.findall(r"\{\{IHO_REF_\d+\}\}", value)
    if set(found) != expected or any(found.count(item) != 1 for item in expected) or _TOKEN.search(value):
        raise ValueError("The result changed a resource reference; revise it before applying")
    for item in references:
        value = value.replace(item["placeholder"], item.get("raw_token") or item["label"])
    return value


def rebase_reference_source(origin, text, selection):
    """Move existing owned references with an applied, then re-edited result."""
    contract = origin.get("reference_contract", ())
    if not contract:
        return origin
    groups = {}
    for reference in contract:
        token = reference.get("raw_token") or reference["label"]
        groups.setdefault(token, []).append(reference)
    start, end = selection
    pattern = re.compile("|".join(re.escape(token) for token in sorted(groups, key=len, reverse=True)))
    found = list(pattern.finditer(text[start:end]))
    if Counter(match.group() for match in found) != Counter({token: len(items) for token, items in groups.items()}):
        raise ValueError("The result changed a resource reference; revise it before applying")
    references = []
    for match in found:
        reference = deepcopy(groups[match.group()].pop(0))
        reference.update(start=start + match.start(), end=start + match.end(), label=match.group())
        references.append(reference)
    result = deepcopy(origin)
    result["references"] = references
    return result


def reusable_result_text(record):
    """Every text destination uses the same attachment ownership boundary."""
    value = str(record.text).strip()
    if not record.references_valid:
        raise ValueError("The result changed a resource reference; revise it before applying")
    if record.origin.get("reference_contract"):
        raise ValueError("Resource references can only return to their original input")
    if not value:
        raise ValueError("This result has no text to apply")
    if _TOKEN.search(value):
        raise ValueError("A text result cannot create resource references")
    return value


def readable_result_text(record, value=None):
    """Inspection and clipboard show owned reference labels, never private IDs."""
    value = str(record.text if value is None else value)
    replacements = {item.get("raw_token") or item["label"]: item.get("display_label") or item["label"]
                    for item in record.origin.get("reference_contract", ())}
    if replacements:
        pattern = re.compile("|".join(re.escape(token) for token in sorted(replacements, key=len, reverse=True)))
        value = pattern.sub(lambda match: replacements[match.group()], value)
    return value


def result_text_edit(record, current, mode="replace", *, expected=None):
    """No automatic merge or attachment invention; explicit writes stay undoable."""
    if not record.references_valid:
        raise ValueError("The result changed a resource reference; revise it before applying")
    if record.origin.get("reference_contract"):
        value = str(record.text).strip()
        expected_tokens = Counter(item.get("raw_token") or item["label"] for item in record.origin["reference_contract"])
        if not value or any(value.count(token) != count for token, count in expected_tokens.items()):
            raise ValueError("The result changed a resource reference; revise it before applying")
        if any(match.group() not in expected_tokens for match in _TOKEN.finditer(value)):
            raise ValueError("A text result cannot create resource references")
    else:
        value = reusable_result_text(record)
    if expected is not None and current != expected:
        raise ValueError("The draft changed again; review the latest text")
    if mode == "append":
        return current + ("\n" if current and not current.endswith("\n") else "") + value
    if mode == "replace_all":
        # Even explicit replacement preserves attached-resource token text.
        remaining = Counter(match.group() for match in _TOKEN.finditer(value))
        mentions = []
        for match in _TOKEN.finditer(current):
            token = match.group()
            if remaining[token]:
                remaining[token] -= 1
            else:
                mentions.append(token)
        return value + (("\n" + " ".join(mentions)) if mentions else "")
    if current != record.source_text:
        raise ValueError("The original draft changed; compare before applying")
    if len(record.selection) != 2:
        raise ValueError("This result has no original text selection")
    start, end = record.selection
    if not (0 <= start < end <= len(current)):
        raise ValueError("The original selection is unavailable")
    return current[:start] + value + current[end:]


class CardResultStore:
    """One atomic file per invocation: concurrent windows cannot lose other runs."""

    def __init__(self, directory=None):
        self.directory = Path(directory) / "card_results" if directory else None
        self.records = {}
        self.revision = 0
        if self.directory and self.directory.is_dir():
            for path in sorted(self.directory.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:256]:
                try:
                    if path.stat().st_size > 4 * 1024 * 1024:
                        continue
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(data, dict) or data.get("schema") != 1:
                        continue
                    raw = data["result"]
                    record = CardResult(**raw)
                    if record.id != path.stem or len(record.id) != 32:
                        continue
                    if not isinstance(record.created_at, (int, float)) or not math.isfinite(record.created_at):
                        continue
                    if (not isinstance(record.origin, dict) or not isinstance(record.configuration, dict)
                            or not isinstance(record.applied_origin, dict) or type(record.references_valid) is not bool):
                        continue
                    if not isinstance(record.assets, list) or not all(isinstance(item, dict) for item in record.assets):
                        continue
                    if not isinstance(record.objects, list) or not all(isinstance(item, dict) for item in record.objects):
                        continue
                    if not all(isinstance(getattr(record, key), str) for key in
                               ('id', 'card_id', 'title', 'kind', 'status', 'source_text', 'text', 'session_id', 'run_id', 'message_id', 'error', 'action')):
                        continue
                    record.selection = tuple(record.selection)
                    record.applied_selection = tuple(record.applied_selection)
                    if any(span and (len(span) != 2 or not all(isinstance(value, int) for value in span))
                           for span in (record.selection, record.applied_selection)):
                        continue
                    self.records[record.id] = record
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    continue

    def create(self, card_id, title, **kwargs):
        record = CardResult(uuid.uuid4().hex, str(card_id), str(title), **kwargs)
        self.save(record)
        return record

    def save(self, record):
        if self.directory:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / (record.id + ".json")
            fd, name = tempfile.mkstemp(prefix=record.id + ".", suffix=".tmp", dir=self.directory)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    json.dump({"schema": 1, "result": asdict(record)}, stream, ensure_ascii=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(name, path)
            finally:
                if os.path.exists(name):
                    os.unlink(name)
        self.records[record.id] = record
        self.revision += 1

    def snapshot(self):
        return tuple(sorted(self.records.values(), key=lambda item: item.created_at, reverse=True))


def origin_identity(origin):
    kind = origin.get("kind", "")
    keys = {"conversation": ("session_id", "message_id"), "genesis": ("session_id", "field"),
            "generation": ("generation_type", "model_identity", "field")}.get(kind, ())
    return (kind, *(str(origin.get(key, "prompt" if key == "field" else "")) for key in keys)) if keys else ()
