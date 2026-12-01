"""Deterministic, offline suggestions for a frozen scene selection.

Build once when an action surface opens; the UI owns slicing and translating
the returned messages. This module never inspects Blender, files, or providers.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import TYPE_CHECKING

from ..gui.asset_drag_payload import iter_asset_leaves, iter_asset_payloads
from .action_registry import ACTION_IDS, get_action_spec
from .models import SelectionSnapshot, snapshot_options
from ..cards.recommendations import ACTION_ALIASES, canonical_action, recommendation_family

if TYPE_CHECKING:
    from ..cards.context import ContextOffer


@dataclass(frozen=True)
class Suggestion:
    id: str
    label: str
    reason: str
    enabled: bool = True
    disabled_reason: str = ""
    icon: str = ""
    category: str = "local"
    execution_mode: str = "local"
    requires_confirmation: bool = False
    confidence: float = 1.0
    target: str = ""
    source: str = "local"

    def to_dict(self) -> dict:
        """Return the small persisted/UI payload, omitting implementation details."""
        return {
            "id": self.id, "label": self.label, "reason": self.reason,
            "enabled": self.enabled, "disabled_reason": self.disabled_reason,
            "icon": self.icon, "category": self.category,
            "execution_mode": self.execution_mode,
            "requires_confirmation": self.requires_confirmation,
            "confidence": self.confidence, "target": self.target,
            "source": self.source,
        }


@dataclass(frozen=True)
class SuggestionContext:
    # None exposes all implemented entry points; an explicit set is an allowlist.
    # The snapshot is the sole payload owner, so targets cannot disagree here.
    available_action_ids: frozenset[str] | None = None
    busy: bool = False
    has_task: bool = False
    analysis_available: bool = False
    # Optional context captured when the action surface opens.  These fields
    # are deliberately plain values so callers can build a snapshot without
    # touching Blender or the provider on the draw path.
    goal: str = ""
    workflow_stage: str = ""
    recent_action_ids: tuple[str, ...] = ()
    dismissed_action_ids: tuple[str, ...] = ()
    user_mode: str = "balanced"
    object_features: frozenset[str] = frozenset()


def context_snapshot(*, goal: str = "", workflow_stage: str = "",
                     recent_action_ids=(), dismissed_action_ids=(),
                     user_mode: str = "balanced", object_features=(),
                     available_action_ids=None, busy: bool = False,
                     has_task: bool = False, analysis_available: bool = False) -> SuggestionContext:
    """Create a safe, immutable context snapshot for dynamic suggestions.

    UI callers may pass transient lists or untrusted values; normalising here
    keeps ranking deterministic and prevents arbitrary action ids from leaking
    into the suggestion result.  The function has no Blender/provider side
    effects and is therefore suitable for caching between redraws.
    """
    def _ids(values):
        if isinstance(values, str):
            values = (values,)
        if not isinstance(values, (tuple, list, set, frozenset)):
            return ()
        return tuple(dict.fromkeys(value.strip() for value in values
                                   if isinstance(value, str) and value.strip() in _KNOWN_IDS))

    if isinstance(object_features, str):
        object_features = (object_features,)
    features = frozenset(value.strip().casefold() for value in (object_features or ())
                         if isinstance(value, str) and value.strip())
    mode = str(user_mode or "balanced").strip().casefold()
    if mode not in {"balanced", "explore", "production", "learning"}:
        mode = "balanced"
    return SuggestionContext(
        available_action_ids=(frozenset(_ids(available_action_ids))
                              if available_action_ids is not None else None),
        busy=bool(busy), has_task=bool(has_task), analysis_available=bool(analysis_available),
        goal=_bounded_text(str(goal or ""), 240),
        workflow_stage=_bounded_text(str(workflow_stage or ""), 80),
        recent_action_ids=_ids(recent_action_ids),
        dismissed_action_ids=_ids(dismissed_action_ids),
        user_mode=mode, object_features=features,
    )


# Verbose alias for callers that prefer an action-oriented name.
build_context_snapshot = context_snapshot


_ORDER = (
    "capture_image", "copy_image", "export_image", "send_reference",
    "send_genesis", "prepare_model", "prepare_video", "refine_model", "image_to_scene", "think", "write_intent",
)
_KNOWN_IDS = ACTION_IDS | frozenset(_ORDER)
_ICONS = {
    "capture_image": "media/camera",
    "copy_image": "tools/image/copy",
    "export_image": "context_menu/export",
    "send_reference": "commands/create_reference_board",
    "send_genesis": "navigation/roles",
    "prepare_model": "generation/model",
    "prepare_video": "generation/video",
    "refine_model": "generation/model",
    "image_to_scene": "navigation/workflows",
    "think": "prompt/light",
    "write_intent": "prompt/optimize",
}
_IMAGE_KINDS = frozenset({"image", "video", "model", "group"})
_ATTACHMENT_KINDS = _IMAGE_KINDS | {"audio"}


def _clean_ids(values) -> tuple[str, ...]:
    if not isinstance(values, (tuple, list)):
        return ()
    return tuple(dict.fromkeys(value for value in values
                               if isinstance(value, str) and (value in _KNOWN_IDS or
                                  value.startswith("card:") and 5 < len(value) <= 160)))


def read_personalization(raw: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Read a preference value without IO; invalid or newer data falls back safely."""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError, RecursionError):
        return (), ()
    if not isinstance(data, dict) or data.get("version", 1) != 1:
        return (), ()
    hidden = _clean_ids(data.get("hidden", ()))
    pinned = tuple(value for value in _clean_ids(data.get("pinned", ())) if value not in hidden)
    return pinned, hidden


def serialize_personalization(*, pinned=(), hidden=()) -> str:
    """Stable JSON suitable for a single RNA string preference; hidden wins ties."""
    hidden = _clean_ids(hidden)
    pinned = tuple(value for value in _clean_ids(pinned) if value not in hidden)
    return json.dumps({"version": 1, "pinned": pinned, "hidden": hidden},
                      ensure_ascii=False, separators=(",", ":"))


def _is_group(item) -> bool:
    return item.media_kind == "group" or bool(item.scene_objects) or item.model_structure == "group"


def build_suggestions(snapshot: SelectionSnapshot, context: SuggestionContext,
                      *, pinned=(), hidden=(), card_offers: tuple[ContextOffer, ...] | None = None,
                      suppressed_ids=()) -> tuple[Suggestion, ...]:
    """Return compatible suggestions in stable, user-adjustable priority order.

    Empty objects keep disabled image actions with their concrete explanation.
    A batch stays separate, while each resource group remains one logical input.
    Neither personalization nor availability overrides an action's type checks.
    """
    items = tuple(iter_asset_payloads(snapshot.payload))
    leaves = tuple(iter_asset_leaves(snapshot.payload))
    if not items:
        return ()
    options = {option.id: option for option in snapshot_options(snapshot)}
    # A point cloud in the scene takes image actions through a capture of it, as a model does.
    image_compatible = bool(leaves) and all(item.media_kind in _IMAGE_KINDS
                                            or (item.media_kind == "splat" and item.scene_object) for item in leaves)
    attachment_compatible = bool(leaves) and all(item.media_kind in _ATTACHMENT_KINDS
                                                 or (item.media_kind == "splat" and item.scene_object) for item in leaves)
    is_batch = len(items) > 1
    is_group = not is_batch and _is_group(items[0])
    only_video = all(item.media_kind == "video" for item in items)
    only_image = all(item.media_kind == "image" and item.source != "camera" for item in items)

    if is_batch:
        capture_reason = "Capture each selected asset separately"
        reference_reason = "Use each selected asset as a separate image reference"
        genesis_reason = "Keep the selected assets as separate attachments"
        prepare_reason = "Prepare separate image references from the selected assets"
    elif is_group:
        capture_reason = "Capture this resource group as one combined image"
        reference_reason = "Use this resource group as one combined image reference"
        genesis_reason = "Keep this resource group together as one attachment"
        prepare_reason = "Prepare one combined image reference from this resource group"
    elif only_video:
        capture_reason = "Save the frozen video frame as a reusable image"
        reference_reason = "Use the frozen video frame as an image reference"
        genesis_reason = "Keep the original video as an attachment"
        prepare_reason = "Prepare an image reference from the frozen video frame"
    elif only_image:
        capture_reason = "Reuse the selected image"
        reference_reason = "Use the selected image as an image reference"
        genesis_reason = "Keep the original image as an attachment"
        prepare_reason = "Prepare a generation draft using the selected image"
    else:
        capture_reason = "Capture the frozen view of the selected object"
        reference_reason = "Use the frozen object view as an image reference"
        genesis_reason = "Keep the selected asset in its original format"
        prepare_reason = "Prepare an image reference from the frozen object view"

    reasons = {
        "capture_image": capture_reason,
        "copy_image": "Copy the image results to the clipboard",
        "export_image": "Save reusable image results locally",
        "send_reference": reference_reason,
        "send_genesis": genesis_reason,
    }
    candidates = {}

    def add(action_id, label, reason, *, enabled=True, disabled_reason="", category="local"):
        if context.available_action_ids is not None and action_id not in context.available_action_ids:
            return
        if enabled and context.busy and action_id != "write_intent":
            enabled = False
            disabled_reason = "Wait for the current scene action to finish"
        spec = get_action_spec(action_id)
        candidates[action_id] = Suggestion(action_id, label, reason, enabled,
                                          "" if enabled else disabled_reason,
                                          _ICONS[action_id], category,
                                          spec.execution_mode if spec else "local",
                                          spec.requires_confirmation if spec else False)

    for action_id in _ORDER:
        option = options.get(action_id)
        if option is None:
            continue
        if not (attachment_compatible if action_id == "send_genesis" else image_compatible):
            continue
        add(action_id, option.label, reasons[action_id], enabled=option.enabled,
            disabled_reason=option.reason)

    if image_compatible:
        reference = options["send_reference"]
        for action_id, label in (("prepare_model", "Convert to 3D"),
                                 ("prepare_video", "Convert to video")):
            add(action_id, label, prepare_reason, enabled=reference.enabled,
                disabled_reason=reference.reason, category="prepare")

    # These destinations own a scene identity. File-only references first need
    # placement; mixed selections must not silently upgrade only their first item.
    if not is_batch and items[0].scene_object:
        reference = options["send_reference"]
        if items[0].media_kind == "model":
            add("refine_model", "Refine model", "Prepare a detailed version of this static model",
                enabled=reference.enabled, disabled_reason=reference.reason, category="prepare")
        elif only_image and not is_group:
            add("image_to_scene", "Image to scene", "Build an editable scene linked to this reference board",
                enabled=reference.enabled, disabled_reason=reference.reason, category="prepare")

    if attachment_compatible:
        analysis_issue = snapshot.issue or (
            "Configure an analysis model to use this action" if not context.analysis_available else "")
        add("think", "Help me think",
            "Request suggestions for the current task using the selected assets" if context.has_task
            else "Request possible next steps for the selected assets",
            enabled=not analysis_issue, disabled_reason=analysis_issue, category="analysis")
    add("write_intent", "Write an idea", "Describe what you want to do next", category="intent")

    if "image_to_scene" in candidates:
        priority = ("image_to_scene", "think", "send_reference")
    elif "refine_model" in candidates:
        priority = ("refine_model", "think", "capture_image")
    elif only_video:
        priority = ("capture_image", "prepare_model", "send_reference")
    elif only_image:
        priority = ("send_reference", "prepare_video", "prepare_model")
    else:
        priority = ("capture_image", "send_genesis", "think")
    hidden_ids = frozenset(_clean_ids(hidden))
    order = dict.fromkeys((*_clean_ids(pinned), *priority, *_ORDER))

    # A context-free call retains the historical stable order.  Once a caller
    # provides a goal, workflow stage, object features, or interaction history,
    # rank compatible actions by the user's likely next step.  This makes the
    # chips respond to what just happened instead of showing the same three
    # buttons for every asset while preserving deterministic tie-breaking.
    if any((context.goal, context.workflow_stage, context.object_features,
            context.recent_action_ids, context.dismissed_action_ids,
            context.user_mode != "balanced")):
        scores = {action_id: 0.0 for action_id in order}
        text = f"{context.goal} {context.workflow_stage}".casefold()
        keyword_weights = {
            "prepare_model": ("3d", "模型", "建模", "mesh", "model", "立体"),
            "prepare_video": ("视频", "动画", "video", "motion", "镜头"),
            "send_reference": ("参考", "图像", "图片", "image", "reference"),
            "export_image": ("导出", "保存", "交付", "export", "save"),
            "copy_image": ("复制", "剪贴板", "copy", "clipboard"),
            "think": ("分析", "建议", "检查", "问题", "analy", "inspect", "audit"),
            "send_genesis": ("agent", "附件", "场景", "genesis", "scene"),
            "capture_image": ("截图", "视角", "当前帧", "capture", "frame"),
            "write_intent": ("想法", "描述", "idea", "describe"),
        }
        for action_id, words in keyword_weights.items():
            scores[action_id] += 3.0 * sum(1 for word in words if word in text)
        stage_weights = {
            "blockout": {"send_reference": 1.5, "prepare_model": 1.0},
            "model": {"prepare_model": 2.0, "think": 0.5},
            "lookdev": {"send_reference": 1.0, "think": 1.5},
            "animation": {"prepare_video": 2.0, "capture_image": 0.5},
            "delivery": {"export_image": 2.5, "copy_image": 1.0},
        }
        stage = context.workflow_stage.casefold()
        for key, weights in stage_weights.items():
            if key in stage:
                for action_id, value in weights.items():
                    scores[action_id] += value
        feature_weights = {
            "transparent_background": {"prepare_model": 1.5, "send_reference": 1.0},
            "has_animation": {"prepare_video": 2.0, "capture_image": 0.5},
            "missing_material": {"think": 1.5, "send_reference": 0.5},
            "low_resolution": {"think": 1.0, "prepare_model": -0.5},
            "camera": {"capture_image": 1.5},
            "frozen_frame": {"capture_image": 1.0, "send_reference": 0.5},
        }
        for feature in context.object_features:
            for action_id, value in feature_weights.get(feature, {}).items():
                scores[action_id] += value
        mode_weights = {
            "explore": {"think": 2.0, "write_intent": 1.0},
            "production": {"prepare_model": 0.8, "prepare_video": 0.8,
                           "send_reference": 0.8, "export_image": 0.6},
            "learning": {"think": 1.5},
        }
        for action_id, value in mode_weights.get(context.user_mode, {}).items():
            scores[action_id] += value
        for action_id in context.recent_action_ids:
            scores[action_id] -= 2.0
        for action_id in context.dismissed_action_ids:
            scores[action_id] -= 1.0
        # Keep an action the user can perform ahead of disabled explanations;
        # this is especially important in explore mode when analysis is not
        # configured, and while another action is busy.
        order = tuple(action_id for action_id in order if action_id in candidates)
        # ``order`` also contains the global registry entries that may be
        # incompatible with this payload; rank only materialized candidates
        # so a dynamic context can never access a missing candidate.
        order = tuple(action_id for action_id in order if action_id in candidates)
        order_index = {action_id: index for index, action_id in enumerate(order)}
        order = tuple(sorted(
            order,
            key=lambda action_id: (action_id in context.recent_action_ids
                                   or action_id in context.dismissed_action_ids,
                                   not candidates[action_id].enabled,
                                   -scores[action_id], order_index[action_id])))
    result = tuple(candidates[action_id] for action_id in order
                   if action_id in candidates and action_id not in hidden_ids)
    if card_offers is None:
        return result
    return merge_card_suggestions(result, card_offers, pinned=pinned, hidden=hidden,
                                  suppressed_ids=suppressed_ids, busy=context.busy)


def merge_card_suggestions(actions: tuple[Suggestion, ...], cards: tuple[ContextOffer, ...], *,
                           pinned=(), hidden=(), suppressed_ids=(), busy: bool = False) -> tuple[Suggestion, ...]:
    """Project the same ranked cards into a menu; legacy IDs stay decodable."""
    hidden_ids = {canonical_action(value) for value in (*hidden, *suppressed_ids)}
    pinned_ids = tuple(canonical_action(value) for value in pinned)
    entries = [Suggestion("card:" + offer.card_id, offer.title, offer.description,
                          offer.state in {"ready", "adaptable"} and not busy,
                          "Wait for the current scene action to finish" if busy else offer.reason,
                          offer.icon, "card", "local" if offer.card_id.startswith("local:") else "draft")
               for offer in cards if offer.state in {"ready", "adaptable"}]
    entries.extend(action for action in actions if action.id not in ACTION_ALIASES and action.id != "write_intent")
    # Disabled explanations remain available in More; they never displace a
    # ready recommendation. Pinning can promote only an existing valid route.
    entries = [entry for entry in entries if entry.id not in hidden_ids
               and recommendation_family(entry.id) not in suppressed_ids]
    original_order = {entry.id: index for index, entry in enumerate(entries)}
    return tuple(sorted(entries, key=lambda entry: (not entry.enabled,
        entry.id not in pinned_ids, pinned_ids.index(entry.id) if entry.id in pinned_ids else original_order[entry.id])))


_STRUCTURED_KEYS = ("suggestions", "actions", "next_steps", "recommendations")
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
_MAX_LABEL = 48
_MAX_REASON = 240
MAX_SUGGESTION_TARGET = 2048
_MAX_TARGET = MAX_SUGGESTION_TARGET


def _bounded_text(value, limit):
    if not isinstance(value, str):
        return ""
    value = " ".join(value.split())
    return value[:limit].rstrip()


def _decode_structured(value):
    """Decode a JSON object/array, tolerating a fenced model response."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    match = _FENCE_RE.match(text)
    if match:
        text = match.group(1).strip()
    try:
        return json.loads(text)
    except (TypeError, ValueError, RecursionError):
        # Models occasionally prefix a short sentence.  Decode the first
        # complete JSON value without attempting to interpret arbitrary text.
        decoder = json.JSONDecoder()
        for index, char in enumerate(text):
            if char not in "[{":
                continue
            try:
                parsed, _end = decoder.raw_decode(text[index:])
            except (ValueError, RecursionError):
                continue
            if (isinstance(parsed, list)
                    or isinstance(parsed, dict) and any(key in parsed for key in _STRUCTURED_KEYS)):
                return parsed
    return None


def parse_structured_suggestions(value, *, available_action_ids=None,
                                  max_items=3) -> tuple[Suggestion, ...]:
    """Parse adviser actions into executable, allowlisted suggestion chips.

    Unknown actions, malformed entries, empty labels, and non-object roots are
    ignored.  Execution metadata always comes from ``ActionSpec``; the model
    can provide wording, target metadata, and confidence only.  The caller
    must still validate the target against its current frozen snapshot.
    """
    try:
        max_items = max(0, min(12, int(max_items)))
    except (TypeError, ValueError):
        max_items = 3
    if not max_items:
        return ()
    root = _decode_structured(value)
    if isinstance(root, dict):
        entries = next((root[key] for key in _STRUCTURED_KEYS if isinstance(root.get(key), list)), ())
    elif isinstance(root, list):
        entries = root
    else:
        return ()
    result, seen = [], set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        action_id = entry.get("action_id", entry.get("action", entry.get("id")))
        spec = get_action_spec(action_id, available_action_ids=available_action_ids)
        if spec is None:
            continue
        label = _bounded_text(entry.get("label") or entry.get("title") or spec.label, _MAX_LABEL)
        if not label:
            continue
        reason = _bounded_text(entry.get("reason") or entry.get("description") or "", _MAX_REASON)
        target = _bounded_text(entry.get("target") or entry.get("target_id") or "", _MAX_TARGET)
        if spec.id == "followup" and not target:
            continue
        identity = (spec.id, target.casefold()) if spec.id == "followup" else (spec.id, "")
        if identity in seen:
            continue
        if spec.id == "followup" and sum(item.id == "followup" for item in result) >= 3:
            continue
        try:
            confidence = float(entry.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))
        result.append(Suggestion(spec.id, label, reason, True, "", spec.icon,
                                 spec.category, spec.execution_mode,
                                 spec.requires_confirmation, confidence, target, "ai"))
        seen.add(identity)
        if len(result) >= max_items:
            break
    return tuple(result)


def structured_suggestion_prompt() -> str:
    """Compatibility alias for the single registry-owned response contract."""
    from .action_registry import structured_suggestion_prompt as prompt
    return prompt()


_QUOTED_REQUEST = re.compile(r'“([^”\n]{4,200})”|「([^」\n]{4,200})」|"([^"\n]{4,200})"')
_REQUEST_START = re.compile(
    r"^(?:(?:请|帮我|替我|先|再|把|将|根据|用|给|为|让|我想|我要|我希望)"
    r"|(?:优化|调整|生成|制作|创建|设计|渲染|建模|编辑|检查|分析|搭建|修改|修复|做|查看|导出)"
    r"|(?:please\s+|help\s+me\s+|create\s+|make\s+|render\s+|generate\s+|"
    r"optimi[sz]e\s+|adjust\s+|inspect\s+|build\s+|edit\s+|design\s+))", re.IGNORECASE)
_CHOICE_QUESTION = re.compile(
    r"(?:你|您)(?:现在|接下来)?(?:是)?(?:想要|希望|想|要)([^。！？!?\n]{4,220})[？?]")
_ENGLISH_CHOICE = re.compile(
    r"(?:would\s+you\s+like\s+to|do\s+you\s+want\s+to)\s+([^.!?\n]{6,220})\?", re.IGNORECASE)


def extract_followup_suggestions(text: str, *, max_items=3) -> tuple[Suggestion, ...]:
    """Use explicit quoted requests or alternatives, never a generic fake action.

    This intentionally conservative fallback does not infer a command from an
    arbitrary sentence. Providers can supply a richer structured result.
    """
    if not isinstance(text, str) or not text.strip():
        return ()
    try:
        max_items = max(0, min(3, int(max_items)))
    except (TypeError, ValueError):
        max_items = 3
    if not max_items:
        return ()
    text = _FENCE_RE.sub("", text)
    candidates = []
    for match in _QUOTED_REQUEST.finditer(text):
        candidate = next(value for value in match.groups() if value is not None).strip()
        if _REQUEST_START.match(candidate):
            candidates.append(candidate)
    if not candidates:
        for pattern in (_CHOICE_QUESTION, _ENGLISH_CHOICE):
            for match in pattern.finditer(text):
                body = match.group(1).strip()
                if not re.search(r"还是|或者|或是|\bor\b", body, re.IGNORECASE):
                    continue
                for choice in re.split(r"(?:，?\s*(?:还是|或者|或是)\s*|[、，]|,?\s+or\s+)", body, flags=re.IGNORECASE):
                    choice = choice.strip(" ，,。.")
                    if not 2 <= len(choice) <= 120:
                        continue
                    if _REQUEST_START.match(choice):
                        candidates.append(choice)
                    elif pattern is _CHOICE_QUESTION:
                        candidates.append("我想" + choice)
                    else:
                        candidates.append("I want to " + choice)
    spec = get_action_spec("followup")
    values, seen = [], set()
    for candidate in candidates:
        target = _bounded_text(candidate, _MAX_TARGET)
        if target.casefold() in seen:
            continue
        seen.add(target.casefold())
        label = _bounded_text(re.sub(r"^(?:请|帮我|替我|我想|我要)", "", target), _MAX_LABEL)
        values.append(Suggestion(spec.id, label or target, target, icon=spec.icon,
                                 category=spec.category, execution_mode=spec.execution_mode,
                                 target=target, source="text"))
        if len(values) >= max_items:
            break
    return tuple(values)


def _forced_followup_target(text: str, media_kinds=(), *, goal: str = "",
                            workflow_stage: str = "") -> tuple[str, str, str]:
    """Build one contextual, safe request when the adviser omitted chips.

    This is intentionally a *conversation* action.  It never guesses an
    operator or silently mutates a scene; the normal send/permission flow still
    handles the returned request.  The wording is derived from the reply and
    current media so ``ALWAYS`` mode does not degenerate into a fixed menu.
    """
    text = " ".join(str(text or "").split())
    context = " ".join(part for part in (str(goal or "").strip(),
                                          str(workflow_stage or "").strip(), text)
                       if part)
    folded = context.casefold()
    kinds = frozenset(str(kind).strip().casefold() for kind in (media_kinds or ()) if kind)

    # Prefer a concrete next step suggested by the assistant's own wording.
    # Keep this bounded: the original reply is context, not an executable tool
    # or an untrusted path.
    sentences = [part.strip(" \t\r\n-•") for part in
                 re.split(r"(?<=[。！？!?])\s+|\n+", text) if part.strip()]
    tail = sentences[-1] if sentences else ""
    if len(tail) > 120:
        tail = tail[-120:]

    if "image" in kinds or "图像" in kinds or "图片" in kinds:
        if any(word in folded for word in ("3d", "模型", "建模", "model", "mesh")):
            return ("生成3D模型", "请基于当前图像生成一个可编辑的3D模型。",
                    "根据当前图像和回复中的模型意图生成下一步")
        if any(word in folded for word in ("视频", "动画", "video", "motion")):
            return ("制作视频", "请基于当前图像制作一段视频。",
                    "根据当前图像和回复中的视频意图生成下一步")
        if any(word in folded for word in ("去背景", "抠图", "透明背景", "remove background")):
            return ("去除背景", "请去除当前图像背景并保留主体。",
                    "根据当前图像和回复中的背景处理意图生成下一步")
        if any(word in folded for word in ("优化", "增强", "调整", "构图", "风格", "修复", "upscal", "enhanc")):
            return ("优化当前图像", "请根据上面的建议优化当前图像。",
                    "根据当前图像和回复中的图像优化意图生成下一步")
        return ("继续处理图像", "请基于当前图像继续完成上面讨论的任务。",
                "根据当前图像和最近回复生成下一步")
    if "video" in kinds or "视频" in kinds:
        if any(word in folded for word in ("当前帧", "截图", "frame", "参考")):
            return ("提取当前帧", "请提取当前视频帧并将它作为图像参考。",
                    "根据当前视频和回复中的帧/参考意图生成下一步")
        return ("继续处理视频", "请基于当前视频继续完成上面讨论的任务。",
                "根据当前视频和最近回复生成下一步")
    if "model" in kinds or "模型" in kinds or "mesh" in kinds:
        if any(word in folded for word in ("渲染", "render", "效果图")):
            return ("渲染当前模型", "请为当前模型制作一张渲染图。",
                    "根据当前模型和回复中的渲染意图生成下一步")
        if any(word in folded for word in ("材质", "灯光", "拓扑", "优化", "调整", "修复", "改进")):
            return ("优化当前模型", "请根据上面的建议优化当前模型。",
                    "根据当前模型和回复中的优化意图生成下一步")
        return ("分析当前模型", "请检查当前模型并给出下一步可执行的改进。",
                "根据当前模型生成下一步")
    if "audio" in kinds or "音频" in kinds:
        return ("分析当前音频", "请分析当前音频并给出下一步可执行的处理方案。",
                "根据当前音频生成下一步")

    # With no typed media, inspect the assistant's wording before using the
    # generic tail.  The previous ordering treated every non-empty reply as a
    # request to "继续处理", which made ALWAYS mode appear fixed and ignored
    # clear intents such as rendering, optimisation, or analysis.
    if any(word in folded for word in (
            "生成3d", "生成 3d", "三维模型", "生成模型", "模型生成", "建模", "转3d",
            "convert to 3d", "generate a model")):
        return ("生成3D模型", "请根据上面的方案生成一个可编辑的3D模型。",
                "回复包含模型生成意图")
    if any(word in folded for word in (
            "生成视频", "制作视频", "视频生成", "转视频", "video generation",
            "generate a video", "make a video")):
        return ("制作视频", "请根据上面的方案制作一段视频。",
                "回复包含视频生成意图")
    if any(word in folded for word in ("渲染", "render", "出图", "产品图")):
        return ("制作产品渲染", "请为当前模型制作一张产品渲染图。",
                "回复包含渲染意图")
    if any(word in folded for word in ("优化", "调整", "修复", "材质", "结构", "细节", "improv", "optim")):
        return ("优化当前模型", "请根据上面的建议优化当前模型的结构、材质和细节。",
                "回复包含模型优化意图")
    if any(word in folded for word in ("分析", "建议", "方案", "analy", "recommend")):
        return ("继续分析", "请根据上面的分析给出下一步可执行方案。",
                "回复包含分析内容，继续推进当前任务")

    if tail and len(tail) >= 8:
        # Quoting the bounded tail makes the fallback specific to this reply;
        # it also gives the model enough context without replaying the whole
        # transcript into a newly submitted user message.
        target = f"请基于上面的回复继续处理：{tail}"
        return ("继续处理", _bounded_text(target, _MAX_TARGET),
                "根据助手刚才的结论继续推进当前任务")
    if workflow_stage:
        return ("推进当前阶段", f"请继续完成当前{workflow_stage}阶段，并给出下一步结果。",
                "根据当前工作流阶段生成下一步")
    return ("继续当前任务", "请继续完成当前任务，并给出下一步结果。",
            "根据当前会话生成下一步")


def build_forced_followup_suggestion(text: str, *, media_kinds=(), goal: str = "",
                                     workflow_stage: str = "", excluded_targets=()) -> Suggestion | None:
    """Return one deterministic fallback for the ``ALWAYS`` suggestion policy.

    ``excluded_targets`` is used by callers that remember clicked/dismissed
    requests.  Returning ``None`` in that case is preferable to repeating a
    request the user explicitly rejected.
    """
    label, target, reason = _forced_followup_target(
        text, media_kinds, goal=goal, workflow_stage=workflow_stage)
    excluded = {str(value).strip().casefold() for value in (excluded_targets or ())
                if str(value).strip()}
    if target.casefold() in excluded:
        return None
    spec = get_action_spec("followup")
    return Suggestion(spec.id, label, reason, icon=spec.icon, category=spec.category,
                      execution_mode=spec.execution_mode,
                      requires_confirmation=spec.requires_confirmation,
                      confidence=0.35, target=_bounded_text(target, _MAX_TARGET),
                      source="fallback")


def build_conversation_suggestions(text: str, *, media_kinds=(), force: bool = False,
                                   goal: str = "", workflow_stage: str = "",
                                   excluded_targets=()) -> tuple[Suggestion, ...]:
    """Finalize one reply using model choices, prose, media, or forced fallback.

    ``force`` is opt-in for the ALWAYS policy and preserves the historical
    empty result for AUTO/MANUAL callers.
    """
    excluded = {str(value).strip().casefold() for value in (excluded_targets or ())
                if str(value).strip()}

    def available(values):
        return tuple(item for item in values
                     if not (item.id == "followup" and item.target.casefold() in excluded))

    def meaningful(values):
        """Drop provider chips that only restate a generic continue command.

        Providers occasionally follow the JSON contract but still emit a
        label/target such as ``继续处理``.  In forced mode those placeholders
        must yield to the contextual fallback below; otherwise every reply
        looks identical even when its prose names a concrete next step.
        """
        generic_labels = {"继续", "继续处理", "继续当前任务", "下一步", "继续推进"}
        generic_targets = {
            "请继续处理当前任务。", "请继续完成当前任务，并给出下一步结果。",
            "请基于上面的回复继续处理。", "请继续处理。",
        }
        return tuple(item for item in values if not (
            item.id == "followup"
            and (item.label.strip().casefold() in generic_labels
                 or item.target.strip().casefold() in {value.casefold() for value in generic_targets})
        ))

    parsed = available(parse_structured_suggestions(text))
    if parsed:
        if not force:
            return parsed
        specific = meaningful(parsed)
        if specific:
            return specific
    parsed = available(extract_followup_suggestions(text))
    if parsed:
        if not force:
            return parsed
        specific = meaningful(parsed)
        if specific:
            return specific
    kinds = frozenset(media_kinds)
    if "image" in kinds:
        actions = ("prepare_video", "prepare_model", "send_reference")
    elif "video" in kinds:
        actions = ("capture_image", "prepare_model", "send_genesis")
    elif "model" in kinds:
        actions = ("send_genesis", "send_reference")
    elif "audio" in kinds:
        actions = ("send_genesis",)
    else:
        if force:
            fallback = build_forced_followup_suggestion(
                text, media_kinds=media_kinds, goal=goal,
                workflow_stage=workflow_stage, excluded_targets=excluded_targets)
            return (fallback,) if fallback else ()
        return ()
    # If the provider omitted a structured contract, use the reply's actual
    # wording to rank the media actions.  The old fallback always returned the
    # same order, which made every answer look like a fixed menu.
    reply = str(text or "").casefold()
    intent_words = {
        "prepare_model": ("模型", "3d", "三维", "建模", "model", "mesh"),
        "prepare_video": ("视频", "动画", "镜头", "video", "motion"),
        "send_reference": ("参考", "图片", "图像", "reference", "image"),
        "capture_image": ("当前帧", "截图", "视角", "frame", "screenshot"),
        "send_genesis": ("agent", "附件", "场景", "genesis", "scene"),
    }
    scores = {action: sum(reply.count(word) for word in words)
              for action, words in intent_words.items()}
    ranked = tuple(sorted(actions, key=lambda action: (-scores.get(action, 0), actions.index(action))))
    # In ALWAYS mode a media-only response should not recreate the historical
    # fixed three-button menu.  If the reply contains no actionable intent,
    # materialise one contextual conversation request instead.
    if force and not any(scores.values()):
        fallback = build_forced_followup_suggestion(
            text, media_kinds=media_kinds, goal=goal,
            workflow_stage=workflow_stage, excluded_targets=excluded_targets)
        return (fallback,) if fallback else ()
    values = tuple(Suggestion(spec.id, spec.label,
                            "Based on the assets and the assistant reply" if scores.get(action, 0)
                            else "Use assets from this reply",
                            icon=spec.icon, category=spec.category,
                            execution_mode=spec.execution_mode,
                            requires_confirmation=spec.requires_confirmation)
                 for action in ranked if (spec := get_action_spec(action)) is not None)
    if force and not values:
        fallback = build_forced_followup_suggestion(
            text, media_kinds=media_kinds, goal=goal,
            workflow_stage=workflow_stage, excluded_targets=excluded_targets)
        return (fallback,) if fallback else ()
    return values


def upgrade_legacy_conversation_suggestions(text: str, values) -> list[dict]:
    """Replace earlier inert fallback chips when a historical view is loaded.

    The caller caches this pure result outside drawing. Genuine write_intent
    actions remain draft actions; only the old generic/echo fallback is retired.
    """
    if not isinstance(values, (list, tuple)):
        return []
    kept, has_legacy = [], False
    for value in values:
        if not isinstance(value, dict):
            continue
        action = value.get("id", value.get("action", value.get("action_id")))
        label, target = str(value.get("label", "")), str(value.get("target", ""))
        legacy = action == "write_intent" and (
            label in {"回答这个问题", "继续描述目标"}
            or label.startswith(("回答：", "继续描述："))
            or target.startswith("请继续回答上面的内容："))
        if legacy:
            has_legacy = True
        else:
            kept.append(dict(value))
    if has_legacy:
        kept.extend(item.to_dict() for item in extract_followup_suggestions(text))
    return kept


def strip_structured_suggestion_blocks(value: str) -> str:
    """Remove valid suggestion JSON from assistant prose before rendering it."""
    if not isinstance(value, str) or not value:
        return value or ""
    spans = []
    for match in _FENCE_RE.finditer(value):
        if parse_structured_suggestions(match.group(1)):
            spans.append(match.span())
    decoder = json.JSONDecoder()
    for index, char in enumerate(value):
        if char not in "[{":
            continue
        try:
            parsed, end = decoder.raw_decode(value[index:])
        except (ValueError, RecursionError):
            continue
        if parse_structured_suggestions(parsed):
            spans.append((index, index + end))
    if not spans:
        return value
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    cleaned = value
    for start, end in reversed(merged):
        cleaned = cleaned[:start] + cleaned[end:]
    return cleaned.rstrip()
