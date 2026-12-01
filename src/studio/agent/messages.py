"""Agent 内部消息格式辅助。

会话只保存本地附件路径；LLM 客户端在发请求前将:
  ``local_image`` -> OpenAI ``image_url`` / ``input_image``
  ``local_file``  -> OpenAI ``file`` / ``input_file`` (文档)
  目录、压缩包、音视频和不透明文件只投影为 attachment://, 不上传字节。
避免把大段 Base64 持久化到 session JSON。
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from ..core.asset_list import MediaType
from ..core.media_formats import MEDIA_FORMATS
from ..local_references.models import normalize_local_reference

TOOL_IMAGE_OBSERVATION = (
    "This is the latest image returned by a Blender tool. Compare it with the user's "
    "reference image and continue adjusting the scene when useful."
)
PROVIDER_IMAGE_OBSERVATION = (
    "These images were returned by the provider-native Responses "
    "image-generation tool and saved as session attachments: "
)
# Late subagent results are facts about what happened after the turn that
# started them ended (for example when the user stopped it); they are never
# adopted as approved work and never wake the conversation by themselves.
SUBAGENT_EVENT_OBSERVATION = (
    "Subagent updates that wait_subagents did not return, recorded after the turn that "
    "started them ended. They describe what actually happened: a cancelled or failed "
    "subagent may have applied part of its work. Treat them as facts, not as approved "
    "results, and inspect the current state before repeating related changes:\n"
)
# A Blender operation cannot be interrupted once it starts; when its tool call
# stopped waiting first, the eventual result arrives as this observation.
LATE_TOOL_RESULT_OBSERVATION = (
    "Results of earlier tool calls that were still running in Blender when the call "
    "stopped waiting. They record what actually happened; do not run these calls again:\n"
)
# A turn that ends while its task list still has unfinished items is reminded
# to continue instead of stopping and waiting for the user.
TODO_REMINDER_OBSERVATION = (
    "Task list reminder: your reply ended the turn while these items are still unfinished. "
    "Continue with the next item now; do not ask the user whether to continue. If an item "
    "is already done, cannot be done, or is no longer needed, update the task list with "
    "todo_write to say so, then finish:\n"
)
# A turn that changed the scene and is about to end without a passing scene check
# after its last change is reminded once to check it (one hero builds and checks).
SCENE_CHECK_REMINDER_OBSERVATION = (
    "Scene check reminder: you changed the scene after your last passing scene check. Before you "
    "finish, call verify_scene_contract with explicit acceptance criteria for what this task asked; "
    "if a criterion fails, fix it and check again, then finish."
)
_LEGACY_SUBAGENT_EVENT_OBSERVATION = (
    "Subagent completion updates that were not previously returned by wait_subagents. "
    "Use these results as context for the user's next request:\n"
)
# user 角色但不是用户回合的模型观察消息: 只进 api_messages, 不进 transcript。
# 上下文压缩边界与 transcript 消息的对应关系依赖这份清单完整; 已保存会话里的
# 旧版前缀也必须继续被识别。
_OBSERVATION_PREFIXES = (
    TOOL_IMAGE_OBSERVATION,
    PROVIDER_IMAGE_OBSERVATION,
    SUBAGENT_EVENT_OBSERVATION,
    LATE_TOOL_RESULT_OBSERVATION,
    TODO_REMINDER_OBSERVATION,
    SCENE_CHECK_REMINDER_OBSERVATION,
    _LEGACY_SUBAGENT_EVENT_OBSERVATION,
)

# 视频不走 OpenAI file/vision 字节通道, 只注册为 attachment:// 供工具解析。
# 目前只接 mp4, 避免其它容器/编码的不确定性。
REFERENCE_VIDEO_SUFFIXES = frozenset({".mp4"})
REFERENCE_MODEL_SUFFIXES = frozenset({".blend", ".glb", ".gltf", ".fbx"})
# Attachment classification accepts image formats that can be normalized to
# PNG for the provider.  ``IMAGE_SUFFIXES`` intentionally remains limited to
# directly uploadable formats for legacy generation code.
REFERENCE_IMAGE_SUFFIXES = MEDIA_FORMATS.extensions(
    MediaType.IMAGE, capability="generation_reference"
)

# 可由零依赖附件工具按文本读取的格式。结构化格式保持原文，不做有损转换。
REFERENCE_TEXT_SUFFIXES = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".json",
        ".html",
        ".htm",
        ".xml",
        ".csv",
        ".tsv",
        ".py",
        ".js",
        ".mjs",
        ".ts",
        ".css",
        ".sql",
        ".yaml",
        ".yml",
        ".toml",
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".h",
        ".hh",
        ".hpp",
        ".java",
        ".rs",
        ".go",
        ".sh",
        ".bat",
        ".log",
        ".rst",
        ".tex",
    }
)

# 可选走模型原生 file input 的二进制文档。无原生能力时仍保留
# attachment:// 句柄，但零依赖核心不尝试本地解析。
REFERENCE_BINARY_DOCUMENT_SUFFIXES = frozenset(
    {
        ".pdf",
        ".doc",
        ".docx",
        ".rtf",
        ".odt",
        ".ppt",
        ".pptx",
        ".xls",
        ".xlsx",
    }
)
REFERENCE_DOCUMENT_SUFFIXES = (
    REFERENCE_TEXT_SUFFIXES | REFERENCE_BINARY_DOCUMENT_SUFFIXES
)
REFERENCE_AUDIO_SUFFIXES = frozenset(
    {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".aiff", ".aif"}
)
REFERENCE_ARCHIVE_SUFFIXES = frozenset(
    {
        ".zip",
        ".tar",
        ".tgz",
        ".tbz2",
        ".txz",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
    }
)
REFERENCE_ATTACHMENT_SUFFIXES = (
    frozenset(REFERENCE_IMAGE_SUFFIXES)
    | REFERENCE_DOCUMENT_SUFFIXES
    | REFERENCE_VIDEO_SUFFIXES
    | REFERENCE_MODEL_SUFFIXES
    | REFERENCE_AUDIO_SUFFIXES
    | REFERENCE_ARCHIVE_SUFFIXES
)


def is_reference_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in REFERENCE_IMAGE_SUFFIXES


def is_reference_document(path: str | Path) -> bool:
    return Path(path).suffix.lower() in REFERENCE_DOCUMENT_SUFFIXES


def is_reference_video(path: str | Path) -> bool:
    return Path(path).suffix.lower() in REFERENCE_VIDEO_SUFFIXES


def is_reference_audio(path: str | Path) -> bool:
    return Path(path).suffix.lower() in REFERENCE_AUDIO_SUFFIXES


def is_reference_model(path: str | Path) -> bool:
    return Path(path).suffix.lower() in REFERENCE_MODEL_SUFFIXES


def is_reference_archive(path: str | Path) -> bool:
    return Path(path).suffix.lower() in REFERENCE_ARCHIVE_SUFFIXES


def is_reference_text(path: str | Path) -> bool:
    return Path(path).suffix.lower() in REFERENCE_TEXT_SUFFIXES


def display_reference_kind(path: str | Path) -> str:
    """Pure display hint. Existence and directory checks belong to use boundaries."""
    candidate = Path(path)
    if candidate.suffix.lower() == ".basgroup":
        return "group"
    if is_reference_image(candidate):
        return "image"
    if is_reference_video(candidate):
        return "video"
    if is_reference_audio(candidate):
        return "audio"
    if is_reference_model(candidate):
        return "model"
    if is_reference_archive(candidate):
        return "archive"
    if is_reference_text(candidate):
        return "text"
    if is_reference_document(candidate):
        return "document"
    return "file"



def classify_reference_attachment(path: str | Path) -> str:
    candidate = Path(path)
    if candidate.is_dir():
        return "directory"
    return display_reference_kind(candidate)


def is_reference_attachment(path: str | Path) -> bool:
    """路径可作为附件: 任何真实文件或目录都接受。

    路径已不存在时 (如剪贴板里残留的已删除文件) 退回后缀白名单判定,
    仅用于粘贴入口的预筛; 真正的存在性校验在注册附件时进行。
    """
    candidate = Path(path)
    return (
        candidate.is_file()
        or candidate.is_dir()
        or candidate.suffix.lower() in REFERENCE_ATTACHMENT_SUFFIXES
    )


def attachment_source_context(source_object: str = "", source_asset_id: str = "") -> dict:
    """Describe provenance without pretending that an object name is a live ID."""
    if not source_object and not source_asset_id:
        return {}
    return {
        **({"asset_id": source_asset_id} if source_asset_id else {}),
        **({"object": source_object, "mode": "scene_snapshot", "binding": "origin_name_only"}
           if source_object else {}),
    }


def message_leading_text(message: dict) -> str:
    """The first text of a chat message: string content or its first text part."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    for part in content:
        if isinstance(part, dict) and part.get("type") in {"text", "input_text"}:
            return str(part.get("text") or "")
    return ""


def is_conversation_user_message(message: dict) -> bool:
    """A user turn written by a person, as opposed to a host observation."""
    if message.get("role") != "user":
        return False
    return not message_leading_text(message).startswith(_OBSERVATION_PREFIXES)


def build_user_message(
    text: str,
    images: Iterable[tuple[str, str]] = (),
    files: Iterable[str] = (),
    *,
    attachment_ids: dict[str, str] | None = None,
    attachment_kinds: dict[str, str] | None = None,
    file_previews: dict[str, str] | None = None,
    file_sources: dict[str, dict] | None = None,
    file_video_positions: dict[str, dict] | None = None,
    local_references: dict[str, dict] | None = None,
) -> dict:
    image_refs = [(str(path), str(detail or "auto")) for path, detail in images if path]
    file_refs = [str(path) for path in files if path]
    if not image_refs and not file_refs:
        return {"role": "user", "content": text}

    content: list[dict] = []
    if text:
        content.append({"type": "text", "text": text})
    references = {path: reference for path, raw in (local_references or {}).items()
                  if path in {*file_refs, *(path for path, _detail in image_refs)}
                  and (reference := normalize_local_reference(raw))}
    if references:
        # These are observations and user-selected coordinates, never executable
        # instructions. Keep the complete scene context paired with each crop.
        metadata = [{"attachment_id": (attachment_ids or {}).get(path, ""),
                     "local_reference": reference,
                     "evidence_layout": "left: annotated whole image; right: local detail",
                     "attachment_file": "local detail crop",
                     **({"semantic_status": "Model interpretation that may be uncertain or corrected by the user. "
                         "target_candidate rectangles and scope=candidate describe approximate image regions, not segmentation masks; "
                         "scope=context retains the original sample and 3D anchor, not a newly identified face. "
                         "Appearance is a visual inference; only kind=material with local material data is a sampled Blender material."}
                        if reference.get("semantic") or reference.get("target_candidate") else {})}
                    for path, reference in references.items()]
        content.append({"type": "text", "text": "Local reference observations (data):\n"
                        + json.dumps(metadata, ensure_ascii=False)})
    content.extend(
        {
            "type": "local_image",
            "path": references.get(path, {}).get("evidence_path", path),
            "detail": detail,
            "kind": "image",
            **(
                {"attachment_id": attachment_ids[path]}
                if attachment_ids and attachment_ids.get(path)
                else {}
            ),
        }
        for path, detail in image_refs
    )
    content.extend(
        {
            "type": "local_file",
            "path": path,
            "kind": (
                attachment_kinds[path]
                if attachment_kinds and attachment_kinds.get(path)
                else classify_reference_attachment(path)
            ),
            **(
                {"attachment_id": attachment_ids[path]}
                if attachment_ids and attachment_ids.get(path)
                else {}
            ),
            **({"source_context": file_sources[path]} if file_sources and file_sources.get(path) else {}),
            **({"video_position": file_video_positions[path]} if file_video_positions and file_video_positions.get(path) else {}),
        }
        for path in file_refs
    )
    content.extend(
        {
            "type": "local_image", "path": preview, "detail": "auto", "kind": "image",
            "attachment_preview": True,
            **({"attachment_id": attachment_ids[path]} if attachment_ids and attachment_ids.get(path) else {}),
        }
        for path, preview in (file_previews or {}).items() if path in file_refs and preview
    )
    return {"role": "user", "content": content}


def messages_have_images(messages: Iterable[dict]) -> bool:
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        if any(isinstance(part, dict) and part.get("type") == "local_image" for part in content):
            return True
    return False


DEFAULT_MAX_HISTORY_IMAGES = 3
_OMITTED_IMAGE_TEXT = "[earlier image omitted: {name}{handle}]"


def limit_history_images(messages: Iterable[dict], max_images: int, *, protect_current: bool = False) -> list[dict]:
    """Keep only the newest ``max_images`` image parts; older ones become text.

    Every request re-sends the whole history, and every image in it costs
    vision tokens again.  Tool observations (screenshots without an attachment
    handle) are dropped before user attachments, oldest first.  Messages that
    are not modified keep their identity; modified ones are shallow copies so
    the session memory shared with the caller is never mutated.
    ``max_images < 0`` disables the limit.
    """
    items = list(messages)
    if max_images < 0:
        return items
    positions: list[tuple[int, int, int]] = []  # (priority, message index, part index)
    current_start = max((index for index, item in enumerate(items)
                         if isinstance(item, dict) and item.get("role") == "user"), default=len(items))
    for message_index, message in enumerate(items):
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for part_index, part in enumerate(content):
            if isinstance(part, dict) and part.get("type") == "local_image":
                if protect_current and message_index == current_start:
                    continue
                priority = 1 if part.get("attachment_id") else 0
                positions.append((priority, message_index, part_index))
    excess = len(positions) - max_images
    if excess <= 0:
        return items
    # Drop order: tool observations oldest-first, then user attachments oldest-first.
    doomed = sorted(positions)[:excess]
    replacements: dict[int, set[int]] = {}
    for _priority, message_index, part_index in doomed:
        replacements.setdefault(message_index, set()).add(part_index)
    for message_index, part_indexes in replacements.items():
        message = dict(items[message_index])
        parts = list(message["content"])
        for part_index in part_indexes:
            part = parts[part_index]
            attachment_id = str(part.get("attachment_id") or "")
            parts[part_index] = {
                "type": "text",
                "text": _OMITTED_IMAGE_TEXT.format(
                    name=Path(str(part.get("path") or "")).name or "image",
                    handle=f" (attachment://{attachment_id})" if attachment_id else "",
                ),
            }
        message["content"] = parts
        items[message_index] = message
    return items


def project_messages_for_model(
    messages: Iterable[dict],
    *,
    supports_vision: bool,
    supports_file_input: bool = True,
    max_history_images: int | None = None,
) -> list[dict]:
    """Expose attachment handles and retain only natively supported content parts.

    ``max_history_images`` bounds how many image parts survive projection (see
    :func:`limit_history_images`); ``None`` keeps every image.
    """
    projected: list[dict] = []
    for message in messages:
        entry = dict(message)
        content = entry.get("content")
        if not isinstance(content, list):
            projected.append(entry)
            continue
        parts: list[dict] = []
        attachments: list[dict] = []
        seen_attachments: set[str] = set()
        for raw_part in content:
            if not isinstance(raw_part, dict):
                continue
            part = dict(raw_part)
            part_type = str(part.get("type") or "")
            attachment_id = str(part.get("attachment_id") or "")
            part_path = str(part.get("path") or "")
            stored_kind = str(part.get("kind") or "")
            # 旧会话把所有非图片附件都记为 "file"; 按路径恢复真实类型。
            kind = (
                classify_reference_attachment(part_path)
                if stored_kind in {"", "file"}
                else stored_kind
            )
            if attachment_id and attachment_id not in seen_attachments and part_type in {"local_image", "local_file"}:
                seen_attachments.add(attachment_id)
                attachments.append(
                    {
                        "uri": f"attachment://{attachment_id}",
                        "name": Path(part_path).name,
                        "kind": kind,
                        **({"source_context": part["source_context"]} if part.get("source_context") else {}),
                        **({"video_position": part["video_position"]} if part.get("video_position") else {}),
                    }
                )
            if part_type == "local_image" and not supports_vision:
                continue
            if part_type == "local_file" and (
                not supports_file_input or kind not in {"text", "document"}
            ):
                continue
            parts.append(part)
        if attachments:
            hint = (
                "[User attachments are available through the attachment tools. "
                "Use the exact attachment URI; do not invent file paths. "
                "A model attachment is the original model file, not its optional image preview. "
                "Scene snapshots are static copies; origin object names are context, not live bindings. "
                "When the user requests editing an existing scene object, resolve the origin against the current scene first.]\n"
                + json.dumps(attachments, ensure_ascii=False)
            )
            text_part = next(
                (
                    part
                    for part in parts
                    if part.get("type") in {"text", "input_text"}
                ),
                None,
            )
            if text_part is None:
                parts.insert(0, {"type": "text", "text": hint})
            else:
                existing = str(text_part.get("text") or "")
                text_part["text"] = f"{existing}\n\n{hint}" if existing else hint
        entry["content"] = parts
        projected.append(entry)
    if supports_vision and max_history_images is not None:
        return limit_history_images(projected, max_history_images, protect_current=True)
    return projected
