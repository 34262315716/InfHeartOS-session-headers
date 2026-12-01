"""Blend-owned focus records and portable, packed evidence images."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from threading import current_thread, main_thread

import bpy

from .focus_store import EVIDENCE_KEYS, FocusOwner, FocusStoreError, decode_document, new_document
from ..assets.paths import app_data_dir
from ..spaces.store import document_id


TEXT_MARKER = "infheartos_asset_focus_schema"
EVIDENCE_MARKER = "infheartos_asset_focus_evidence"
_PACKED_PREFIX = "focus-packed:"


def _main_thread() -> None:
    if current_thread() is not main_thread():
        raise RuntimeError("Blend focus storage must run on Blender's main thread")


class BlendFocusBackend:
    def __init__(self, *, cache_directory: Path | None = None, create: bool = True) -> None:
        _main_thread()
        identifier = document_id(create=create)
        if not identifier:
            raise FocusStoreError("This Blender file has no focus owner yet")
        self.owner = FocusOwner("blend", identifier)
        self.cache_directory = cache_directory or (app_data_dir() / "focus_evidence_cache")
        self._staged: list[bpy.types.Image] = []

    def begin_evidence(self) -> None:
        self._staged = []

    def finish_evidence(self, success: bool) -> None:
        if not success:
            for image in self._staged:
                bpy.data.images.remove(image)
        self._staged = []

    def _text(self, create: bool = False) -> bpy.types.Text | None:
        _main_thread()
        if document_id(create=False) != self.owner.id:
            raise FocusStoreError("This focus belongs to another Blender file")
        texts = [value for value in bpy.data.texts if TEXT_MARKER in value and value.library is None]
        if len(texts) > 1:
            raise FocusStoreError("Multiple focus collections were found in this Blender file")
        if texts:
            if texts[0].get(TEXT_MARKER) != 1:
                raise FocusStoreError("This focus storage version is not supported")
            return texts[0]
        if not create:
            return None
        result = bpy.data.texts.new(".InfHeartOS Asset Focus")
        result[TEXT_MARKER] = 1
        result.use_fake_user = True
        return result

    def read(self) -> dict:
        text = self._text()
        if text is None or not text.as_string():
            return new_document(self.owner)
        try:
            return decode_document(json.loads(text.as_string()), self.owner)
        except json.JSONDecodeError as error:
            raise FocusStoreError("Cannot read the saved focus collection") from error

    def write(self, data: dict) -> None:
        value = decode_document(data, self.owner)
        # Blender Text insertion becomes quadratic for one very long line.
        # JSON whitespace keeps the same schema/values while bounding each
        # line; retain validation and evidence verification unchanged.
        raw = json.dumps(value, ensure_ascii=False, separators=(",\n", ":"), allow_nan=False)
        text = self._text(create=True)
        if text.as_string() != raw:
            text.clear()
            text.write(raw)
        text.use_fake_user = True

    def preserve_evidence(self, metadata: dict) -> dict:
        _main_thread()
        value = deepcopy(metadata)
        if isinstance(value.get("sample_reference"), dict):
            value["sample_reference"] = self.preserve_evidence(value["sample_reference"])
        packed = {image.get(EVIDENCE_MARKER): image for image in bpy.data.images
                  if EVIDENCE_MARKER in image and image.library is None and image.packed_file is not None}
        preserved: dict[str, str] = {}
        for key in EVIDENCE_KEYS:
            path = value.get(key, "")
            if not path:
                continue
            if path.startswith(_PACKED_PREFIX):
                if path[len(_PACKED_PREFIX):] not in packed:
                    raise FocusStoreError("The packed focus evidence is no longer available")
                continue
            if path in preserved:
                value[key] = preserved[path]
                continue
            source = Path(path)
            if not source.is_file():
                raise FocusStoreError("The focus evidence is no longer available")
            raw = source.read_bytes()
            if not raw or len(raw) > 128 * 1024 * 1024:
                raise FocusStoreError("The focus evidence is empty or too large")
            digest = hashlib.sha256(raw).hexdigest()
            if digest not in packed:
                image = bpy.data.images.load(str(source), check_existing=False)
                try:
                    image.pack(data=raw, data_len=len(raw))
                    image[EVIDENCE_MARKER] = digest
                    image["focus_suffix"] = source.suffix.lower()
                    image.name = ".InfHeartOS Focus " + digest[:16]
                    image.use_fake_user = True
                    packed[digest] = image
                    self._staged.append(image)
                except Exception:
                    bpy.data.images.remove(image)
                    raise
            value[key] = _PACKED_PREFIX + digest
            preserved[path] = value[key]
        return value

    def resolve_evidence(self, metadata: dict) -> dict:
        _main_thread()
        value = deepcopy(metadata)
        if isinstance(value.get("sample_reference"), dict):
            value["sample_reference"] = self.resolve_evidence(value["sample_reference"])
        packed = {image.get(EVIDENCE_MARKER): image for image in bpy.data.images
                  if EVIDENCE_MARKER in image and image.library is None}
        resolved: dict[str, str] = {}
        for key in EVIDENCE_KEYS:
            path = value.get(key, "")
            if not path.startswith(_PACKED_PREFIX):
                continue
            digest = path[len(_PACKED_PREFIX):]
            if digest in resolved:
                value[key] = resolved[digest]
                continue
            image = packed.get(digest)
            if image is None or image.packed_file is None:
                raise FocusStoreError("The packed focus evidence is no longer available")
            suffix = image.get("focus_suffix", ".png")
            if suffix not in {".png", ".jpg", ".jpeg", ".webp", ".exr", ".tiff", ".bmp"}:
                suffix = ".png"
            target = self.cache_directory / (digest + suffix)
            # Packed bytes remain authoritative if a cache is removed or edited.
            if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raw = bytes(image.packed_file.data)
                if hashlib.sha256(raw).hexdigest() != digest:
                    raise FocusStoreError("The packed focus evidence could not be verified")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
            value[key] = str(target)
            resolved[digest] = value[key]
        return value
