"""Durable image-document identity, revisions, and local candidate history.

The document owns files, not decoded pixels. Tool-specific state is stored as
versioned resources so masks, paths, and pixel layers can share one undo chain.
Nothing in this module mutates the source image or a Blender datablock.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from collections.abc import Mapping
from hashlib import blake2b, sha256
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from typing import Literal
from uuid import uuid4
from zipfile import ZIP_STORED, ZipFile
import json
import os
import re

from .tile_store import MAX_TILED_MANIFEST_BYTES, read_pack_references


ResourceKind = Literal["mask_layers", "vector_paths", "pixel_layers", "selection"]
TargetKind = Literal["none", "history_result", "reference", "material_slot", "image_plane", "file"]
SourceKind = Literal["file", "history_result", "reference", "material_slot", "image_plane", "local_reference"]
CandidateStatus = Literal["ready", "stale", "accepted", "rejected"]
CandidateKind = Literal["image", "background_repair", "matting"]
SubmissionStatus = Literal["pending", "unknown", "ready", "failed", "cancelled"]
_RESOURCE_KINDS = frozenset({"mask_layers", "vector_paths", "pixel_layers", "selection"})
_TARGET_KINDS = frozenset({"none", "history_result", "reference", "material_slot", "image_plane", "file"})
_SOURCE_KINDS = frozenset({"file", "history_result", "reference", "material_slot", "image_plane", "local_reference"})
_FORMAT_VERSION = 1
_MANIFEST = "document.json"
_ARCHIVE_LIMIT = 4 * 1024 * 1024 * 1024
_MANIFEST_LIMIT = 16 * 1024 * 1024
_MAX_ARCHIVE_ENTRIES = 4096


@dataclass(frozen=True)
class ImageFrame:
    asset: str
    width: int
    height: int


@dataclass(frozen=True)
class ImageTarget:
    kind: TargetKind = "none"
    owner_id: str = ""
    slot_id: str = ""


@dataclass(frozen=True)
class DocumentState:
    frame: ImageFrame
    resources: tuple[tuple[ResourceKind, str], ...] = ()

    def resource(self, kind: ResourceKind) -> str:
        return next((asset for item_kind, asset in self.resources if item_kind == kind), "")


@dataclass(frozen=True)
class HistoryEntry:
    state: DocumentState
    label: str


@dataclass(frozen=True)
class ImageCandidate:
    id: str
    base_revision: int
    frame: ImageFrame
    label: str
    status: CandidateStatus
    kind: CandidateKind = "image"
    repair_draft_sha256: str = ""
    repair_draft_asset: str = ""
    repair_source_asset: str = ""
    repair_pixel_layers_asset: str = ""
    target_element_id: str = ""
    input_asset: str = ""


@dataclass(frozen=True)
class ImageRecipe:
    """Portable request settings, excluding account data and machine-local paths."""

    model: str = ""
    prompt: str = ""
    scope: Literal["", "whole", "region"] = ""
    resolution: str = ""
    aspect_ratio: str = ""
    reference_count: int = 0


@dataclass(frozen=True)
class MattingTransform:
    """Versioned upload geometry; source pixels remain in the frozen input asset.

    Both versions request a grayscale matte. Version 1 letterboxed a square
    canvas and is kept only so pending requests still finish; version 2
    letterboxes into the nearest catalog aspect ratio so the reply keeps the
    source proportions.
    """

    canvas_width: int
    canvas_height: int
    content_bounds: tuple[int, int, int, int]
    version: int = 1
    mode: Literal["grayscale"] = "grayscale"

    def __post_init__(self) -> None:
        if (type(self.version) is not int or self.mode != "grayscale" or type(self.canvas_width) is not int
                or type(self.canvas_height) is not int
                or type(self.content_bounds) is not tuple or len(self.content_bounds) != 4
                or any(type(value) is not int for value in self.content_bounds)):
            raise ValueError("Invalid background-removal transform")
        if self.version == 1:
            valid = (self.canvas_width, self.canvas_height) == (2048, 2048)
        else:
            valid = (self.version == 2 and min(self.canvas_width, self.canvas_height) > 0
                     and max(self.canvas_width, self.canvas_height) == 2048)
        if not valid:
            raise ValueError("Invalid background-removal transform")
        x0, y0, x1, y1 = self.content_bounds
        if not (0 <= x0 < x1 <= self.canvas_width and 0 <= y0 < y1 <= self.canvas_height):
            raise ValueError("Invalid background-removal transform")


@dataclass(frozen=True)
class ImageSubmission:
    task_id: str
    base_revision: int
    signature: str
    label: str
    status: SubmissionStatus = "pending"
    candidate_id: str = ""
    kind: Literal["image", "matting"] = "image"
    target_element_id: str = ""
    input_asset: str = ""
    recipe: ImageRecipe = ImageRecipe()
    matting_transform: MattingTransform | None = None
    processing_identity: str = ""


class ImageDocument:
    """A crash-recoverable editing draft with one revisioned history."""

    def __init__(
        self,
        workspace: Path,
        source_path: Path,
        width: int,
        height: int,
        *,
        target: ImageTarget = ImageTarget(),
        source_kind: SourceKind = "file",
        source_owner_id: str = "",
        source_slot_id: str = "",
        color_space: str = "sRGB",
        orientation: int = 1,
    ) -> None:
        source = Path(source_path).resolve(strict=True)
        if not source.is_file() or width <= 0 or height <= 0:
            raise ValueError("A document requires a readable source and positive dimensions")
        self.workspace = Path(workspace)
        if self.workspace.exists() and any(self.workspace.iterdir()):
            raise FileExistsError("The document workspace is not empty")
        self.workspace.mkdir(parents=True, exist_ok=True)
        (self.workspace / "assets").mkdir(exist_ok=True)
        self.id = uuid4().hex
        self.source_path = str(source)
        self.source_sha256 = _hash_file(source)
        if source_kind not in _SOURCE_KINDS or (source_kind != "file" and not source_owner_id):
            raise ValueError("Invalid image source identity")
        if orientation not in range(1, 9):
            raise ValueError("Invalid EXIF orientation")
        self.source_kind = source_kind
        self.source_owner_id = source_owner_id
        self.source_slot_id = source_slot_id
        self.color_space = color_space
        self.orientation = orientation
        self.target = _validated_target(target)
        self.revision = 0
        self.source_frame = self._ingest_frame(source, width, height)
        self.state = DocumentState(self.source_frame)
        self._undo: list[HistoryEntry] = []
        self._redo: list[HistoryEntry] = []
        self.candidates: list[ImageCandidate] = []
        self.submissions: list[ImageSubmission] = []
        self._persist()

    @classmethod
    def recover(cls, workspace: Path) -> ImageDocument:
        root = Path(workspace)
        manifest = root / _MANIFEST
        if manifest.stat().st_size > _MANIFEST_LIMIT:
            raise ValueError("The image-document manifest exceeds the import limit")
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        if type(payload) is not dict or payload.get("format") != _FORMAT_VERSION:
            raise ValueError("Unsupported image-document format")
        document = cls.__new__(cls)
        document.workspace = root
        document.id = _nonempty_string(payload.get("id"))
        source = payload.get("source")
        if type(source) is not dict:
            raise ValueError("Invalid source identity")
        document.source_path = _nonempty_string(source.get("path"))
        document.source_sha256 = _nonempty_string(source.get("sha256"))
        source_kind = source.get("kind", "file")
        if source_kind not in _SOURCE_KINDS:
            raise ValueError("Invalid image source kind")
        document.source_kind = source_kind
        document.source_owner_id = source.get("owner_id", "")
        document.source_slot_id = source.get("slot_id", "")
        if source_kind != "file" and not document.source_owner_id:
            raise ValueError("Invalid image source owner")
        document.color_space = _nonempty_string(source.get("color_space", "sRGB"))
        document.orientation = _positive_int(source.get("orientation", 1))
        if document.orientation > 8:
            raise ValueError("Invalid EXIF orientation")
        document.target = _decode_target(payload.get("target"))
        document.revision = _nonnegative_int(payload.get("revision"))
        document.source_frame = document._decode_state({"frame": source.get("frame"), "resources": []}).frame
        document.state = document._decode_state(payload.get("state"))
        document._undo = [document._decode_entry(item) for item in _list(payload.get("undo"))]
        document._redo = [document._decode_entry(item) for item in _list(payload.get("redo"))]
        document.candidates = [document._decode_candidate(item) for item in _list(payload.get("candidates"))]
        document.submissions = [document._decode_submission(item) for item in _list(payload.get("submissions"))]
        if len({item.task_id for item in document.submissions}) != len(document.submissions):
            raise ValueError("Duplicate image-document task ID")
        candidate_ids = {item.id for item in document.candidates}
        if any(item.status == "ready" and item.candidate_id not in candidate_ids
               for item in document.submissions):
            raise ValueError("Image-document submission has no candidate")
        for asset in document._referenced_assets():
            if not _asset_matches(document._asset_path(asset), PurePosixPath(asset).stem):
                raise ValueError("Image-document asset checksum mismatch")
        return document

    @classmethod
    def open_project(cls, archive: Path, workspace: Path) -> ImageDocument:
        root = Path(workspace)
        if root.exists() and any(root.iterdir()):
            raise FileExistsError("The document workspace is not empty")
        root.mkdir(parents=True, exist_ok=True)
        try:
            with ZipFile(archive) as bundle:
                infos = bundle.infolist()
                if len(infos) > _MAX_ARCHIVE_ENTRIES:
                    raise ValueError("The image project contains too many entries")
                if sum(info.file_size for info in infos) > _ARCHIVE_LIMIT:
                    raise ValueError("The image project exceeds the import limit")
                if len({info.filename for info in infos}) != len(infos):
                    raise ValueError("The image project contains duplicate paths")
                manifests = [info for info in infos if info.filename == _MANIFEST and not info.is_dir()]
                if len(manifests) != 1 or manifests[0].file_size > _MANIFEST_LIMIT:
                    raise ValueError("The image project has a missing or oversized manifest")
                for info in infos:
                    if info.is_dir():
                        continue
                    if info.filename != _MANIFEST and not _valid_asset_name(info.filename):
                        raise ValueError("The image project contains an invalid path")
                    destination = root / info.filename
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(info) as source, destination.open("wb") as output:
                        copyfileobj(source, output)
            return cls.recover(root)
        except Exception:
            # Keep an incomplete extraction for diagnosis; never treat it as a draft.
            (root / _MANIFEST).unlink(missing_ok=True)
            raise

    @property
    def current_path(self) -> Path:
        return self._asset_path(self.state.frame.asset)

    @property
    def current_path_key(self) -> str:
        """``current_path.as_posix()`` without the filesystem check, for per-frame comparisons."""
        return (self.workspace / self.state.frame.asset).as_posix()

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def dirty(self) -> bool:
        return self.state != DocumentState(self.source_frame)

    @property
    def source_matches(self) -> bool:
        source = Path(self.source_path)
        try:
            return source.is_file() and _hash_file(source) == self.source_sha256
        except OSError:
            return False

    def set_target(self, target: ImageTarget) -> None:
        next_target = _validated_target(target)
        previous = self.target
        self.target = next_target
        try:
            self._persist()
        except OSError:
            self.target = previous
            raise

    def commit_frame(self, path: Path, width: int, height: int, *, label: str) -> bool:
        frame = self._ingest_frame(path, width, height)
        same_size = (frame.width, frame.height) == (self.state.frame.width, self.state.frame.height)
        retained = tuple(
            (kind, asset) for kind, asset in self.state.resources
            if kind != "pixel_layers" and same_size
        )
        return self._commit(DocumentState(frame, retained), label)

    def commit_frame_with_resources(
        self,
        path: Path,
        width: int,
        height: int,
        resources: Mapping[ResourceKind, Path],
        *,
        label: str,
        move: bool = False,
        digests: Mapping[Path, str] | None = None,
    ) -> bool:
        frame = self._ingest_frame(path, width, height, move=move, digest=digests.get(path) if digests else None)
        same_size = (frame.width, frame.height) == (self.state.frame.width, self.state.frame.height)
        retained = dict(self.state.resources) if same_size else {}
        if "pixel_layers" not in resources:
            retained.pop("pixel_layers", None)
        for kind, resource_path in resources.items():
            if kind not in _RESOURCE_KINDS:
                raise ValueError("Unknown image-document resource")
            resource_digest = digests.get(resource_path) if digests else None
            retained[kind] = self._ingest(resource_path, move=move, digest=resource_digest)
        state = DocumentState(frame, tuple(sorted(retained.items())))
        return self._commit(state, label)

    def commit_resource(self, kind: ResourceKind, path: Path, *, label: str) -> bool:
        if kind not in _RESOURCE_KINDS:
            raise ValueError("Unknown image-document resource")
        asset = self._ingest(path)
        resources = dict(self.state.resources)
        resources[kind] = asset
        ordered = tuple(sorted(resources.items()))
        return self._commit(replace(self.state, resources=ordered), label)

    def clear_resource(self, kind: ResourceKind, *, label: str) -> bool:
        resources = dict(self.state.resources)
        if kind not in resources:
            return False
        del resources[kind]
        return self._commit(replace(self.state, resources=tuple(sorted(resources.items()))), label)

    def restore_state(self, state: DocumentState, *, label: str) -> bool:
        self._asset_path(state.frame.asset)
        for _, asset in state.resources:
            self._asset_path(asset)
        return self._commit(state, label)

    def asset_path(self, asset: str) -> Path:
        """Validated workspace path of an asset named by any document state."""
        return self._asset_path(asset)

    def resource_path(self, kind: ResourceKind) -> Path | None:
        asset = self.state.resource(kind)
        return self._asset_path(asset) if asset else None

    def candidate_path(self, candidate_id: str) -> Path:
        return self._asset_path(self._find_candidate(candidate_id)[1].frame.asset)

    def candidate_is_current(self, candidate: ImageCandidate) -> bool:
        """Whether the result still applies: ready and made from the current revision."""
        return candidate.status == "ready" and candidate.base_revision == self.revision

    def undo(self) -> bool:
        if not self._undo:
            return False
        previous = self._undo[-1]
        redo = HistoryEntry(self.state, previous.label)
        self._move_history(previous.state, self._undo[:-1], [*self._redo, redo])
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        next_entry = self._redo[-1]
        undo = HistoryEntry(self.state, next_entry.label)
        self._move_history(next_entry.state, [*self._undo, undo], self._redo[:-1])
        return True

    def add_candidate(
        self,
        path: Path,
        width: int,
        height: int,
        *,
        document_id: str,
        base_revision: int,
        label: str,
        kind: CandidateKind = "image",
        repair_draft_path: Path | None = None,
        repair_draft_sha256: str = "",
        repair_source_asset: str = "",
        repair_pixel_layers_asset: str = "",
    ) -> ImageCandidate:
        if document_id != self.id or base_revision < 0:
            raise ValueError("Candidate belongs to a different document")
        if kind not in ("image", "background_repair") or not label.strip():
            raise ValueError("Invalid image-document candidate")
        if kind == "image":
            if repair_draft_path is not None or repair_draft_sha256 or repair_source_asset or repair_pixel_layers_asset:
                raise ValueError("A regular image candidate cannot carry repair identity")
        elif (
            repair_draft_path is None
            or not Path(repair_draft_path).is_file()
            or
            type(repair_draft_sha256) is not str
            or re.fullmatch(r"[0-9a-f]{64}", repair_draft_sha256) is None
            or not _valid_asset_name(repair_source_asset)
            or not _valid_asset_name(repair_pixel_layers_asset)
        ):
            raise ValueError("A background-repair candidate requires frozen draft identity")
        if kind == "background_repair":
            self._asset_path(repair_source_asset)
            self._asset_path(repair_pixel_layers_asset)
            if _hash_file(Path(repair_draft_path)) != repair_draft_sha256:
                raise ValueError("The background-repair draft changed")
            draft_asset = self._ingest(Path(repair_draft_path))
        else:
            draft_asset = ""
        frame = self._ingest_frame(path, width, height)
        status: CandidateStatus = "ready" if base_revision == self.revision else "stale"
        candidate = ImageCandidate(
            uuid4().hex, base_revision, frame, label, status, kind,
            repair_draft_sha256, draft_asset, repair_source_asset, repair_pixel_layers_asset,
        )
        self.candidates.append(candidate)
        try:
            self._persist()
        except OSError:
            self.candidates.pop()
            raise
        return candidate

    def has_submission_signature(self, signature: str) -> bool:
        # A failed or cancelled provider request is retryable. Keep the
        # signature lock for pending, unknown, and completed requests so a
        # network ambiguity or a finished task cannot silently double-submit.
        return any(
            item.signature == signature
            and item.status not in ("failed", "cancelled")
            for item in self.submissions
        )

    def queue_submission(
        self, task_id: str, *, base_revision: int, signature: str, label: str,
        kind: Literal["image", "matting"] = "image", target_element_id: str = "",
        input_path: Path | None = None,
        recipe: ImageRecipe = ImageRecipe(),
        matting_transform: MattingTransform | None = None,
    ) -> ImageSubmission:
        if not task_id or not signature or not label.strip() or base_revision != self.revision:
            raise ValueError("Invalid image-document submission")
        if any(item.task_id == task_id for item in self.submissions):
            raise ValueError("Image-document task ID already exists")
        if kind not in ("image", "matting"):
            raise ValueError("Unknown image request kind")
        if kind == "matting" and (not target_element_id or input_path is None):
            raise ValueError("Matting requires a frozen input and target")
        if kind == "image" and (target_element_id or input_path is not None):
            raise ValueError("Regular image requests cannot carry a matting target")
        recipe = _decode_recipe(asdict(recipe))
        if matting_transform is not None:
            if kind != "matting":
                raise ValueError("Only matting requests can carry a matte transform")
            matting_transform = _decode_matting_transform(asdict(matting_transform))
        input_asset = self._ingest(input_path) if input_path is not None else ""
        submission = ImageSubmission(task_id, base_revision, signature, label,
                                     kind=kind, target_element_id=target_element_id, input_asset=input_asset,
                                     recipe=recipe, matting_transform=matting_transform)
        self.submissions.append(submission)
        try:
            self._persist()
        except OSError:
            self.submissions.pop()
            raise
        return submission

    def bind_submission_processing_identity(self, task_id: str, identity: str) -> None:
        """Persist the original nonsecret remote identity before processing starts."""
        index, submission = self._find_submission(task_id)
        if not identity or (submission.processing_identity and submission.processing_identity != identity):
            raise ValueError("The image submission processing owner changed")
        self.submissions[index] = replace(submission, processing_identity=identity)
        try:
            self._persist()
        except OSError:
            self.submissions[index] = submission
            raise

    def complete_submission(
        self, task_id: str, path: Path, width: int, height: int,
    ) -> ImageCandidate:
        index, submission = self._find_submission(task_id)
        if submission.candidate_id:
            return self._find_candidate(submission.candidate_id)[1]
        if submission.status not in ("pending", "unknown"):
            raise ValueError("The image-document submission is finished")
        frame = self._ingest_frame(path, width, height)
        status: CandidateStatus = "ready" if submission.base_revision == self.revision else "stale"
        candidate = ImageCandidate(
            uuid4().hex, submission.base_revision, frame, submission.label, status, submission.kind,
            target_element_id=submission.target_element_id, input_asset=submission.input_asset,
        )
        previous = self.submissions
        self.candidates.append(candidate)
        self.submissions = list(previous)
        self.submissions[index] = replace(submission, status="ready", candidate_id=candidate.id)
        try:
            self._persist()
        except OSError:
            self.candidates.pop()
            self.submissions = previous
            raise
        return candidate

    def set_submission_status(self, task_id: str, status: Literal["unknown", "failed", "cancelled"]) -> None:
        index, submission = self._find_submission(task_id)
        if submission.status == status or submission.candidate_id:
            return
        if submission.status not in ("pending", "unknown"):
            raise ValueError("The image-document submission is finished")
        previous = self.submissions
        self.submissions = list(previous)
        self.submissions[index] = replace(submission, status=status)
        try:
            self._persist()
        except OSError:
            self.submissions = previous
            raise

    def accept_candidate(self, candidate_id: str) -> bool:
        index, candidate = self._find_candidate(candidate_id)
        if candidate.status != "ready" or candidate.base_revision != self.revision:
            raise ValueError("The candidate is no longer based on this revision")
        if candidate.kind != "image":
            raise ValueError("Use the dedicated background-repair acceptance transaction")
        previous = self.candidates
        self.candidates = list(previous)
        self.candidates[index] = replace(candidate, status="accepted")
        try:
            next_state = DocumentState(candidate.frame)
            changed = self._commit(next_state, candidate.label)
            if not changed:
                self._persist()
            return changed
        except OSError:
            self.candidates = previous
            raise

    def accept_repair_candidate(
        self,
        candidate_id: str,
        *,
        repaired_frame: Path | None = None,
        pixel_layers: Path | None = None,
    ) -> bool:
        """Accept an inferred repair while retaining the extracted pixel layer.

        The frozen source and pixel-layer assets are part of the candidate
        identity, so this remains safe after a project is closed and reopened.
        The supplied frame and pixel-layer resource must already be clipped and
        recomposited by the background-repair acceptance operation.
        """
        index, candidate = self._find_candidate(candidate_id)
        if candidate.kind != "background_repair":
            raise ValueError("The candidate is not a background-repair result")
        if candidate.status != "ready" or candidate.base_revision != self.revision:
            raise ValueError("The repair candidate is no longer based on this revision")
        if (
            candidate.repair_source_asset != self.state.frame.asset
            or candidate.repair_pixel_layers_asset != self.state.resource("pixel_layers")
        ):
            raise ValueError("The source or foreground elements changed after repair preparation")
        if (candidate.frame.width != self.state.frame.width
                or candidate.frame.height != self.state.frame.height):
            raise ValueError("Repair result dimensions differ from the document")
        if repaired_frame is None or pixel_layers is None:
            raise ValueError("Accept repairs through the mask-clipped background-repair operation")
        previous = self.candidates
        self.candidates = list(previous)
        self.candidates[index] = replace(candidate, status="accepted")
        try:
            frame = self._ingest_frame(
                repaired_frame, self.state.frame.width, self.state.frame.height,
            )
            resources = dict(self.state.resources)
            resources["pixel_layers"] = self._ingest(pixel_layers)
            next_state = DocumentState(frame, tuple(sorted(resources.items())))
            changed = self._commit(next_state, candidate.label)
            if not changed:
                self._persist()
            return changed
        except Exception:
            self.candidates = previous
            raise

    def accept_matting_candidate(self, candidate_id: str, *, composited_frame: Path,
                                 pixel_layers: Path) -> bool:
        """Adopt a recomposited matte and mark its candidate in one durable transaction."""
        index, candidate = self._find_candidate(candidate_id)
        if candidate.kind != "matting" or candidate.status != "ready" or candidate.base_revision != self.revision:
            raise ValueError("The matting result is no longer based on this revision")
        previous = self.candidates
        self.candidates = list(previous)
        self.candidates[index] = replace(candidate, status="accepted")
        try:
            frame = self._ingest_frame(composited_frame, self.state.frame.width, self.state.frame.height)
            resources = dict(self.state.resources)
            resources["pixel_layers"] = self._ingest(pixel_layers)
            changed = self._commit(DocumentState(frame, tuple(sorted(resources.items()))), candidate.label)
            if not changed:
                self._persist()
            return changed
        except Exception:
            self.candidates = previous
            raise

    def reject_candidate(self, candidate_id: str) -> None:
        index, candidate = self._find_candidate(candidate_id)
        if candidate.status == "accepted":
            raise ValueError("An accepted candidate is already in history")
        previous = self.candidates
        self.candidates = list(previous)
        self.candidates[index] = replace(candidate, status="rejected")
        try:
            self._persist()
        except OSError:
            self.candidates = previous
            raise

    def save_project(self, destination: Path) -> Path:
        output = Path(destination)
        if output.resolve(strict=False).is_relative_to(self.workspace.resolve()):
            raise ValueError("Project output must be outside the working draft")
        output.parent.mkdir(parents=True, exist_ok=True)
        assets = self._referenced_assets()
        if (self.workspace / _MANIFEST).stat().st_size > _MANIFEST_LIMIT:
            raise ValueError("The image-document manifest exceeds the export limit")
        if len(assets) + 1 > _MAX_ARCHIVE_ENTRIES:
            raise ValueError("The image project contains too many assets to export")
        temporary = _temporary_file(output)
        try:
            with ZipFile(temporary, "w", compression=ZIP_STORED) as bundle:
                bundle.write(self.workspace / _MANIFEST, _MANIFEST)
                for asset in sorted(assets):
                    bundle.write(self._asset_path(asset), asset)
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
        return output

    def _commit(self, state: DocumentState, label: str) -> bool:
        if not label.strip():
            raise ValueError("A document operation requires a label")
        if state == self.state:
            return False
        self._move_history(state, [*self._undo, HistoryEntry(self.state, label)], [])
        return True

    def _move_history(
        self,
        state: DocumentState,
        undo: list[HistoryEntry],
        redo: list[HistoryEntry],
    ) -> None:
        previous = (self.state, self._undo, self._redo, self.revision)
        self.state, self._undo, self._redo = state, undo, redo
        self.revision += 1
        try:
            self._persist()
        except OSError:
            self.state, self._undo, self._redo, self.revision = previous
            raise

    def _ingest_frame(
        self,
        path: Path,
        width: int,
        height: int,
        *,
        move: bool = False,
        digest: str | None = None,
    ) -> ImageFrame:
        if width <= 0 or height <= 0:
            raise ValueError("Image dimensions must be positive")
        return ImageFrame(self._ingest(path, move=move, digest=digest), int(width), int(height))

    def _ingest(self, path: Path, *, move: bool = False, digest: str | None = None) -> str:
        source = Path(path).resolve(strict=True)
        if not source.is_file():
            raise ValueError("Image-document asset is not a file")
        file_digest = digest if digest is not None else _hash_file(source)
        suffix = source.suffix.lower() or ".bin"
        asset = f"assets/{file_digest}{suffix}"
        destination = self.workspace / asset
        if destination != source and not destination.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            if move:
                try:
                    os.replace(source, destination)
                    return asset
                except OSError:
                    pass
            temporary = _temporary_file(destination)
            try:
                with source.open("rb") as input_file, temporary.open("wb") as output_file:
                    copyfileobj(input_file, output_file)
                    output_file.flush()
                    os.fsync(output_file.fileno())
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
        return asset

    def _asset_path(self, asset: str) -> Path:
        if not _valid_asset_name(asset):
            raise ValueError("Invalid image-document asset path")
        path = self.workspace / asset
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def _find_candidate(self, candidate_id: str) -> tuple[int, ImageCandidate]:
        for index, candidate in enumerate(self.candidates):
            if candidate.id == candidate_id:
                return index, candidate
        raise KeyError(candidate_id)

    def _find_submission(self, task_id: str) -> tuple[int, ImageSubmission]:
        for index, submission in enumerate(self.submissions):
            if submission.task_id == task_id:
                return index, submission
        raise KeyError(task_id)

    def _referenced_assets(self) -> set[str]:
        states = [DocumentState(self.source_frame), self.state,
                  *(entry.state for entry in self._undo), *(entry.state for entry in self._redo)]
        assets = {state.frame.asset for state in states}
        for state in states:
            assets.update(asset for _, asset in state.resources)
        assets.update(candidate.frame.asset for candidate in self.candidates)
        for candidate in self.candidates:
            if candidate.kind == "background_repair":
                assets.update((candidate.repair_draft_asset,
                               candidate.repair_source_asset,
                               candidate.repair_pixel_layers_asset))
        assets.update(item.input_asset for item in self.submissions if item.input_asset)
        assets.update(item.input_asset for item in self.candidates if item.input_asset)
        # Tiled pixel-layer resources share content-addressed tile packs.
        for asset in list(assets):
            assets.update(read_pack_references(self._asset_path(asset), MAX_TILED_MANIFEST_BYTES))
        for asset in assets:
            self._asset_path(asset)
        return assets

    def _persist(self) -> None:
        manifest = self.workspace / _MANIFEST
        payload = {
            "format": _FORMAT_VERSION,
            "id": self.id,
            "source": {
                "path": self.source_path,
                "sha256": self.source_sha256,
                "kind": self.source_kind,
                "owner_id": self.source_owner_id,
                "slot_id": self.source_slot_id,
                "color_space": self.color_space,
                "orientation": self.orientation,
                "frame": asdict(self.source_frame),
            },
            "target": asdict(self.target),
            "revision": self.revision,
            "state": asdict(self.state),
            "undo": [asdict(entry) for entry in self._undo],
            "redo": [asdict(entry) for entry in self._redo],
            "candidates": [asdict(candidate) for candidate in self.candidates],
            "submissions": [asdict(submission) for submission in self.submissions],
        }
        temporary = _temporary_file(manifest)
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as output:
                json.dump(payload, output, ensure_ascii=False, separators=(",", ":"))
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            if temporary.stat().st_size > _MANIFEST_LIMIT:
                raise OSError("The image-document manifest exceeds the draft limit")
            os.replace(temporary, manifest)
        finally:
            temporary.unlink(missing_ok=True)

    def _decode_state(self, raw: dict) -> DocumentState:
        if type(raw) is not dict or type(raw.get("frame")) is not dict:
            raise ValueError("Invalid image-document state")
        frame_raw = raw["frame"]
        frame = ImageFrame(
            _nonempty_string(frame_raw.get("asset")),
            _positive_int(frame_raw.get("width")),
            _positive_int(frame_raw.get("height")),
        )
        self._asset_path(frame.asset)
        resources: list[tuple[ResourceKind, str]] = []
        for item in _list(raw.get("resources")):
            if type(item) is not list or len(item) != 2 or item[0] not in _RESOURCE_KINDS:
                raise ValueError("Invalid image-document resource")
            asset = _nonempty_string(item[1])
            self._asset_path(asset)
            resources.append((item[0], asset))
        if len({kind for kind, _ in resources}) != len(resources):
            raise ValueError("Duplicate image-document resource")
        return DocumentState(frame, tuple(sorted(resources)))

    def _decode_entry(self, raw: dict) -> HistoryEntry:
        if type(raw) is not dict:
            raise ValueError("Invalid image-document history")
        return HistoryEntry(self._decode_state(raw.get("state")), _nonempty_string(raw.get("label")))

    def _decode_candidate(self, raw: dict) -> ImageCandidate:
        if type(raw) is not dict or type(raw.get("frame")) is not dict:
            raise ValueError("Invalid image-document candidate")
        frame_raw = raw["frame"]
        frame = ImageFrame(
            _nonempty_string(frame_raw.get("asset")),
            _positive_int(frame_raw.get("width")),
            _positive_int(frame_raw.get("height")),
        )
        self._asset_path(frame.asset)
        status = raw.get("status")
        if status not in ("ready", "stale", "accepted", "rejected"):
            raise ValueError("Invalid image-document candidate status")
        kind = raw.get("kind", "image")
        repair_draft_sha256 = raw.get("repair_draft_sha256", "")
        repair_draft_asset = raw.get("repair_draft_asset", "")
        repair_source_asset = raw.get("repair_source_asset", "")
        repair_pixel_layers_asset = raw.get("repair_pixel_layers_asset", "")
        target_element_id = raw.get("target_element_id", "")
        input_asset = raw.get("input_asset", "")
        if kind not in ("image", "background_repair", "matting"):
            raise ValueError("Invalid image-document candidate kind")
        if kind == "matting":
            _nonempty_string(target_element_id)
            self._asset_path(_nonempty_string(input_asset))
        elif target_element_id or input_asset:
            raise ValueError("Unexpected matting target on candidate")
        if kind in ("image", "matting"):
            if repair_draft_sha256 or repair_draft_asset or repair_source_asset or repair_pixel_layers_asset:
                raise ValueError("Invalid regular image candidate identity")
        elif (
            type(repair_draft_sha256) is not str
            or re.fullmatch(r"[0-9a-f]{64}", repair_draft_sha256) is None
            or not _valid_asset_name(repair_draft_asset)
            or not _valid_asset_name(repair_source_asset)
            or not _valid_asset_name(repair_pixel_layers_asset)
        ):
            raise ValueError("Invalid background-repair candidate identity")
        if kind == "background_repair":
            if _hash_file(self._asset_path(repair_draft_asset)) != repair_draft_sha256:
                raise ValueError("Background-repair draft checksum mismatch")
            self._asset_path(repair_source_asset)
            self._asset_path(repair_pixel_layers_asset)
        return ImageCandidate(
            _nonempty_string(raw.get("id")),
            _nonnegative_int(raw.get("base_revision")),
            frame,
            _nonempty_string(raw.get("label")),
            status,
            kind,
            repair_draft_sha256,
            repair_draft_asset,
            repair_source_asset,
            repair_pixel_layers_asset,
            target_element_id,
            input_asset,
        )

    def _decode_submission(self, raw: dict) -> ImageSubmission:
        if type(raw) is not dict or raw.get("status") not in (
            "pending", "unknown", "ready", "failed", "cancelled",
        ):
            raise ValueError("Invalid image-document submission")
        kind = raw.get("kind", "image")
        target = raw.get("target_element_id", "")
        input_asset = raw.get("input_asset", "")
        if kind not in ("image", "matting"):
            raise ValueError("Invalid image request kind")
        if kind == "matting":
            _nonempty_string(target)
            self._asset_path(_nonempty_string(input_asset))
        elif target or input_asset:
            raise ValueError("Unexpected matting input")
        status = raw["status"]
        try:
            transform = _decode_matting_transform(raw.get("matting_transform"))
        except ValueError:
            if kind != "matting":
                raise
            # Geometry from an unsupported matte format can never be finished;
            # retire only that request so the document and new requests still work.
            transform = None
            if status in ("pending", "unknown"):
                status = "failed"
        if kind != "matting" and transform is not None:
            raise ValueError("Only matting requests can carry a matte transform")
        return ImageSubmission(
            _nonempty_string(raw.get("task_id")),
            _nonnegative_int(raw.get("base_revision")),
            _nonempty_string(raw.get("signature")),
            _nonempty_string(raw.get("label")),
            status,
            raw.get("candidate_id", ""), kind, target, input_asset,
            _decode_recipe(raw.get("recipe", {})),
            transform,
            raw.get("processing_identity", "") if isinstance(raw.get("processing_identity", ""), str) else "",
        )


class ImageDocumentRegistry:
    """Find durable drafts by frozen source identity before opening a new one.

    ``documents`` lists the images open in the editor, in tab order; the active
    one is ``current``, and assigning it opens the document as well.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.documents: list[ImageDocument] = []
        self._current: ImageDocument | None = None

    @property
    def current(self) -> ImageDocument | None:
        return self._current

    @current.setter
    def current(self, document: ImageDocument | None) -> None:
        self._current = document
        if document is not None:
            self.track(document)

    def track(self, document: ImageDocument) -> None:
        """Add an open document once, keeping its tab position when already open."""
        if all(item is not document for item in self.documents):
            self.documents.append(document)

    def release(self, document: ImageDocument) -> None:
        """Close a document's tab; its durable draft stays on disk for recovery."""
        self.documents = [item for item in self.documents if item is not document]
        if self._current is document:
            self._current = None

    def release_others(self, document: ImageDocument) -> None:
        """Start a new editor visit with only ``document`` open."""
        self.documents = [document]
        self._current = document

    def open(
        self,
        path: Path,
        width: int,
        height: int,
        *,
        source_kind: SourceKind = "file",
        source_owner_id: str = "",
        source_slot_id: str = "",
        target: ImageTarget = ImageTarget(),
        color_space: str = "sRGB",
        orientation: int = 1,
        activate: bool = True,
    ) -> ImageDocument:
        """Reuse an open or recoverable draft for the source, else start one.

        ``activate=False`` opens the document without making it current.
        """
        source = Path(path).resolve(strict=True)
        current = self.current
        for document in ([current] if current is not None else []) + self.documents:
            if self._matches(document, source, source_kind, source_owner_id, source_slot_id):
                if not self._refresh_source_snapshot(document, source):
                    # The source moved on (an applied edit, or a change outside the editor): start over.
                    self.release(document)
                    break
                self._adopt(document, activate)
                return document
        self.root.mkdir(parents=True, exist_ok=True)
        manifests = sorted(
            self.root.glob(f"*/{_MANIFEST}"),
            key=lambda item: item.stat().st_mtime_ns,
            reverse=True,
        )
        for manifest in manifests:
            try:
                raw = json.loads(manifest.read_text(encoding="utf-8"))
                source_record = raw["source"]
                same = (
                    source_record.get("kind", "file") == source_kind
                    and source_record.get("owner_id", "") == source_owner_id
                    and source_record.get("slot_id", "") == source_slot_id
                    and (source_kind != "file" or Path(source_record["path"]).resolve(strict=False) == source)
                )
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if same:
                recovered = ImageDocument.recover(manifest.parent)
                if not self._refresh_source_snapshot(recovered, source):
                    continue
                self._adopt(recovered, activate)
                return recovered
        workspace = self.root / uuid4().hex
        created = ImageDocument(
            workspace, source, width, height,
            target=target,
            source_kind=source_kind,
            source_owner_id=source_owner_id,
            source_slot_id=source_slot_id,
            color_space=color_space,
            orientation=orientation,
        )
        self._adopt(created, activate)
        return created

    def _adopt(self, document: ImageDocument, activate: bool) -> None:
        if activate:
            self.current = document
        else:
            self.track(document)

    @staticmethod
    def _matches(
        document: ImageDocument,
        path: Path,
        kind: SourceKind,
        owner_id: str,
        slot_id: str,
    ) -> bool:
        return (
            document.source_kind == kind
            and document.source_owner_id == owner_id
            and document.source_slot_id == slot_id
            and (kind != "file" or path == Path(document.source_path) or path == document.current_path)
        )

    @staticmethod
    def _refresh_source_snapshot(document: ImageDocument, source: Path) -> bool:
        """False when the draft was made from different source pixels and no longer applies."""
        if document.source_kind == "file":
            return True
        if _hash_file(source) != document.source_sha256:
            return False
        if document.source_path != str(source):
            previous_path = document.source_path
            document.source_path = str(source)
            try:
                document._persist()
            except OSError:
                document.source_path = previous_path
                raise
        return True


def _temporary_file(destination: Path) -> Path:
    # Keep same-directory atomic writes short enough for Blender's Windows Python.
    with NamedTemporaryFile(prefix=".iho-", suffix=".tmp", dir=destination.parent, delete=False) as stage:
        return Path(stage.name)


def _validated_target(target: ImageTarget) -> ImageTarget:
    if target.kind not in _TARGET_KINDS:
        raise ValueError("Unknown image target")
    if target.kind != "none" and not target.owner_id:
        raise ValueError("A nonempty target owner is required")
    return target


def _decode_target(raw: dict) -> ImageTarget:
    if type(raw) is not dict:
        raise ValueError("Invalid image target")
    return _validated_target(ImageTarget(raw.get("kind", "none"), raw.get("owner_id", ""), raw.get("slot_id", "")))


def _valid_asset_name(name: str) -> bool:
    if type(name) is not str:
        return False
    path = PurePosixPath(name)
    return (
        len(path.parts) == 2
        and path.parts[0] == "assets"
        and re.fullmatch(r"(?:b2-)?[0-9a-f]{64}\.[a-z0-9]+", path.parts[1]) is not None
        and "\\" not in name
        and not path.is_absolute()
    )


def asset_digest_name(path: Path) -> str:
    """Content key used in asset names: SHA-256, or ``b2-``-prefixed BLAKE2b-256."""
    return "b2-" + _hash_file(path, fast=True)


def _asset_matches(path: Path, stem: str) -> bool:
    if stem.startswith("b2-"):
        return _hash_file(path, fast=True) == stem[3:]
    return _hash_file(path) == stem


def _hash_file(path: Path, *, fast: bool = False) -> str:
    digest = blake2b(digest_size=32) if fast else sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _decode_matting_transform(raw: dict | None) -> MattingTransform | None:
    if raw is None:
        return None
    if type(raw) is not dict or set(raw) != {
        "version", "mode", "canvas_width", "canvas_height", "content_bounds",
    }:
        raise ValueError("Invalid background-removal transform")
    bounds = raw["content_bounds"]
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 4:
        raise ValueError("Invalid background-removal transform")
    return MattingTransform(raw["canvas_width"], raw["canvas_height"], tuple(bounds),
                            raw["version"], raw["mode"])


def _decode_recipe(raw: dict) -> ImageRecipe:
    if type(raw) is not dict:
        raise ValueError("Invalid image generation recipe")
    fields = {}
    for key, limit in (("model", 256), ("prompt", 131072), ("scope", 16),
                       ("resolution", 128), ("aspect_ratio", 128)):
        value = raw.get(key, "")
        if type(value) is not str or len(value) > limit:
            raise ValueError("Invalid image generation recipe")
        fields[key] = value
    if fields["scope"] not in ("", "whole", "region"):
        raise ValueError("Invalid image generation scope")
    count = _nonnegative_int(raw.get("reference_count", 0))
    if count > 1024:
        raise ValueError("Invalid image generation reference count")
    return ImageRecipe(**fields, reference_count=count)


def _nonempty_string(value: str) -> str:
    if type(value) is not str or not value:
        raise ValueError("Expected a nonempty string")
    return value


def _positive_int(value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("Expected a positive integer")
    return value


def _nonnegative_int(value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer")
    return value


def _list(value: list) -> list:
    if type(value) is not list:
        raise ValueError("Expected a list")
    return value
