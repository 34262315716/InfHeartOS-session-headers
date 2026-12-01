"""One material workbench draft. The generation history owns all submitted work and result files."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from uuid import uuid4

import bpy

from .material_transfer import (applied_binding, capture_target, check_embedded_glb, check_material, resolve_target, single_target,
                                target_object, verify_original_model, version_target)
from .material_versions import MaterialVersion, object_texture_tasks, object_versions
from ..account import Account
from ..account.session_scope import SessionScope
from ..account.task_query import VENDOR_TRIPO
from ..agent.project_context import capture_guard
from ..assets.browser_model import generation_key
from ..assets.models import ManagedAsset
from ..assets.service import AssetLibraryService
from ..clients.history.history import StudioHistory, StudioHistoryItem
from ..clients.history.media import history_media_root, persist_history_outputs
from ..core.asset_origin import read_asset_origin
from ..core.local_assets import staged_approved_image_paths, validate_local_image_path
from ..core.retexture_request import (DEFAULT_TEXTURE_ALIGNMENT, DEFAULT_TEXTURE_IMAGES_FORMAT, DEFAULT_TEXTURE_QUALITY,
                                      RETEXTURE_ACTION, TEXTURE_ALIGNMENTS, TEXTURE_GUIDANCE_SLOTS, TEXTURE_QUALITIES,
                                      MaterialTarget, RetextureRequest, TextureGuidance, TextureReference, glb_digest)
from ..generation.service import GenerationService
from ..gui.asset_drag_payload import AssetDragPayload, material_version_payload
from ..gui.preview_runtime import track
from ..spaces.provenance import capture_source_locations
from ...utils.asset_transfer import temporary_mesh_snapshot
from ...utils.model_reference_render import render_model_reference
from ...utils.object_lock import is_locked

if TYPE_CHECKING:
    from ..panels.app import AIStudio
    from ..scene_actions.models import SelectionSnapshot


def result_path(item: StudioHistoryItem) -> Path:
    for mime, name in item.outputs:
        path = Path(name)
        if (mime.startswith("model/") or path.suffix.lower() == ".glb") and path.suffix.lower() == ".glb" and path.is_file():
            return path
    raise ValueError("DCC history did not return a local GLB for this texture task")


def history_target(item: StudioHistoryItem) -> MaterialTarget:
    data = item.spec.params.get("material_target")
    if item.spec.action != RETEXTURE_ACTION or not isinstance(data, dict):
        raise ValueError("This task has no material target")
    return MaterialTarget(**data)


def apply_history_material(context: bpy.types.Context, item: StudioHistoryItem, target: MaterialTarget, *,
                           digest: str = "", restore_original: bool = False) -> str:
    """Use the same undoable scene operation for generation, drops and version choices."""
    # The operator imports the history helpers in this module at registration.
    from ...ops.material_retexture import run_material_operator

    if item.scope is None or item.scope != Account.get_instance().session_scope:
        raise ValueError("Return to the account that submitted this task")
    obj = resolve_target(context, target)
    if is_locked(obj):
        raise ValueError("The target object is locked")
    label = obj.name
    if not restore_original and not digest:
        digest = glb_digest(result_path(item))
    run_material_operator(context, item.task_id, target, digest, restore_original=restore_original)
    return label


@dataclass(frozen=True)
class MaterialPreview:
    task_id: str  # Empty selects the original surface.
    path: str
    digest: str
    target: MaterialTarget | None
    reason: str = ""
    drag: AssetDragPayload | None = None
    applied: bool = False
    restore_task: str = ""
    guidance: TextureGuidance | None = None
    needs_cover: bool = False


@dataclass(frozen=True)
class _DraftTarget:
    scene_uid: int
    object_uid: int
    file_current: Callable[[], bool]

    def resolve(self, context: bpy.types.Context) -> bpy.types.Object:
        if not self.file_current():
            raise ValueError("The original Blender file was closed or reloaded")
        scene = context.scene
        if scene is not None and scene.session_uid == self.scene_uid:
            for obj in scene.objects:
                if obj.session_uid == self.object_uid:
                    return obj
        raise ValueError("Return to the original scene and target object before generating")


class MaterialWorkshop:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.phase = "draft"
        self.prompt = self.error = self.message = self.label = ""
        self.guidance_mode = "text"
        self.images_format = DEFAULT_TEXTURE_IMAGES_FORMAT
        self.references: dict[str, TextureReference] = {}
        self.texture_quality = DEFAULT_TEXTURE_QUALITY
        self.texture_alignment = DEFAULT_TEXTURE_ALIGNMENT
        self.task_id = self.digest = self.direct_reason = ""
        self.previews: tuple[str, ...] = ()
        self.target: MaterialTarget | None = None
        self._draft_target: _DraftTarget | None = None
        self.versions: tuple[MaterialVersion, ...] = ()
        self.preview: MaterialPreview | None = None
        self._versions_revision = -1
        self._follow_result = True
        self._auto_preview_for = ""
        self._destination: MaterialTarget | None = None
        self._drop_original_signature = ""
        self._destination_source: Path | None = None
        self.scope: SessionScope | None = None
        self.locations: list[dict] = []
        self._directory = TemporaryDirectory(prefix="iho-material-workshop-")
        self._closed = False
        self._review_invalidated = False
        self._file_cache: dict[Path, tuple[tuple[int, ...], str]] = {}
        self._surface_checks: dict[tuple, str] = {}
        track(self)

    def revalidate(self) -> None:
        self._review_invalidated = True

    def invalidate(self) -> None:
        self._review_invalidated = True
        self._surface_checks.clear()

    @property
    def busy(self) -> bool:
        return self.phase in {"preparing", "running", "uncertain", "saving"}

    @property
    def can_submit(self) -> bool:
        return (not self._closed and self.phase == "draft" and self._draft_target is not None
                and not self.guidance.validation_error())

    @property
    def guidance(self) -> TextureGuidance:
        slots = TEXTURE_GUIDANCE_SLOTS.get(self.guidance_mode, ())
        references = tuple(self.references[slot] for slot in slots if slot in self.references)
        return TextureGuidance(self.guidance_mode, self.prompt if self.guidance_mode == "text" else "",
                               references, self.images_format)

    def _capture_draft_target(self, context: bpy.types.Context, obj: bpy.types.Object) -> None:
        self.target = capture_target(context, obj)
        # Undo can rewind custom properties while Blender keeps the same IDs in this session.
        self._draft_target = _DraftTarget(context.scene.session_uid, obj.session_uid, capture_guard())

    def open(self, objects: Sequence[bpy.types.Object], snapshot: SelectionSnapshot) -> None:
        obj = single_target(objects)
        self._capture_draft_target(self.app.context, obj)
        self.label = obj.name
        self.scope = Account.get_instance().session_scope
        self.locations = snapshot.source_locations
        if self.scope:
            history = StudioHistory.get_instance()
            tasks = object_texture_tasks(history.items, self.scope, self.target)
            binding = applied_binding(obj, self.target, self.scope.cache_key)
            if binding:
                applied = history.find_by_task_id(binding["task"], self.scope)
                if applied and applied.spec.action == RETEXTURE_ACTION and applied.status == applied.STATUS_SUCCESS:
                    if applied not in tasks or history_target(tasks[0]).material != binding["original_signature"]:
                        self.open_history(applied, destination=obj)
                        return
            if tasks:
                self.open_history(tasks[-1])

    def bind(self, obj: bpy.types.Object) -> None:
        """Point a draft at ``obj``; the description and reference stay for the new model."""
        if self.phase != "draft":
            raise ValueError("Finish the current action first")
        # The draft target too: submit resolves the model through it (it survives undo, ``target`` alone does not).
        self._capture_draft_target(self.app.context, obj)
        self.label = obj.name
        self.scope = Account.get_instance().session_scope
        self.locations = capture_source_locations(self.app.context, (obj,))
        self._versions_revision = -1
        self.clear_feedback()

    def unbind(self) -> None:
        """Forget the draft's model; the description and reference stay."""
        if self.phase != "draft":
            return
        self.target = None
        self._draft_target = None
        self.label = ""
        self.locations = []
        self.versions = ()
        self._versions_revision = -1
        self.clear_feedback()

    def resume_draft(self) -> None:
        """Return a submitted draft to editing for the same model; history owns the submitted task."""
        if self.phase not in {"running", "uncertain"}:
            return
        self.phase = "draft"
        self.task_id = ""
        self.error = self.message = ""
        self._versions_revision = -1

    def latest_version(self) -> MaterialVersion | None:
        """The newest submitted material version of the draft's model in the signed-in account."""
        if self.scope is None or self.scope != Account.get_instance().session_scope:
            return None
        self._refresh_versions()
        return self.versions[-1] if self.versions else None

    def open_history(self, item: StudioHistoryItem, *, destination: bpy.types.Object | None = None) -> None:
        if item.scope is None or item.scope != Account.get_instance().session_scope:
            raise ValueError("Return to the account that submitted this task")
        self.target = history_target(item)
        self._draft_target = None
        self.scope, self.task_id = item.scope, item.task_id
        self.label = item.spec.params.get("target_label") or self.label
        self.locations = item.spec.source_locations
        self._load_generation_inputs(item)
        if destination is not None:
            self._destination = capture_target(self.app.context, destination)
            binding = applied_binding(destination, self._destination, self.scope.cache_key)
            if not binding:
                raise ValueError("The current material has changed. Review it again.")
            self._drop_original_signature = binding["original_signature"]
            self.label = destination.name
            self._destination_source = Path(self._directory.name) / "drop-original.glb"
            materials = (binding.get("original_material"),) if binding["original_slots"] else ()
            with temporary_mesh_snapshot(self.app.context, destination, materials=materials) as exported:
                shutil.copyfile(exported, self._destination_source)
        self._versions_revision = -1
        self.phase = "running"
        self.poll()

    def _load_generation_inputs(self, item: StudioHistoryItem) -> None:
        params = item.spec.params
        guidance = TextureGuidance.from_params(params)
        self.guidance_mode, self.prompt = guidance.mode, guidance.prompt
        self.images_format = guidance.images_format
        self.references = {reference.slot: reference for reference in guidance.references}
        quality = params.get("texture_quality", DEFAULT_TEXTURE_QUALITY)
        self.texture_quality = quality if isinstance(quality, str) and quality in TEXTURE_QUALITIES else DEFAULT_TEXTURE_QUALITY
        alignment = params.get("texture_alignment", DEFAULT_TEXTURE_ALIGNMENT)
        self.texture_alignment = (alignment if isinstance(alignment, str) and alignment in TEXTURE_ALIGNMENTS
                                  else DEFAULT_TEXTURE_ALIGNMENT)

    def owns_history(self, item: StudioHistoryItem) -> bool:
        if self._destination is not None or item.scope != self.scope or self.scope != Account.get_instance().session_scope:
            return False
        self._refresh_versions()
        return any(v.task_id == item.task_id for v in self.versions)

    def new_version(self, *, base_task_id: str = "") -> None:
        if self.busy or self.target is None:
            return
        base = base_task_id or (self.preview.task_id if self.preview else "")
        if base:
            self._load_generation_inputs(self._item(base))
        context = self.app.context
        obj = target_object(context, self._destination or self.target)
        self._capture_draft_target(context, obj)
        if self._destination is not None:
            self.locations = capture_source_locations(context, (obj,))
        self._destination = self._destination_source = None
        self._drop_original_signature = ""
        self._versions_revision = -1
        self._refresh_versions()
        if self.preview and self.preview.task_id not in {v.task_id for v in self.versions}:
            self.preview = None
        self.previews = ()
        self.error = self.message = self.task_id = self.direct_reason = self.digest = ""
        self.phase = "draft"

    def can_edit_reference(self, slot: str) -> bool:
        return (not self._closed and self.phase == "draft"
                and slot in TEXTURE_GUIDANCE_SLOTS.get(self.guidance_mode, ()))

    def set_reference(self, slot: str, payload: AssetDragPayload) -> bool:
        if not self.can_edit_reference(slot) or payload.items or payload.media_kind != "image":
            return False
        self.set_reference_path(slot, payload.path)
        return True

    def set_reference_path(self, slot: str, path: str) -> None:
        if not self.can_edit_reference(slot):
            return
        image = validate_local_image_path(path)
        # Kept under the original file name so reference thumbnails label it as the user knows it.
        folder = Path(self._directory.name) / f"reference-{image.sha256}"
        folder.mkdir(exist_ok=True)
        frozen = folder / image.path.name
        if not frozen.is_file():
            with staged_approved_image_paths([str(image.path)], {image.path.as_posix(): image.sha256}) as staged:
                try:
                    shutil.copyfile(staged[0], frozen)
                except OSError:
                    frozen.unlink(missing_ok=True)
                    raise
        self.references[slot] = TextureReference(slot, frozen.as_posix(), Path(path).name, image.sha256)
        self.error = self.message = ""

    def clear_reference(self, slot: str) -> None:
        if self.can_edit_reference(slot):
            self.references.pop(slot, None)
            self.error = self.message = ""

    def clear_feedback(self) -> None:
        """Drop the last error or notice once the user edits the draft."""
        if self.phase == "draft":
            self.error = self.message = ""

    def _original_task(self, obj: bpy.types.Object) -> StudioHistoryItem | None:
        origin = read_asset_origin(obj)
        for item in StudioHistory.get_instance().items:
            if (item.scope != self.scope or item.task_type != VENDOR_TRIPO or not item.backend_task_id
                    or item.spec.generation_type != "MODEL_GENERATION" or item.spec.action != "generate"
                    or item.status != item.STATUS_SUCCESS):
                continue
            matches_origin = origin and (origin.task_id == item.task_id or
                                         any(origin.path == path for _, path in item.outputs))
            if not (matches_origin or item.backend_task_id in obj.name or item.backend_task_id in obj.data.name):
                continue
            try:
                verify_original_model(self.app.context, obj, result_path(item))
            except (OSError, RuntimeError, ValueError):
                continue  # Local edits or missing originals use a fresh export.
            return item
        return None

    def begin_submit(self) -> bool:
        if not self.can_submit:
            return False
        self.scope = self.scope or Account.get_instance().session_scope
        self.phase = "preparing"
        self.error = self.message = ""
        return True

    def submit(self) -> None:
        target, draft, scope = self.target, self._draft_target, self.scope
        if self._closed or self.phase != "preparing" or target is None or draft is None:
            return
        try:
            if scope is None:
                raise ValueError("Please sign in first")
            if scope != Account.get_instance().session_scope:
                raise ValueError("The generation account changed; review this request again")
            guidance = self.guidance
            if reason := guidance.validation_error():
                raise ValueError(reason)
            context = self.app.context
            obj = draft.resolve(context)
            current = capture_target(context, obj)
            if (current.document_id, current.scene_id, current.object_id) != (
                    target.document_id, target.scene_id, target.object_id):
                self.locations = capture_source_locations(context, (obj,))
                self._versions_revision = -1
                self.preview, self.previews = None, ()
            self.target = current
            self.label = obj.name
            references = []
            for reference in guidance.references:
                image = validate_local_image_path(reference.path)
                if reference.sha256 and image.sha256 != reference.sha256:
                    raise ValueError("The reference image changed after the texture quote")
                references.append(replace(reference, path=image.path.as_posix(), sha256=image.sha256))
            guidance = replace(guidance, references=tuple(references))
            origin = self._original_task(obj)
            with temporary_mesh_snapshot(context, obj) as path:
                request = RetextureRequest(current, guidance, str(path), glb_digest(path, for_upload=origin is None),
                                           origin.backend_task_id if origin else "", target_label=self.label,
                                           texture_quality=self.texture_quality, texture_alignment=self.texture_alignment)
                resolve_target(context, request.target)
                self._persist_and_submit(request, scope)
        finally:
            if self.phase == "preparing":
                self.phase = "draft"

    def _persist_and_submit(self, request: RetextureRequest, scope: SessionScope) -> None:
        task_id = str(uuid4())
        references = request.guidance.references
        hashes = {reference.path: reference.sha256 for reference in references}
        with staged_approved_image_paths([reference.path for reference in references], hashes) as staged:
            inputs = [("model/glb", request.source_path), *(("image/*", path) for path in staged)]
            durable = persist_history_outputs(inputs, task_id)
        try:
            source = durable[0][1]
            if source == request.source_path:
                raise ValueError("Could not keep the model snapshot for generation history")
            if any(saved[1] == original[1] for saved, original in zip(durable[1:], inputs[1:], strict=True)):
                raise ValueError("Could not keep the reference image for generation history")
            saved_references = tuple(replace(reference, path=path)
                                     for reference, (_, path) in zip(references, durable[1:], strict=True))
            guidance = replace(request.guidance, references=saved_references)
            self._refresh_versions()
            version = self.versions[-1].number + 1 if self.versions else 1
            request = replace(request, source_path=source, guidance=guidance, version_number=version)
            GenerationService.get_instance().submit_retexture(request, scope, task_id, self.locations)
        except Exception:
            if StudioHistory.get_instance().find_by_task_id(task_id, scope) is not None:
                self.task_id, self.phase = task_id, "running"
            else:
                for (_, staged_path), (_, saved_path) in zip(inputs, durable):
                    if saved_path != staged_path:
                        Path(saved_path).unlink(missing_ok=True)
            raise
        self.task_id, self.phase = task_id, "running"
        self._follow_result = True
        self.error = self.message = ""

    def _item(self, task_id: str | None = None) -> StudioHistoryItem:
        if self.scope is None or self.scope != Account.get_instance().session_scope:
            raise ValueError("Return to the account that submitted this task")
        item = StudioHistory.get_instance().find_by_task_id(self.task_id if task_id is None else task_id, self.scope)
        if item is None:
            raise ValueError("The texture task is unavailable in this history")
        return item

    def poll(self) -> None:
        if self.scope and self.scope != Account.get_instance().session_scope:
            self.versions, self.preview, self.previews = (), None, ()
            self.phase, self.error = "detached", "Return to the account that submitted this task"
            return
        self._refresh_versions()
        if self._review_invalidated:
            self._review_invalidated = False
            if self.preview and not self._closed:
                try:
                    self.select_version(self.preview.task_id)
                except (OSError, RuntimeError, ValueError) as error:
                    self.error = str(error)
        if self.phase not in {"running", "uncertain"}:
            return
        try:
            item = self._item()
        except ValueError as error:
            self.phase, self.error = "detached", str(error)
            return
        self.error = ""
        self.message = item.progress_message or item.status
        if (item.status != item.STATUS_SUCCESS and self._follow_result and self.preview is None
                and self.versions and self._auto_preview_for != item.task_id):
            self._auto_preview_for = item.task_id
            previous = next((v.task_id for v in reversed(self.versions) if v.status == item.STATUS_SUCCESS), "")
            try:
                self.select_version(previous)
            except (OSError, ValueError, RuntimeError):
                pass  # The active job can still deliver a result if an earlier local snapshot was removed.
            self._follow_result = True
        if item.status == item.STATUS_SUCCESS:
            try:
                result_path(item)
                self.phase, self.message = "ready", "Texture result ready"
                if self._follow_result:
                    self.select_version(item.task_id)
                    if self.preview and self.preview.applied:
                        self.phase, self.message = "applied", "Material applied"
            except ValueError as error:
                self.phase, self.error = "failed", str(error)
        elif item.status in {item.STATUS_FAILED, item.STATUS_CANCELLED}:
            self.phase, self.error = "failed", item.error_message or item.status
        elif item.status == item.STATUS_UNKNOWN:
            self.phase, self.message = "uncertain", "Waiting for DCC to confirm the task status"
        else:
            self.phase = "running"

    def _refresh_versions(self) -> None:
        if self.target is None or self.scope is None:
            return
        history = StudioHistory.get_instance()
        if self._versions_revision != history.membership_revision:
            self.versions = object_versions(history.items, self.scope, self.target)
            self._versions_revision = history.membership_revision

    def _original_source(self) -> Path:
        if self._destination_source is not None:
            return self._destination_source
        if not self.versions:
            raise ValueError("The texture task is unavailable in this history")
        first = self._item(self.versions[0].task_id)
        path = Path(first.spec.params["source_model"])
        if self._preview_digest(path) != first.spec.params.get("source_digest"):
            raise ValueError("The model changed after the texture quote")
        return path

    def _preview_digest(self, path: Path) -> str:
        stat = path.stat()
        signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        cached = self._file_cache.get(path)
        if cached is None or cached[0] != signature:
            check_embedded_glb(path)
            cached = (signature, glb_digest(path))
            self._file_cache[path] = cached
        return cached[1]

    def select_version(self, task_id: str) -> None:
        if self.scope is None or self.scope != Account.get_instance().session_scope:
            raise ValueError("Return to the account that submitted this task")
        self._refresh_versions()
        if self.preview and self.preview.task_id != task_id and self.message in {
                "Material applied", "Original material restored", "Saved to the asset library"}:
            self.message = ""
        self._follow_result = False
        self.preview, self.previews, self.direct_reason = None, (), ""
        if not task_id:
            path = self._original_source()
            digest = self._preview_digest(path)
            quoted = self._destination or history_target(self._item(self.versions[0].task_id))
            target = None
            restore_task = ""
            try:
                current = version_target(self.app.context, quoted, self.scope.cache_key)
                binding = applied_binding(target_object(self.app.context, current), current, self.scope.cache_key)
                if binding.get("original_signature") == (self._drop_original_signature or quoted.material):
                    target, restore_task = current, binding["task"]
            except (ValueError, RuntimeError):
                pass  # The saved source remains viewable independently of the current scene.
            self.preview = MaterialPreview("", str(path), digest, target, restore_task=restore_task)
            return
        if not any(v.task_id == task_id for v in self.versions):
            raise ValueError("The texture task is unavailable in this history")
        item = self._item(task_id)
        if item.status != item.STATUS_SUCCESS:
            raise ValueError("This material version is not ready")
        path = result_path(item)
        digest = self._preview_digest(path)
        target = None
        applied = False
        try:
            if self._destination is not None:
                target = version_target(self.app.context, self._destination, self.scope.cache_key)
                obj = target_object(self.app.context, target)
            else:
                target = version_target(self.app.context, history_target(item), self.scope.cache_key)
                obj = target_object(self.app.context, target)
            self.label = obj.name
            key = (target.document_id, target.scene_id, target.object_id, target.geometry, digest,
                   len(obj.material_slots), obj.data.users)
            if key not in self._surface_checks:
                try:
                    check_material(self.app.context, obj, path)
                except ValueError as error:
                    self._surface_checks[key] = str(error)
                else:
                    self._surface_checks[key] = ""
            if reason := self._surface_checks[key]:
                raise ValueError(reason)
            applied = applied_binding(obj, target, self.scope.cache_key).get("task") == task_id
        except (ValueError, OSError, RuntimeError) as error:
            self.direct_reason = str(error)
            target = None
        guidance = TextureGuidance.from_params(item.spec.params)
        self.preview = MaterialPreview(task_id, str(path), digest, target, self.direct_reason, material_version_payload(item),
                                      applied=applied, guidance=guidance,
                                      needs_cover=not item.get_output_file_image() and (item.material_thumbnail != digest
                                                       or not Path(item.material_cover()).is_file()))
        self.digest = digest

    def save_preview_cover(self, preview: MaterialPreview, render: Callable[[Path], None]) -> None:
        """Only write beside the durable copy owned by generation history."""
        if self.preview is not preview or not preview.needs_cover:
            return
        item = self._item(preview.task_id)
        path = result_path(item)
        if not path.resolve().is_relative_to(history_media_root().resolve()):
            return
        cover = path.with_name(f"material-{preview.digest}.png")
        if not cover.exists():
            temporary = cover.with_name(f".{uuid4().hex}.png")
            try:
                render(temporary)
                temporary.replace(cover)
            finally:
                temporary.unlink(missing_ok=True)
        item.material_thumbnail = preview.digest
        StudioHistory.get_instance().update_item(item)
        self.preview = replace(preview, needs_cover=False, drag=material_version_payload(item))

    def compare(self) -> None:
        if not self.preview or not self.preview.task_id:
            return
        self.select_version(self.preview.task_id)
        paths = []
        for label, source in (("source", str(self._original_source())), ("candidate", self.preview.path)):
            destination = Path(self._directory.name) / f"{label}-{uuid4().hex}.png"
            render_model_reference(self.app.context, str(destination), file_path=source, resolution=320)
            paths.append(str(destination))
        self.previews = tuple(paths)
        if self.phase in {"ready", "compared", "applied"}:
            self.phase = "compared"

    def apply(self) -> None:
        preview = self.preview
        if preview is None or preview.target is None:
            return
        item = self._item(preview.task_id or preview.restore_task)
        apply_history_material(self.app.context, item, preview.target, digest=preview.digest,
                               restore_original=bool(preview.restore_task))
        if self.phase in {"ready", "compared", "applied"}:
            self.phase = "applied"
        self.message = "Original material restored" if preview.restore_task else "Material applied"
        self.select_version(preview.task_id)

    def save_asset(self) -> None:
        if self.phase in {"preparing", "saving"} or not self.preview or not self.preview.task_id:
            return
        item = self._item(self.preview.task_id)
        path = str(result_path(item))
        check_embedded_glb(Path(path))
        library = AssetLibraryService.get_instance()
        key = generation_key(item.data, path)
        phase = self.phase

        def done(assets: list[ManagedAsset], error: Exception | None) -> None:
            if error is None and assets:
                try:
                    library.store.link_generation_outputs({assets[0].id: [key]})
                except (ValueError, OSError, RuntimeError) as exc:
                    error = exc
            if not self._closed:
                self.phase = phase
                self.error = str(error) if error else ""
                self.message = "" if error else "Saved to the asset library"
        library.import_files_async([path], done)
        self.phase = "saving"
        if library.warn_large_import and Path(path).stat().st_size > 300_000_000:
            self.app.settings_panel.open_unified("history")

    def close(self) -> None:
        self._closed = True
        self._directory.cleanup()
