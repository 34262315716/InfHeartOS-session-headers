"""Private native generator drafts and explicit, identifiable training requests."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import OpenImageIO as oiio

from ...i18n import _T

from ..clients.universal_client import UniversalClient
from ..clients.submission_params import build_submission_params_from_spec
from ..clients.wrapper import StudioWrapper
from ..core.generation_state import GenerationStateStore
from ..core.studio_session import StudioSession
from ..generation.service import (GenerationService, ImageGenerationRequest, ModelGenerationRequest,
                                  PreparedMediaGeneration, PreparedModelGeneration)

if TYPE_CHECKING:
    from ..panels.app import AIStudio


def validate_result_image(path: str | Path) -> bool:
    """Decode a bounded local result once before recording a successful lesson.

    A filename, MIME label, or valid header alone is insufficient: truncated
    downloads must not advance the course. OIIO is bundled with the runtime.
    """
    source = Path(path)
    try:
        if (not source.is_file() or not 32 <= source.stat().st_size <= 64 * 1024 * 1024
                or source.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}):
            return False
        decoder = oiio.ImageInput.open(str(source))
        if decoder is None:
            oiio.geterror()
            return False
        try:
            spec = decoder.spec()
            if (not 0 < spec.width <= 16384 or not 0 < spec.height <= 16384
                    or spec.width * spec.height > 32 * 1024 * 1024
                    or spec.depth != 1 or not 1 <= spec.nchannels <= 4):
                return False
            pixels = decoder.read_image(format=oiio.UINT8)
            error = decoder.geterror()
            return pixels is not None and not error
        finally:
            decoder.close()
    except (OSError, RuntimeError, ValueError, TypeError):
        return False


class PracticeGenerationState(GenerationStateStore):
    """An ordinary store instance with a course-owned path, never the singleton."""

    def __new__(cls, path: Path) -> PracticeGenerationState:
        return object.__new__(cls)

    def __init__(self, path: Path) -> None:
        self._practice_path = path
        self._init_once()

    @property
    def path(self) -> Path:
        return self._practice_path


class TrainingGenerationBridge:
    def __init__(self, app: AIStudio, directory: Path) -> None:
        self.app = app
        self.directory = directory
        self.previous_client = app.client
        self.previous_session = app.session
        self.previous_store = app.generation_state_store
        self.previous_channels = {
            model.model_name: app.model_registry.get_selected_channel(model.model_name)
            for model in app.model_registry.list_models()
            if app.model_registry.get_selected_channel(model.model_name)
        }
        self.store = PracticeGenerationState(directory / "generation-draft.json")
        self.active = False

    def enter(self) -> None:
        if self.active:
            return
        self.app.release_keyboard_focus(keep_pinned=False)
        self.previous_client.persist_state()
        self.previous_store.flush(force=True)
        self.store.load()
        client = UniversalClient()
        client._generation_state_store = self.store
        client._state_baselines.clear()
        session = StudioSession(self.previous_session.active_panel, StudioWrapper())
        session.mark_model_list_ready(self.app.state.is_model_list_ready)
        previous_model = self.previous_client.model_name
        saved_model = self.store.last_model(self.previous_session.active_panel.value).get("model_name", "")
        model_name = saved_model if saved_model and self.app.model_registry.has_model(saved_model) else previous_model
        try:
            if model_name:
                client.restore_model_state(model_name)
                session.select_model(model_name)
        except Exception:
            self._restore_channels()
            raise
        self.app.client = client
        self.app.session = session
        self.app.generation_state_store = self.store
        self.active = True

    def save(self) -> None:
        if self.active:
            self.app.client.persist_state()
            self.store.flush(force=True)
            if self.store._dirty:
                raise OSError("The practice generation draft could not be saved")

    def leave(self) -> None:
        if not self.active:
            return
        try:
            self.save()
            self.app.release_keyboard_focus(keep_pinned=False)
        finally:
            # Disk errors or focus teardown must not strand the user's app in
            # a private practice draft. The save error still reaches the host.
            self.app.client = self.previous_client
            self.app.session = self.previous_session
            self.app.generation_state_store = self.previous_store
            self.active = False
            self._restore_channels()

    def _restore_channels(self) -> None:
        # The registry owns channel selection globally, unlike client drafts.
        # Reapply the original selections through its public refresh boundary.
        for model_name, channel in self.previous_channels.items():
            if self.app.model_registry.get_selected_channel(model_name) != channel:
                self.app.model_registry.select_channel(model_name, channel)

    def prepare(self) -> PreparedMediaGeneration:
        if not self.active or self.app.active_panel.value != "IMAGE_GENERATION":
            raise ValueError("Open image generation in the practice workspace first")
        client = self.app.client
        config = client.model_config
        if config is None or config.model_id == "bas-ui-debug-image" or config.category != "IMAGE_GENERATION":
            raise ValueError("Choose an image service, or skip this request and select a starting material")
        spec = client.build_task_spec()
        params = build_submission_params_from_spec(spec, self.app.context, client.push_error)
        # The bounded lesson sends exactly one image with this service's public
        # request fields. Never silently discard options visible in the form.
        if params.get("batch_count", 1) != 1:
            raise ValueError("Set Batch Count to 1 for this training request")
        if params.get("post_process", "None") not in (None, "", "None"):
            raise ValueError("Set Post Process to None for this training request")
        supported = {"prompt", "reference_images", "aspect_ratio", "resolution", "__action", "batch_count", "post_process"}
        unsupported = [str(key) for key, value in params.items()
                       if key not in supported and value not in (None, "", [], {})]
        if unsupported:
            raise ValueError(_T("This training request does not support these options: ") + ", ".join(unsupported))
        raw_refs = params.get("reference_images", ())
        if not isinstance(raw_refs, (list, tuple)) or any(not isinstance(value, str) for value in raw_refs):
            raise ValueError("Training references must be local image paths")
        references = tuple(raw_refs)
        request = ImageGenerationRequest(
            prompt=str(params.get("prompt", "")),
            model_name=client.model_name,
            reference_images=references,
            action=spec.action or config.default_action,
            aspect_ratio=str(params.get("aspect_ratio", "Auto")),
            resolution=str(params.get("resolution", "1K")),
            source_locations=spec.source_locations,
        )
        return GenerationService.get_instance().prepare_image_request(request)

    def model_request(self) -> ModelGenerationRequest:
        """Read the private native draft without quoting or submitting a service."""
        if not self.active or self.app.active_panel.value != "MODEL_GENERATION":
            raise ValueError("Open model generation in the practice workspace first")
        client = self.app.client
        config = client.model_config
        if config is None or config.category != "MODEL_GENERATION" or config.request_builder != "TripoV3ModelBuilder":
            raise ValueError("Choose a configured Tripo image-to-model service for this optional practice")
        spec = client.build_task_spec()
        if spec.action and spec.action != config.default_action:
            raise ValueError("This training route supports the standard image-to-model action")
        params = build_submission_params_from_spec(spec, self.app.context, client.push_error)
        supported = {"reference_images", "face_limit", "texture_type", "texture_quality", "auto_size",
                     "orientation", "texture_alignment", "geometry_quality", "quad", "smart_low_poly",
                     "generate_parts", "__action", "batch_count", "post_process"}
        if params.get("input_mode") == "Single":
            params.pop("input_mode")
        unsupported = [str(key) for key, value in params.items()
                       if key not in supported and value not in (None, "", [], {})]
        if unsupported:
            raise ValueError(_T("This training request does not support these options: ") + ", ".join(unsupported))
        if params.get("batch_count", 1) != 1 or params.get("post_process", "None") not in (None, "", "None"):
            raise ValueError("Use one model without post processing for this training request")
        references = params.get("reference_images", ())
        if not isinstance(references, (list, tuple)) or len(references) != 1 or not isinstance(references[0], str):
            raise ValueError("Choose exactly one local reference image for this model request")
        request = ModelGenerationRequest(
            image_path=references[0], model_name=client.model_name,
            face_limit=params.get("face_limit", 5000), texture_type=params.get("texture_type", "Default"),
            texture_quality=params.get("texture_quality", "detailed"), auto_size=params.get("auto_size", "Enable"),
            orientation=params.get("orientation", ""), texture_alignment=params.get("texture_alignment", ""),
            geometry_quality=params.get("geometry_quality", ""), quad=params.get("quad", False),
            smart_low_poly=params.get("smart_low_poly", False), generate_parts=params.get("generate_parts", False),
            source_locations=spec.source_locations)
        return request

    def prepare_model(self) -> PreparedModelGeneration:
        """Quote exactly one Tripo image-to-model draft without dispatching it."""
        return GenerationService.get_instance().prepare_model_request(self.model_request())
