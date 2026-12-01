"""Independent, single-input video/3D drafts with explicit quote and submission."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields, MISSING, replace
import hashlib
import json
import math
from pathlib import Path
from queue import Empty, Queue
import threading
import time
from uuid import uuid4

from .service import SceneActionService, _main_thread
from ..core.generation_placeholders import request_for_task
from ..gui.asset_drag_payload import AssetDragPayload, asset_payload_key, iter_asset_leaves, iter_asset_payloads
from ..core.asset_list import MediaType
from ..core.media_formats import MEDIA_FORMATS
from ..core.source_locations import merge_source_locations, result_source_locations
from ...logger import logger


_KINDS = frozenset({"MODEL_GENERATION", "VIDEO_GENERATION"})
_TERMINAL = frozenset({"success", "failed", "cancelled", "error"})
_EXCLUDED_PARAMS = frozenset({"image_path", "reference_images", "model_name", "source_locations"})
_WAIT = "The current preparation is busy. Your added references are kept; retry when it finishes."
_SIGN_IN = "Sign in to generate. Your prepared references and settings are kept."
_ALREADY_SUBMITTED = "This reference already has a generation task. View its result or choose another reference."
_MODEL_SUFFIXES = MEDIA_FORMATS.extensions(MediaType.MODEL, capability="generation_reference")
_VIDEO_SUFFIXES = MEDIA_FORMATS.extensions(MediaType.VIDEO, capability="generation_reference")


def _signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def _catalog(values, kind):
    return tuple(copy.deepcopy(model) for model in values
                 if model.get("generation_type") == kind and "generate" in model.get("actions", ("generate",))
                 and (kind == "MODEL_GENERATION" or any(
                     param.get("name") in {"multi_source_media", "start_end_frames", "reference_images"}
                     for param in model.get("parameters", ()))))


def _images(prepared):
    image = getattr(prepared, "image", None)
    return (image,) if image is not None else tuple(prepared.images)


@dataclass(frozen=True)
class GenerationDraftQuote:
    request: object
    prepared: object
    fingerprint: str
    model_signature: str
    estimated_credits: int | float
    available_credits: int | float | None


def _is_quoted_credits(value):
    """非负有限数值才是报价: 目录价格可以是小数, 布尔不算。"""
    return type(value) in {int, float} and math.isfinite(value) and value >= 0


@dataclass
class _Item:
    attachment: object
    key: str
    model_key: str = ""
    params: dict = field(default_factory=dict)
    phase: str = "draft"
    error: str = ""
    quote: GenerationDraftQuote | None = None
    task_id: str = ""
    task_status: str = ""
    task_message: str = ""
    task_progress: float | None = None
    results: tuple = ()
    submitted: bool = False


class GenerationDraftService:
    def __init__(self, app, generation_type, *, generation=None, actions_factory=None, login_check=None,
                 submission_check=None, preferred_model=""):
        if generation_type not in _KINDS:
            raise ValueError("Generation drafts support video or 3D generation")
        self.app = app
        self.generation_type = self.kind = generation_type
        self._generation = generation
        self._actions_factory = actions_factory or SceneActionService
        self._actions = self._actions_factory(app)
        self._login_check = login_check
        self._submission_check = submission_check
        # Type-level preferred model (provider/model key or display name). It
        # is advisory and is matched against the live catalog on refresh.
        self.preferred_model = str(preferred_model or "").strip()
        self._events = Queue()
        self._items = []
        self.selected_index = -1
        self.models = ()
        self.catalog_loading = False
        self._model_key = ""
        self._params = {"prompt": ""} if generation_type == "VIDEO_GENERATION" else {}
        self._closed = False
        self._operation = ""
        self._error = ""
        self._catalog_error = ""
        self._message = ""
        self._revision = 0
        self._catalog_revision = 0
        self._polling = False
        self._next_poll = 0.0
        self._snapshot = None
        self.failed_snapshot = None
        self.source_snapshot = None

    @property
    def _item(self):
        return self._items[self.selected_index] if 0 <= self.selected_index < len(self._items) else None

    @property
    def attachments(self):
        return tuple(item.attachment for item in self._items)

    @property
    def active_attachment(self):
        return self._item.attachment if self._item else None

    @property
    def params(self):
        return self._item.params if self._item else self._params

    @property
    def model_key(self):
        return self._item.model_key if self._item else self._model_key

    @property
    def selected_model(self):
        return next((model for model in self.models if self.key_for(model) == self.model_key), None)

    @staticmethod
    def key_for(model):
        return str(model.get("model_key") or model.get("model_name") or "")

    @property
    def busy(self):
        return bool(self._operation)

    @property
    def logged_in(self):
        if self._login_check is not None:
            return bool(self._login_check())
        from ..account import Account
        return bool(getattr(getattr(Account, "_INSTANCE", None), "logged_in", False))

    @property
    def phase(self):
        return self._operation or (self._item.phase if self._item else "error" if self.error else "draft")

    @property
    def error(self):
        return self._error or (self._item.error if self._item else "") or self._catalog_error

    @property
    def status_message(self):
        if self.error:
            return self.error
        if self._operation:
            return {"materializing": "Preparing references", "quoting": "Checking generation cost",
                    "submitting": "Submitting generation"}[self._operation]
        return (self._item.task_message if self._item else "") or self._message

    @property
    def quote(self):
        return self._item.quote if self._item else None

    @property
    def task_id(self):
        return self._item.task_id if self._item else ""

    @property
    def task_status(self):
        return self._item.task_status if self._item else ""

    @property
    def task_progress(self):
        return self._item.task_progress if self._item else None

    @property
    def results(self):
        return self._item.results if self._item else ()

    def _alive(self):
        return not self._closed and not self.app.is_closed() and not self.app.should_exit()

    def _api(self):
        if self._generation is None:
            from ..generation.service import GenerationService
            self._generation = GenerationService.get_instance()
        return self._generation

    def _request_type(self):
        from ..generation.service import ModelGenerationRequest, VideoGenerationRequest
        return ModelGenerationRequest if self.kind == "MODEL_GENERATION" else VideoGenerationRequest

    def _dispatch(self, work, done):
        def worker():
            if self._closed:
                return
            try:
                value, error = work(), None
            except Exception as exc:
                value, error = None, exc
            self._events.put((done, value, error))
            if not self._closed:
                from ...timer import Timer
                Timer.put(self.poll)
        threading.Thread(target=worker, name="InfHeartOSGenerationDraft", daemon=True).start()

    def poll(self):
        _main_thread()
        for _ in range(32):
            try:
                done, value, error = self._events.get_nowait()
            except Empty:
                break
            if self._alive():
                try:
                    done(value, error)
                except Exception:
                    logger.exception("Generation draft completion failed")
        pending = tuple((item, item.task_id) for item in self._items if item.task_id and item.phase == "running")
        if not self._alive() or not pending or self._polling or time.monotonic() < self._next_poll:
            return
        self._polling = True
        self._next_poll = time.monotonic() + 1.0

        def read(_context):
            self._polling = False
            if not self._alive():
                return
            for item, task_id in pending:
                if item not in self._items or item.task_id != task_id or item.phase != "running":
                    continue
                try:
                    self._task_update(item, self._api().get_task(task_id))
                except Exception as error:
                    item.error = str(error)
                    self._next_poll = time.monotonic() + 3.0
        self.app.schedule_action(read)

    def _defaults(self, model):
        supported = {param.get("name"): param for param in model.get("parameters", ())}
        result = {}
        for spec in fields(self._request_type()):
            name = spec.name
            if name in _EXCLUDED_PARAMS or (name not in supported and name != "prompt"):
                continue
            if self.kind == "MODEL_GENERATION" and name in {"prompt", "negative_prompt"}:
                continue
            definition = supported.get(name, {})
            fallback = spec.default if spec.default is not MISSING else ""
            value = copy.deepcopy(definition.get("default", fallback))
            options = tuple(definition.get("options") or ())
            if options and value not in options:
                value = options[0]
            if type(fallback) is int:
                if isinstance(value, str) and value.isdigit():
                    value = int(value)
                if type(value) is int:
                    minimum, maximum = definition.get("min"), definition.get("max")
                    if type(minimum) is int:
                        value = max(minimum, value)
                    if type(maximum) is int:
                        value = min(maximum, value)
            result[name] = value
        return result

    def refresh_models(self):
        _main_thread()
        if not self._alive() or self.catalog_loading or self._operation in {"quoting", "submitting"}:
            return False
        self.catalog_loading = True
        self._catalog_revision += 1
        revision = self._catalog_revision

        def ready(models, error):
            if revision != self._catalog_revision:
                return
            self.catalog_loading = False
            if error is not None:
                self._catalog_error = str(error)
                return
            self.models = models
            # Catalog recovery must not erase another operation's retained
            # references notice or the active item's generation failure.
            self._catalog_error = "" if models else "No compatible generation model is available"
            for item in self._items:
                model = next((model for model in models if self.key_for(model) == item.model_key), None)
                if item.quote is not None and item.quote.model_signature != _signature(model):
                    item.quote, item.phase = None, "draft"
            self._select_default()
        self._dispatch(lambda: _catalog(self._api().list_generation_models(self.kind), self.kind), ready)
        return True

    def _select_default(self):
        if self.busy or not self.models:
            return
        try:
            from ..refinement.preferences import choose_preferred_model
            model = choose_preferred_model(self.models, self.preferred_model)
        except ImportError:  # lightweight scene-action testbeds omit refinement package
            model = next((value for value in self.models
                          if self.preferred_model in {value.get("model_key"), value.get("model_name")}), None)
            model = model or next((value for value in self.models if value.get("is_service_default")), self.models[0])
        if model is None:
            return
        self._model_key = self.key_for(model) if not any(self.key_for(value) == self._model_key for value in self.models) else self._model_key
        default = next(value for value in self.models if self.key_for(value) == self._model_key)
        defaults = self._defaults(default)
        self._params = {**defaults, **{key: value for key, value in self._params.items() if key in defaults}}
        for item in self._items:
            if not item.model_key and not item.submitted:
                item.model_key, item.params = self._model_key, copy.deepcopy(self._params)

    def set_preferred_model(self, model_key):
        """Update the advisory type-level default without exposing a picker."""
        _main_thread()
        self.preferred_model = str(model_key or "").strip()
        if self.models and not self.busy:
            self._select_default()
        return True

    def auto_prepare_quote(self):
        """Prepare the current quote; named for one-click workshop actions."""
        return self.prepare_quote()

    def run_preset(self, preset="detail", *, prompt="", submit=False):
        """Apply a workshop preset and quote it in one operation.

        Submission remains explicit by default so account/credit checks and the
        existing approval flow are preserved.  ``submit=True`` is provided for
        trusted direct-action cards that already completed those checks.
        """
        try:
            from ..refinement.preferences import preset_prompt
        except ImportError:
            preset_prompt = lambda _task, _preset: ""
        if self.busy:
            return False
        text = str(prompt or "").strip() or preset_prompt("refine_model", preset)
        if "prompt" in self.params:
            self.update(prompt=text)
        quoted = self.prepare_quote()
        if not quoted or not submit:
            return quoted
        return self.submit()

    def parameter_options(self, name):
        definition = next((param for param in (self.selected_model or {}).get("parameters", ()) if param.get("name") == name), {})
        return tuple(definition.get("options") or ())

    def select_attachment(self, index):
        _main_thread()
        if not self._alive() or self.busy or type(index) is not int or not 0 <= index < len(self._items):
            return False
        self.selected_index = index
        self._error = ""
        return True

    def select_model(self, key):
        _main_thread()
        if not self._alive() or self.busy or (self._item and self._item.submitted):
            return False
        model = next((value for value in self.models if self.key_for(value) == key), None)
        if model is None:
            return False
        if key != self.model_key:
            params = self._defaults(model)
            if "prompt" in params:
                params["prompt"] = self.params.get("prompt", "")
            if self._item:
                self._item.model_key, self._item.params = key, params
                self._edited(self._item)
            self._model_key, self._params = key, copy.deepcopy(params)
        self._error = ""
        return True

    def _edited(self, item):
        item.quote, item.phase, item.error = None, "draft", ""
        self._revision += 1
        self._error = ""

    def update(self, **params):
        _main_thread()
        if not self._alive() or self.busy or (self._item and self._item.submitted):
            return False
        if any(name not in self.params for name in params):
            self._error = "The selected model does not support this parameter"
            return False
        changed = any(self.params[name] != value for name, value in params.items())
        if changed:
            self.params.update(copy.deepcopy(params))
            if self._item:
                self._edited(self._item)
            self._params = copy.deepcopy(self.params)
        return changed

    def accepts(self, payload):
        return bool(self._alive() and not self.busy and payload is not None
                    and tuple(iter_asset_payloads(payload))
                    and all(item.media_kind in {"image", "video", "model", "group"} for item in iter_asset_leaves(payload)))

    def add_payload(self, payload):
        _main_thread()
        if not self._alive() or payload is None or not all(item.media_kind in {"image", "video", "model", "group"}
                                                         for item in iter_asset_leaves(payload)):
            self._error = "Use an image, video, model, or resource group as a reference"
            return False
        try:
            snapshot = self._actions.capture(self.app.context, payload=payload)
            try:
                return self.add_snapshot(snapshot)
            finally:
                self._actions.release(snapshot)
        except Exception as error:
            self._error = str(error)
            return False

    def _release_failed(self):
        if self.failed_snapshot is not None:
            self._actions.release(self.failed_snapshot)
            self.failed_snapshot = None

    def add_snapshot(self, snapshot):
        _main_thread()
        if self._alive() and self.busy:
            try:
                retained = self._actions.adopt_snapshot(snapshot)
                self._release_failed()
                self.failed_snapshot = retained
                self._error = _WAIT
            except Exception as error:
                self._error = str(error)
            return False
        if not self.accepts(snapshot.payload):
            self._error = "Use an image, video, model, or resource group as a reference"
            return False
        try:
            captured = self._actions.adopt_snapshot(snapshot)
        except Exception as error:
            self._error = str(error)
            return False
        self._release_failed()
        self._snapshot = captured
        self.source_snapshot = snapshot
        self._revision += 1
        revision = self._revision
        self._operation, self._error = "materializing", ""
        sources = tuple(iter_asset_payloads(captured.payload))

        def finished(items, error):
            if revision != self._revision or not self._alive():
                return
            self._operation, self._snapshot = "", None
            if error is not None:
                if self.failed_snapshot is None:
                    self.failed_snapshot = captured
                else:
                    self._actions.release(captured)
                self._error = str(error)
            else:
                self._error = ""
                known = {item.key for item in self._items}
                additions = []
                for attachment, key in items:
                    if key not in known:
                        known.add(key)
                        additions.append(_Item(attachment, key, self._model_key, copy.deepcopy(self._params)))
                first = len(self._items)
                self._items.extend(additions)
                if additions:
                    self.selected_index = first
                self._message = ("Reference received. Continue generation preparation." if additions
                                 else "This reference is already in the list")
                if self.failed_snapshot is not None:
                    self._error = _WAIT
                self._actions.release(captured)
            self._select_default()

        def prepared(result, items):
            if revision != self._revision or not self._alive():
                return
            if result.status != "success":
                finished(None, ValueError(result.message))
                return
            def identify():
                if len(items) != len(sources):
                    raise ValueError("The prepared references do not match the frozen selection")
                identified = []
                for source, attachment in zip(sources, items):
                    if attachment.media_kind != "image":
                        raise ValueError("Generation requires a prepared image reference")
                    with Path(attachment.path).open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    identified.append((attachment, _signature((asset_payload_key(source), digest))))
                return tuple(identified)
            self._dispatch(identify, finished)
        try:
            accepted = self._actions.prepare_attachments(captured, prepared, as_images=True)
            if not accepted and self._snapshot is captured:
                finished(None, ValueError("Could not prepare generation references"))
            return bool(accepted)
        except Exception as error:
            finished(None, error)
            return False

    def retry_references(self):
        if self.failed_snapshot is None or self.busy:
            return False
        return self.add_snapshot(self.failed_snapshot)

    def cancel_preparation(self):
        _main_thread()
        if self._operation not in {"materializing", "quoting"}:
            return False
        self._revision += 1
        if self._operation == "materializing":
            # A separate owner keeps the frozen video preview alive while the
            # old materializer closes and drains any in-flight file copy.
            previous = self._actions
            replacement = self._actions_factory(self.app)
            retained = replacement.adopt_snapshot(self.failed_snapshot or self._snapshot)
            previous.close()
            self._actions = replacement
            self.failed_snapshot = retained
            self._snapshot = None
        elif self._item:
            self._item.quote, self._item.phase = None, "draft"
        self._operation, self._error = "", ""
        self._select_default()
        return True

    def remove(self, identifier):
        _main_thread()
        if not self._alive() or self.busy:
            return False
        item = next((item for item in self._items if item.attachment.id == identifier), None)
        if item is None or (item.submitted and item.phase in {"running", "uncertain"}):
            return False
        active = self._item
        self._items.remove(item)
        self.selected_index = self._items.index(active) if active in self._items else min(self.selected_index, len(self._items) - 1)
        self._error = ""
        return True

    def clear(self):
        _main_thread()
        if not self._alive() or self.busy or any(item.submitted and item.phase in {"running", "uncertain"} for item in self._items):
            return False
        self._items.clear()
        self.selected_index = -1
        self._release_failed()
        self._error = ""
        return True

    def new_attempt(self):
        """A separate explicit attempt never erases or restarts its source job."""
        _main_thread()
        item = self._item
        if (not self._alive() or self.busy or item is None or not item.task_id
                or item.task_status not in _TERMINAL or item.phase == "uncertain"):
            return False
        attachment = replace(item.attachment, id=uuid4().hex)
        self._items.append(_Item(attachment, item.key, item.model_key, copy.deepcopy(item.params)))
        self.selected_index = len(self._items) - 1
        self._error = ""
        self._message = "New generation attempt prepared. Review the cost before generating."
        return True

    def _fingerprint(self, item):
        return _signature((self.kind, item.attachment.id, item.attachment.path, item.model_key, item.params))

    def validation_reason(self):
        if self._item is None:
            return "Add a reference before generating"
        if self._item.submitted:
            return _ALREADY_SUBMITTED
        if not self.logged_in:
            return _SIGN_IN
        if self.selected_model is None:
            return "Choose a compatible generation model"
        if self.kind == "VIDEO_GENERATION" and not str(self.params.get("prompt", "")).strip():
            return "Describe the video you want to generate"
        return ""

    def _request(self, item):
        kwargs = copy.deepcopy(item.params)
        kwargs["model_name"] = item.model_key
        kwargs["source_locations"] = merge_source_locations(getattr(item.attachment, "source_locations", ()))
        if self.kind == "MODEL_GENERATION":
            kwargs["image_path"] = item.attachment.path
        else:
            kwargs["reference_images"] = (item.attachment.path,)
        return self._request_type()(**kwargs)

    def _prepare(self, request):
        api = self._api()
        return (api.prepare_model_request if self.kind == "MODEL_GENERATION" else api.prepare_video_request)(request)

    def prepare_quote(self):
        _main_thread()
        if not self._alive() or self.busy or self.catalog_loading:
            return False
        reason = self.validation_reason()
        if reason:
            self._error = reason
            return False
        item, model = self._item, copy.deepcopy(self.selected_model)
        try:
            request = self._request(item)
        except (TypeError, ValueError) as error:
            self._error = str(error)
            return False
        fingerprint = self._fingerprint(item)
        self._revision += 1
        revision = self._revision
        item.quote = None
        self._operation, self._error, item.error = "quoting", "", ""

        def prepared(value, error):
            if revision != self._revision:
                return
            self._operation = ""
            if error is not None:
                item.phase, item.error = "error", str(error)
            elif not _is_quoted_credits(value.estimated_credits):
                item.phase, item.error = "error", "A price is not available yet. Refresh the models and retry."
            elif fingerprint != self._fingerprint(item):
                item.phase, item.error = "error", "The generation settings changed. Prepare a new quote."
            else:
                frozen_request = replace(request, source_locations=merge_source_locations(value.request.source_locations))
                item.quote = GenerationDraftQuote(frozen_request, value, fingerprint, _signature(model),
                                                  value.estimated_credits, value.available_credits)
                item.phase = "quoted"
        self._dispatch(lambda: self._prepare(request), prepared)
        return True

    def submit(self):
        _main_thread()
        item, quote = self._item, self.quote
        if not self._alive() or self.busy or self.catalog_loading or item is None or item.submitted or item.phase != "quoted" or quote is None:
            return False
        if quote.fingerprint != self._fingerprint(item) or quote.model_signature != _signature(self.selected_model):
            self._edited(item)
            self._error = "The generation settings changed. Prepare a new quote."
            return False
        if not self.logged_in:
            self._error = _SIGN_IN
            return False
        if quote.available_credits is not None and quote.available_credits < quote.estimated_credits:
            self._error = "Insufficient credits for this generation"
            return False
        api = self._api()
        # Only concrete facades freeze here: card gateways retain their spend boundary.
        frozen = hasattr(type(api), "freeze_for_submission")
        if frozen:
            try:
                api = api.freeze_for_submission()
                api._check_prepared_scope(quote.prepared.scope)
            except Exception as error:
                self._error = str(error)
                return False
        self._operation, self._error = "submitting", ""
        revision, model_key = self._revision, item.model_key

        def verify():
            current = next((model for model in _catalog(api.list_generation_models(self.kind), self.kind)
                            if self.key_for(model) == model_key), None)
            if _signature(current) != quote.model_signature:
                raise ValueError("The generation model changed. Prepare a new quote.")
            refreshed = (api.prepare_model_request if self.kind == "MODEL_GENERATION" else api.prepare_video_request)(quote.request)
            if refreshed.estimated_credits != quote.estimated_credits:
                raise ValueError("The generation price changed. Prepare a new quote.")
            if refreshed.available_credits is not None and refreshed.available_credits < quote.estimated_credits:
                raise ValueError("Insufficient credits for this generation")
            before = tuple((str(image.path), image.sha256) for image in _images(quote.prepared))
            after = tuple((str(image.path), image.sha256) for image in _images(refreshed))
            if before != after:
                raise ValueError("A generation reference changed. Prepare a new quote.")
            return refreshed

        def verified(value, error):
            if revision != self._revision:
                return
            if error is not None:
                self._operation = ""
                item.quote, item.phase, item.error = None, "error", str(error)
                return
            def dispatch(_context):
                if not self._alive() or revision != self._revision or self._operation != "submitting":
                    return
                if (not frozen and not self.logged_in) or self._fingerprint(item) != quote.fingerprint or _signature(self.selected_model) != quote.model_signature:
                    self._operation = ""
                    item.quote, item.phase, item.error = None, "error", "The generation settings or sign-in changed. Prepare a new quote."
                    return
                if self._submission_check is not None:
                    try:
                        self._submission_check()
                    except Exception as error:
                        self._operation = ""
                        item.quote, item.phase, item.error = None, "error", str(error)
                        return
                item.submitted = True
                item.quote = None
                try:
                    task = (api.submit_prepared_model if self.kind == "MODEL_GENERATION" else api.submit_prepared_video)(value)
                    item.task_id = task.task_id
                    # With the placeholder switch on, a box (3D) or a board (video) where the result will land.
                    request = value.request
                    request_for_task(task.task_id, "model" if self.kind == "MODEL_GENERATION" else "video",
                                     {"prompt": request.__dict__.get("prompt", ""),
                                      "aspect_ratio": request.__dict__.get("aspect_ratio", "")})
                    self._task_update(item, task)
                except Exception:
                    logger.exception("Generation submission could not be confirmed")
                    item.phase = "uncertain"
                    item.error = "Submission could not be confirmed. Check generation history before starting again."
                finally:
                    self._operation = ""
            self.app.schedule_action(dispatch)
        self._dispatch(verify, verified)
        return True

    def _task_update(self, item, snapshot):
        if snapshot.task_id != item.task_id:
            raise ValueError("The generation task identity changed")
        item.task_status = snapshot.status
        item.task_message = snapshot.progress_message
        item.task_progress = getattr(snapshot, "progress", None)
        item.error = snapshot.error_message
        if snapshot.status == "success":
            media_kind = "model" if self.kind == "MODEL_GENERATION" else "video"
            suffixes = _MODEL_SUFFIXES if media_kind == "model" else _VIDEO_SUFFIXES
            item.results = tuple(AssetDragPayload(media_kind, path=path, label=Path(path).stem, source="generation_draft_result",
                task_id=item.task_id, source_locations=result_source_locations(
                    getattr(snapshot, "source_locations", ()) or getattr(item.attachment, "source_locations", ()), item.task_id))
                                 for mime, path in snapshot.outputs
                                 if mime.startswith(media_kind + "/") or Path(path).suffix.lower() in suffixes)
            item.phase = "success" if item.results else "error"
            if not item.results:
                item.error = "Generation finished without a reusable result"
        elif snapshot.status in _TERMINAL:
            item.phase = "error"
            item.error = snapshot.error_message or "Generation did not complete. The reference is kept."
        else:
            item.phase = "running"

    def close(self):
        _main_thread()
        if self._closed:
            return
        self._closed = True
        self._revision += 1
        self._catalog_revision += 1
        self._actions.close()
        self._snapshot = self.failed_snapshot = None
        self._operation = ""
        for item in self._items:
            item.quote = None
