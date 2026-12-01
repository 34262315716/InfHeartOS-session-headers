"""One card, one frozen target and an explicit maximum for a two-stage job.

The normal refinement workbench remains an independently owned draft. Only
this controller chains its own image and model stages, after the user approves
their combined estimate (or explicitly enables a bounded quick-cast policy).
An image-based model estimate is provisional: the actual enhanced reference is
quoted again, and a higher total always requires another authorization.
"""
from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

from ..refinement.service import RefinementService
from ..scene_actions.service import _main_thread
from ..gui.asset_drag_payload import iter_asset_leaves
from .definitions import ACCELERATED_PROMPT, REFINEMENT_CARDS, get_card, payload_compatibility_reason
from .spending import new_policy, valid_limit, ACCOUNT_CHANGED
from .spending import SpendingPolicy
from ...logger import logger

if TYPE_CHECKING:
    from .catalog import CatalogCard
    from .scheduler import CardTask
    from ..scene_actions.models import SelectionSnapshot


_ACTIVE = frozenset({"preparing", "quoting", "image_running", "model_preparing",
                     "model_quoting", "model_running"})
_CHILD_ACTIVE = frozenset({"materializing", "quoting", "submitting", "running"})
_RETRYABLE = frozenset({"error", "cancelled"})
_UNCERTAIN = "Submission could not be confirmed. Check generation history before starting again."


class _GenerationGateway:
    """Recognize the actual spend boundary, including ambiguous Forge errors."""

    def __init__(self, owner, generation=None):
        self.owner = owner
        self.generation = generation
        self.context_bound = False

    def _api(self):
        if self.generation is None:
            from ..generation.service import GenerationService
            self.generation = GenerationService.get_instance()
        return self.generation

    def __getattr__(self, name):
        return getattr(self._api(), name)

    def _submit(self, stage, prepared):
        owner = self.owner
        owner._guard_submission(stage)
        price = prepared.estimated_credits
        # 报价可以是目录下发的小数价格
        if not valid_limit(price) or price != owner._stage_prices.get(stage):
            raise ValueError("The card price changed. Review the new total before continuing.")
        token = (owner._attempt, stage, owner._stage_attempt)
        if token in owner._dispatches:
            raise ValueError("This card stage was already submitted")
        if owner.spent_credits + price > owner.authorized_credits:
            raise ValueError("The card price exceeds the authorized total")
        if owner._scheduler is not None:
            owner._scheduler.commit(owner, price)
        else:
            owner.spending_policy.commit(owner._spending_key, price)
        owner._dispatches.add(token)
        # 小数价格累加会带出浮点误差(0.28 + 0.56), 按 6 位小数收口
        owner.spent_credits = round(owner.spent_credits + price, 6)
        try:
            return getattr(self._api(), "submit_prepared_" + stage)(prepared)
        except Exception:
            # A provider can create a task before the response is lost. Keep
            # the reservation and prohibit retry rather than guessing a refund.
            owner._uncertain = True
            raise

    def submit_prepared_image(self, prepared):
        return self._submit("image", prepared)

    def submit_prepared_model(self, prepared):
        return self._submit("model", prepared)

    def submit_prepared_video(self, prepared):
        return self._submit("video", prepared)


class RefinementCardExecution:
    """Main-thread request/poll controller. Properties are safe cached UI state.

    ``start`` adopts the source via the refinement image service. The caller
    must still release its own snapshot capture. ``ready`` never imports a
    model; ``show_result`` and ``switch_version`` are explicit user actions.
    All costs include conservatively reserved earlier stages in this attempt.
    Cancellation cannot promise a provider refund and never starts a next stage.
    """

    def __init__(self, app, *, refinement=None, refinement_factory=None,
                 generation=None, clock=None, fast_cast=False, credit_limit=0,
                 quote_ttl=120.0, **refinement_kwargs):
        self.app = app
        self._clock = clock or time.monotonic
        self._quote_ttl = max(1.0, float(quote_ttl))
        self._closed = False
        self._cancelled = False
        self._uncertain = False
        self._snapshot = None
        self._scheduler = None
        self.queue_reason = ""
        self._attempt = 0
        self._stage_attempt = 0
        self._dispatches = set()
        self._quote_times = {}
        self._stage_prices = {}
        self._quoted = set()
        self._confirm_stage = "image"
        self._image_complete = False
        self._model_reference_ready = False
        self._model_key = ""
        self.card_id = "preserve_refine"
        self.card_override = None
        self._card_title = self._card_text = ""
        self._card_parameters = {}
        self._card_prompt_bases = {}
        self._card_applied_parameters = {}
        self.phase = "idle"
        self.error = self.message = self.target_label = self.setup_kind = ""
        self.estimated_credits = self.available_credits = None
        self.authorized_credits = self.spent_credits = 0
        self.fast_cast = False
        self.credit_limit = 0
        self.spending_policy = new_policy()
        self._spending_key = "engine:" + str(id(self))
        self._manual_stage = ""
        self._gateway = _GenerationGateway(self, generation or getattr(refinement, "_generation", None))
        factory = refinement_factory or RefinementService
        self.refinement = refinement or factory(app, generation=self._gateway, **refinement_kwargs)
        self.refinement._generation = self._gateway
        self._wire_services()
        self.configure_fast_cast(fast_cast, credit_limit)

    def _wire_services(self):
        for stage in ("image", "model"):
            child = getattr(self.refinement, stage)
            child._generation = self._gateway
            child._submission_check = lambda stage=stage: self._guard_submission(stage)

    def _alive(self):
        return not self._closed and not self.app.is_closed() and not self.app.should_exit()

    @property
    def title(self):
        return self._card_title or get_card(self.card_id).title

    def configure_card(self, card):
        """Retain a validated immutable variant without changing its executor."""
        if card is not None:
            if getattr(card, "kind", "") != "generation" or (getattr(card, "action_id", "") or card.id) != self.card_id:
                raise ValueError("This card variant does not match its base action")
            parameters = dict(getattr(card, "parameters", {}) or {})
            for key, value in parameters.items():
                if (not isinstance(key, str) or any(part in key.lower() for part in
                        ("prompt", "path", "reference", "image", "source", "token", "secret", "password", "key", "url", "model"))
                        or type(value) not in {str, int, float, bool} or (type(value) is float and not math.isfinite(value))):
                    raise ValueError("This card contains an unsafe generation parameter")
            if self.card_id in {"freeze_frame", "summon_model"} and str(getattr(card, "text", "") or "").strip():
                raise ValueError("This action does not accept extra instructions")
            self._card_parameters = parameters
        else:
            self._card_parameters = {}
        self.card_override = card
        self._card_title = str(getattr(card, "title", "") or "")
        self._card_text = str(getattr(card, "text", "") or "").strip()
        self._card_prompt_bases.clear()
        self._card_applied_parameters.clear()

    def _apply_card_parameters(self, stage):
        child = getattr(self.refinement, stage)
        parameters = self._card_parameters
        schema = {item.get("name"): item for item in (child.selected_model or {}).get("parameters", ())}
        writable = {"resolution", "aspect_ratio"} if stage == "image" else set(child.params)
        values = {}
        applied = set()
        for key, value in parameters.items():
            if key not in schema or key not in writable:
                continue
            definition = schema[key]
            options = definition.get("options") or ()
            if options and value not in options:
                raise ValueError("A card parameter is not supported by the selected model")
            expected = definition.get("type", "")
            if (expected in {"integer", "int"} and type(value) is not int or
                    expected in {"float", "number"} and type(value) not in {int, float} or
                    expected in {"boolean", "bool"} and type(value) is not bool):
                raise ValueError("A card parameter has the wrong value type")
            if type(value) in {int, float}:
                if definition.get("min") is not None and value < definition["min"] or definition.get("max") is not None and value > definition["max"]:
                    raise ValueError("A card parameter is outside the model limits")
            values[key] = value
            applied.add(key)
        self._card_applied_parameters[stage] = applied
        extra = self._card_text
        if extra and not self.is_refinement and stage in {"image", "video"}:
            base = getattr(child, "prompt", "") if stage == "image" else child.params.get("prompt", "")
            frozen = self._card_prompt_bases.setdefault(stage, base)
            values["prompt"] = frozen + ("\n\n" if frozen else "") + extra
        if values:
            child.update(**values)

    def _validate_card_parameters(self):
        applied = set().union(*self._card_applied_parameters.values())
        if set(self._card_parameters) - applied:
            raise ValueError("The selected models do not support every saved card parameter")

    @property
    def result_kind(self):
        return get_card(self.card_id).output_kind

    @property
    def is_refinement(self):
        return True

    @property
    def attachments(self):
        return self.refinement.attachments

    @property
    def busy(self):
        return bool(self.phase in _ACTIVE or self.refinement.busy)

    @property
    def needs_confirmation(self):
        return self.phase == "confirm"

    @property
    def next_charge_credits(self):
        return self._stage_prices.get(getattr(self, "stage", self._confirm_stage))

    @property
    def can_confirm(self):
        """Cached affordability for UI; earlier reserved fees are not due again.

        Expired quotes remain clickable: ``confirm`` refreshes them and asks
        again. Target/login validation still runs at the execution boundary.
        """
        if not self._alive() or self.phase != "confirm" or self._cancelled or self._uncertain:
            return False
        if self.estimated_credits is None:
            return False
        outstanding = max(0, self.estimated_credits - self.spent_credits)
        enough = self.available_credits is None or self.available_credits >= outstanding
        return enough and (self._scheduler is None or self._scheduler.can_afford(self, outstanding))

    @property
    def can_retry(self):
        return self._alive() and self.phase in _RETRYABLE and not self.busy and not self._uncertain

    @property
    def results(self):
        return tuple(self.refinement.model.results)

    @property
    def progress(self):
        if self.phase in {"ready", "preview"}:
            return 1.0
        if self.phase in {"image_running", "model_running"}:
            child = self.refinement.image if self.phase == "image_running" else self.refinement.model
            value = getattr(child, "task_progress", None)
            if isinstance(value, (float, int)):
                value = value / 100 if value > 1 else value
                return (0.08 if self.phase == "image_running" else 0.48) + max(0.0, min(1.0, value)) * 0.44
        return None

    def configure_fast_cast(self, enabled, limit):
        _main_thread()
        try:
            valid_limit = type(limit) in {int, float} and math.isfinite(limit) and limit >= 0
        except OverflowError:
            valid_limit = False
        if type(enabled) is not bool or not valid_limit or self._attempt:
            return False
        self.fast_cast, self.credit_limit = enabled, limit
        self.spending_policy = new_policy("authorized" if enabled else "safe", limit)
        return True

    def bind_spending_policy(self, policy):
        if self._attempt:
            raise ValueError("A running card keeps its original spending policy")
        self.spending_policy = policy
        self.fast_cast = policy.mode != "safe"
        self.credit_limit = policy.limit or 0

    def freeze_submission_context(self) -> bool:
        if self._gateway.context_bound:
            return True
        api = self._gateway._api()
        # Offline injected generators may have no account or routing state.
        if not hasattr(api, "freeze_for_submission"):
            return False
        self._gateway.generation = api.freeze_for_submission()
        self._gateway.context_bound = True
        for child in (self.refinement.image, self.refinement.model):
            child._login_check = lambda: True
        self.refinement._login_check = lambda: True
        return True

    def _spending_account(self):
        if self._scheduler is not None:
            task = self._scheduler.task_for(self)
            if task is not None and task.context_bound:
                return task.account_key
            return self._scheduler.account_key()
        return self.spending_policy.account_key

    def reservation_amount(self, stage):
        if self.spending_policy.mode == "authorized" and self._manual_stage != stage:
            return max(0, (self.estimated_credits or 0) - self.spent_credits)
        return self._stage_prices.get(stage, 0)

    def reserve_spending(self, stage):
        return self.spending_policy.reserve(self._spending_key, self.reservation_amount(stage),
            account_key=self._spending_account(), explicit=self._manual_stage == stage)

    def release_spending(self):
        self.spending_policy.release(self._spending_key)

    def _offer_automatic_stage(self, stage):
        self._manual_stage = ""
        amount = (max(0, (self.estimated_credits or 0) - self.spent_credits)
                  if self.spending_policy.mode == "authorized" else self._stage_prices.get(stage))
        allowed, reason = self.spending_policy.automatic(account_key=self._spending_account(),
                                                        amount=amount, key=self._spending_key)
        if not allowed:
            self.release_spending()
            if self.spending_policy.mode != "safe":
                self.error = reason
            return False
        self.authorized_credits = self.spent_credits + self._stage_prices[stage]
        return self._submit(stage)

    def _authorize_stage(self, stage):
        # A manual click covers exactly the next charge, including an explicit
        # over-budget charge. It never increases the shared authorization.
        self._manual_stage = stage
        self.authorized_credits = self.spent_credits + self._stage_prices[stage]
        return self._submit(stage)

    def _fail(self, error, *, uncertain=False):
        self.release_spending()
        self.phase = "uncertain" if uncertain else "error"
        self.error = str(error or "The card could not complete this step")
        self.message = ""
        return False

    def _validate_target(self):
        self.refinement._validate_spend()

    def _guard_submission(self, stage):
        _main_thread()
        if not self._alive() or self._cancelled:
            raise ValueError("Card execution was cancelled")
        if self._uncertain:
            raise ValueError(_UNCERTAIN)
        if self.phase != stage + "_running":
            raise ValueError("This card stage is not authorized to run")
        if not self.refinement.logged_in:
            raise ValueError("Sign in to use this card. Your reference is kept.")
        self._validate_target()
        if self._scheduler is not None:
            self._scheduler.validate_dispatch(self)

    def start(self, snapshot, card_id="preserve_refine"):
        _main_thread()
        if not self._alive() or self.busy or self._uncertain:
            return False
        if card_id not in REFINEMENT_CARDS:
            return self._fail("Unknown action card")
        leaves = tuple(iter_asset_leaves(snapshot.payload))
        if len(leaves) != 1 or any(item.media_kind != "model" for item in leaves):
            return self._fail("Choose one model or model hierarchy for this card")
        self._cancelled = False
        self.card_id = card_id
        self._attempt += 1
        self._stage_attempt = 0
        self._dispatches.clear()
        self._quote_times.clear()
        self._stage_prices.clear()
        self._quoted.clear()
        self._image_complete = False
        self._model_reference_ready = False
        self._model_key = ""
        self.authorized_credits = self.spent_credits = 0
        self.estimated_credits = self.available_credits = None
        self.error = self.setup_kind = ""
        if not self.refinement.open_snapshot(snapshot, new_attempt=True):
            return self._fail(self.refinement.error)
        self._snapshot = snapshot
        self._wire_services()
        self.refinement.update(mode="preserve", prompt="", reference_route="enhance")
        target = self.refinement.target or {}
        self.target_label = str(target.get("label") or target.get("name") or snapshot.payload.label)
        self.phase, self.message = "preparing", "Preparing an isolated model reference"
        return True

    def _preferred_available(self, stage):
        child = getattr(self.refinement, stage)
        preferred = str(getattr(child, "preferred_model", "") or "")
        chosen = next((model for model in child.models if preferred in {
            str(model.get("model_key") or ""), str(model.get("model_name") or "")}), None) if preferred else None
        if preferred and chosen is None:
            self.setup_kind = "preferred_" + stage
            return self._fail("The preferred generation model is unavailable. Update your preferred model in Settings.")
        if chosen is not None and child.model_key != child.key_for(chosen):
            if not child.select_model(child.key_for(chosen)):
                return self._fail(child.error or "The preferred generation model is unavailable. Update your preferred model in Settings.")
        if child.selected_model is None:
            self.setup_kind = "preferred_" + stage
            return self._fail(child.error or "No compatible generation model is available")
        return True

    def _quote(self, stage):
        child = getattr(self.refinement, stage)
        if child.catalog_loading or child.phase in _CHILD_ACTIVE:
            return None
        if stage not in self._quoted:
            if not self._preferred_available(stage):
                return False
            self._apply_card_parameters(stage)
            if not self.refinement.prepare_quote(stage):
                return self._fail(self.refinement.error or child.error)
            self._quoted.add(stage)
            return None
        if child.phase == "error":
            return self._fail(child.error)
        if child.phase != "quoted" or child.quote is None:
            return None
        price = child.quote.estimated_credits
        if not valid_limit(price):
            return self._fail("A price is not available yet. Refresh the models and retry.")
        if stage not in self._quote_times:
            self._quote_times[stage] = self._clock()
        self._stage_prices[stage] = price
        return True

    def _offer_confirmation(self, stage):
        self._validate_card_parameters()
        quotes = (self.refinement.image.quote, self.refinement.model.quote) if stage == "image" else (self.refinement.model.quote,)
        self.estimated_credits = round(self.spent_credits + sum(quote.estimated_credits for quote in quotes), 6)
        available = [quote.available_credits for quote in quotes if quote.available_credits is not None]
        self.available_credits = min(available) if available else None
        if self._scheduler is not None:
            self._scheduler.observe_quote(self, self.available_credits)
        self._confirm_stage = stage
        self.phase, self.error = "confirm", ""
        self.message = ("Review the total cost for the reference image and refined model" if stage == "image"
                        else "The refined reference changed the cost. Review the new total.")
        outstanding = self.estimated_credits - self.spent_credits
        if not self.can_confirm:
            self.error = "Insufficient credits for this card"
            return
        self._offer_automatic_stage(stage)

    def _fresh(self, stage):
        return stage in self._quote_times and self._clock() - self._quote_times[stage] < self._quote_ttl

    def _restart_quotes(self, stages):
        self._manual_stage = ""
        self.release_spending()
        for stage in stages:
            self._quoted.discard(stage)
            self._quote_times.pop(stage, None)
        self.phase = "quoting" if "image" in stages else "model_quoting"
        self.error = ""
        self.message = "Refreshing the card cost"

    def confirm(self):
        _main_thread()
        if not self._alive() or self.phase != "confirm" or self._cancelled or self._uncertain:
            return False
        stage = self._confirm_stage
        required = ("image", "model") if stage == "image" else ("model",)
        if not all(self._fresh(name) for name in required):
            self._restart_quotes(required)
            return False
        if not self.can_confirm:
            self.error = "Insufficient credits for this card"
            return False
        return self._authorize_stage(stage)

    def _submit(self, stage):
        if self._scheduler is not None:
            return self._scheduler.request_stage(self, stage)
        reserved, reason = self.reserve_spending(stage)
        if not reserved:
            self.phase, self.error = "confirm", reason
            return False
        return self._submit_now(stage)

    def _submit_now(self, stage):
        try:
            self._validate_target()
            if not self.refinement.logged_in:
                self.setup_kind = "login"
                return self._fail("Sign in to use this card. Your reference is kept.")
            self.phase, self.error = stage + "_running", ""
            self.message = "Generating the refined reference" if stage == "image" else "Generating the refined model"
            self._stage_attempt += 1
            if not self.refinement.submit(stage):
                return self._fail(self.refinement.error or getattr(self.refinement, stage).error)
            return True
        except Exception as exc:
            return self._fail(exc)

    def poll(self):
        _main_thread()
        if not self._alive():
            return
        self.refinement.poll()
        if self._uncertain or self.refinement.model.phase == "uncertain":
            self._uncertain = True
            self._fail(_UNCERTAIN, uncertain=True)
            return
        if self._cancelled or self.phase not in _ACTIVE:
            return
        try:
            image, model = self.refinement.image, self.refinement.model
            if self.phase == "preparing":
                if image.phase == "error":
                    self._fail(image.error)
                elif not image.busy and self.refinement.attachments:
                    evolving = self.card_id == "accelerated_evolution"
                    extra = self._card_text
                    instruction = ACCELERATED_PROMPT if evolving else ""
                    if extra:
                        instruction += ("\n\n" if instruction else "") + extra
                    self.refinement.update(mode="creative" if evolving else "preserve",
                                           prompt=instruction, reference_route="enhance")
                    if not self.refinement.logged_in:
                        self.setup_kind = "login"
                        self._fail("Sign in to use this card. Your reference is kept.")
                    elif self.refinement.begin_image() and self.refinement.begin_model():
                        self._wire_services()
                        self.phase, self.message = "quoting", "Checking the total card cost"
                    else:
                        self._fail(self.refinement.error)
            elif self.phase == "quoting":
                image_ready = self._quote("image")
                if image_ready is False:
                    return
                model_ready = self._quote("model")
                if image_ready and model_ready:
                    self._model_key = model.model_key
                    self._offer_confirmation("image")
            elif self.phase == "image_running":
                if image.phase == "error":
                    self._fail(image.error)
                elif image.phase == "success":
                    self._image_complete = True
                    if not self.refinement.use_refined_image():
                        self._fail(self.refinement.error)
                        return
                    self._model_reference_ready = True
                    self._wire_services()
                    # The preferred model can change elsewhere while the
                    # image runs. This already authorized attempt keeps its model.
                    self.refinement.model.preferred_model = self._model_key
                    self._quoted.discard("model")
                    self._quote_times.pop("model", None)
                    self.phase, self.message = "model_preparing", "Preparing the refined model reference"
            elif self.phase == "model_preparing":
                if model.phase == "error":
                    self._fail(model.error)
                elif not model.busy and not model.catalog_loading:
                    if self._model_key and model.model_key != self._model_key:
                        if not model.select_model(self._model_key):
                            self._fail("The preferred generation model is unavailable. Update your preferred model in Settings.")
                            return
                    self.phase, self.message = "model_quoting", "Checking the refined model cost"
            elif self.phase == "model_quoting":
                if self._quote("model"):
                    self._offer_confirmation("model")
            elif self.phase == "model_running":
                if model.phase == "error":
                    self._fail(model.error)
                elif model.phase == "success":
                    self.phase, self.error = "ready", ""
                    self.message = "Refined model ready. Preview it before adopting the new version."
        except Exception as exc:
            logger.exception("Card execution step failed")
            self._fail(exc)

    def cancel(self):
        _main_thread()
        if not self._alive() or self.phase in {"idle", "ready", "preview", "uncertain"}:
            return False
        self._cancelled = True
        self.release_spending()
        self.authorized_credits = 0
        self.refinement.cancel()
        self.phase, self.error = "cancelled", ""
        self.message = "Card cancelled. Submitted tasks remain in generation history."
        return True

    def retry(self):
        _main_thread()
        if not self.can_retry:
            return False
        try:
            self._validate_target()
            self._cancelled = False
            self.authorized_credits = 0
            previous_setup = self.setup_kind
            self.error = self.setup_kind = ""
            if self.refinement.image.phase == "success" and self.refinement.image.results:
                self._image_complete = True
            if self._image_complete:
                if not self._model_reference_ready:
                    if not self.refinement.use_refined_image():
                        return self._fail(self.refinement.error)
                    self._model_reference_ready = True
                    self._wire_services()
                    self.refinement.model.preferred_model = self._model_key
                    self._restart_quotes(("model",))
                    self.phase = "model_preparing"
                    return True
                model = self.refinement.model
                if getattr(model, "task_id", "") and not model.new_attempt():
                    return self._fail("The previous task is still active. Check generation history.")
                model.refresh_models()
                self._restart_quotes(("model",))
            elif self.refinement.attachments:
                if previous_setup in {"preferred_image", "preferred_model"}:
                    stage = previous_setup.removeprefix("preferred_")
                    getattr(self.refinement, stage).preferred_model = self.refinement._preferred_for(stage)
                self.refinement.image.refresh_models()
                self.refinement.model.refresh_models()
                self._restart_quotes(("image", "model"))
                # A guest or failed local model preparation may not yet have
                # the provisional model reference at all.
                if not self.refinement.model.attachments:
                    self.phase = "preparing"
            else:
                if not self.refinement.image.retry_references():
                    return self._fail(self.refinement.image.error or "The source reference is unavailable")
                self.phase = "preparing"
            return True
        except Exception as exc:
            return self._fail(exc)

    def show_result(self):
        _main_thread()
        if not self._alive() or self.phase not in {"ready", "preview"}:
            return False
        if self.refinement.version_id:
            return self.switch_version("preview")
        if not self.refinement.stage_result():
            self.error = self.refinement.error
            return False
        self.phase, self.error = "preview", ""
        self.message = self.refinement.message
        return True

    def has_retained_version(self, obj):
        """Read persisted identity on selection/undo changes, never per draw."""
        _main_thread()
        if not self._alive():
            return False
        try:
            return bool(self.refinement._versions().record_for_object(obj))
        except (ReferenceError, RuntimeError, ValueError, TypeError):
            return False

    def restore(self, snapshot):
        """Open a saved comparison without casting, importing or changing mode.

        Preflight the record before calling the shared workbench: otherwise an
        unmatched ``open_snapshot`` would begin materializing a new reference.
        Saved versions use their persisted identity, not the previous in-flight
        file-session token. Normal ``start`` remains an explicit fresh cast.
        """
        _main_thread()
        if not self._alive() or self.busy or self._uncertain:
            return False
        try:
            objects = self.refinement._resolve_objects(snapshot)
            if len(objects) != 1 or not self.has_retained_version(objects[0]):
                self.error = "No saved refinement version is available for this model"
                return False
            if not self.refinement.open_snapshot(snapshot, new_attempt=False):
                self.error = self.refinement.error
                return False
            if self.refinement.stage != "result" or not self.refinement.version_id:
                self.error = "No saved refinement version is available for this model"
                return False
            self._wire_services()
            self._snapshot = snapshot
            self._cancelled = False
            self._image_complete = False
            self._model_reference_ready = False
            self._quote_times.clear()
            self._stage_prices.clear()
            self._quoted.clear()
            self.authorized_credits = self.spent_credits = 0
            self.estimated_credits = self.available_credits = None
            target = self.refinement.target or {}
            self.target_label = str(target.get("label") or target.get("name") or snapshot.payload.label)
            self.phase, self.error, self.setup_kind = "preview", "", ""
            self.message = "Saved refinement versions restored"
            return True
        except Exception as error:
            self.error = str(error)
            return False

    def switch_version(self, mode):
        _main_thread()
        if not self._alive() or not self.refinement.version_id:
            return False
        accepted = self.refinement.switch_version(mode)
        self.error, self.message = self.refinement.error, self.refinement.message
        return accepted

    def close(self):
        _main_thread()
        if self._closed:
            return
        self._cancelled, self._closed = True, True
        self.release_spending()
        self.authorized_credits = 0
        self.refinement.close()


class CardService:
    """Independent casts plus a selected-task facade for existing detail widgets."""

    def __init__(self, app, *, max_concurrent=2, account_key=None, **kwargs):
        from .scheduler import CardScheduler
        self.app = app
        self._scheduler = CardScheduler(app, max_concurrent=max_concurrent, account_key=account_key)
        self._closed = False
        self.selected_task_id = self.last_started_task_id = self.last_start_error = ""
        self._kwargs = dict(kwargs)
        self._fast_cast = kwargs.get("fast_cast", False)
        self._credit_limit = kwargs.get("credit_limit", 0)
        # Persisted legacy switches are presentation only; construction always
        # starts a fresh safe session, regardless of old quick-cast settings.
        self._spending_policy = new_policy(account_key=self._scheduler.account_key())
        self._authorization_ledgers = {}
        self._engine = RefinementCardExecution(app, **{
            key: value for key, value in kwargs.items() if key not in {"source_validator", "place_handler", "view_handler"}})
        injected = self._kwargs.pop("refinement", None)
        if injected is not None:
            for key, attr in (("generation", "_generation"), ("actions_factory", "_actions_factory"),
                              ("login_check", "_login_check"), ("versions", "_versions_api"),
                              ("scene_api", "_scene_api"), ("runtime", "_runtime_api"), ("config", "_config")):
                value = getattr(injected, attr, None)
                if key == "generation" and isinstance(value, _GenerationGateway):
                    value = value.generation
                if key not in self._kwargs and value is not None:
                    self._kwargs[key] = value

    def __getattr__(self, name):
        # UI state remains cached in the current execution, including legacy
        # refinement access used by activity and saved-version controls.
        return getattr(self._engine, name)

    @property
    def tasks(self):
        return tuple(self._scheduler.tasks)

    @property
    def task_snapshots(self):
        return tuple(task.snapshot() for task in self.tasks)

    @property
    def running_count(self):
        return self._scheduler.running_count

    @property
    def reserved_credits(self):
        return self._scheduler.reserved_credits

    def get_task(self, task_id=None):
        identifier = self.selected_task_id if task_id is None else task_id
        return next((task for task in self.tasks if task.id == identifier), None)

    def select_task(self, task_id):
        task = self.get_task(task_id)
        if self._closed or task is None:
            return False
        self.selected_task_id, self._engine = task.id, task.engine
        return True

    def _new_engine(self, card_id):
        kwargs = dict(self._kwargs, fast_cast=self._fast_cast, credit_limit=self._credit_limit)
        if card_id in REFINEMENT_CARDS:
            return RefinementCardExecution(self.app, **{key: value for key, value in kwargs.items()
                if key not in {"source_validator", "place_handler", "view_handler"}})
        from .single import SingleCardExecution
        return SingleCardExecution(self.app, card_id, **kwargs)

    def start(self, snapshot, card_id="preserve_refine", *, card_override=None, spending_policy=None):
        _main_thread()
        self.last_start_error = ""
        if self._closed or not self._engine._alive():
            self.last_start_error = "InfHeartOS is unavailable"
            return False
        card = get_card(card_id)
        if card is None:
            self.last_start_error = "Unknown action card"
            return False
        reason = payload_compatibility_reason(snapshot.payload, card_id)
        if reason:
            self.last_start_error = reason
            return False
        bootstrap = not self.tasks and self._engine.is_refinement and self._engine.phase == "idle"
        engine = self._engine if bootstrap and card_id in REFINEMENT_CARDS else self._new_engine(card_id)
        owner = None
        retained = None
        try:
            engine.card_id = card_id
            engine.configure_card(card_override)
            engine.bind_spending_policy(spending_policy or self.capture_spending_policy())
            owner = engine.refinement.image._actions_factory(self.app)
            retained = owner.adopt_snapshot(snapshot)
            if not engine.start(snapshot, card_id):
                self.last_start_error = engine.error or "Could not prepare this card task"
                if owner is not None:
                    owner.release(retained)
                    owner.close()
                if engine is not self._engine:
                    engine.close()
                return False
            previous = self._engine
            task = self._scheduler.add(engine, snapshot, snapshot_owner=owner, retained_snapshot=retained)
            self._engine = engine
            self.selected_task_id = self.last_started_task_id = task.id
            if previous is not engine and self._scheduler.task_for(previous) is None:
                previous.close()
            return True
        except Exception as error:
            self.last_start_error = str(error)
            if owner is not None:
                if retained is not None:
                    owner.release(retained)
                owner.close()
            if engine is not self._engine:
                engine.close()
            return False

    def start_batch(self, snapshots: tuple[SelectionSnapshot, ...], card_id: str, *,
                    card_override: CatalogCard | None = None,
                    spending_policy: SpendingPolicy | None = None) -> tuple[CardTask, ...]:
        """Accept a prevalidated batch atomically before the next scheduler poll.

        Preparation can fail synchronously on a later member. Earlier members
        then lose their scheduler ownership without ever reaching a paid stage.
        Existing unrelated tasks, selection and authorizations stay intact.
        """
        _main_thread()
        if not snapshots or len(snapshots) > 256:
            self.last_start_error = "At most 256 assets can be dragged together"
            return ()
        previous_id = self.selected_task_id
        accepted: list[CardTask] = []
        for snapshot in snapshots:
            try:
                started = self.start(snapshot, card_id, card_override=card_override, spending_policy=spending_policy)
            except Exception as error:
                # Engine construction occurs before start() owns its cleanup.
                # It must still roll back every earlier task in this batch.
                logger.exception("Card batch preparation failed")
                self.last_start_error = str(error)
                started = False
            if not started:
                error = self.last_start_error
                for task in reversed(accepted):
                    self._scheduler.discard_unstarted(task)
                if accepted:
                    previous = self.get_task(previous_id)
                    self._engine = previous.engine if previous is not None else self._new_engine("preserve_refine")
                    self.selected_task_id = previous.id if previous is not None else ""
                    self.last_started_task_id = self.selected_task_id
                self.last_start_error = error
                return ()
            accepted.append(self.get_task(self.selected_task_id))
        return tuple(accepted)

    def configure_fast_cast(self, enabled, limit):
        """Legacy explicit setter; callers must not invoke it from config polling."""
        if type(enabled) is not bool or not valid_limit(limit):
            return False
        self._fast_cast, self._credit_limit = enabled, limit
        return self.configure_spending("authorized" if enabled else "safe", limit)

    def _sync_spending_account(self):
        key = self._scheduler.account_key()
        if self._spending_policy.account_key != key:
            self._spending_policy = new_policy(account_key=key)
        return key

    def configure_spending(self, mode, limit=0, *, renew=False):
        _main_thread()
        if self._closed or mode not in {"safe", "authorized", "unlimited"} or not valid_limit(limit):
            return False
        account = self._sync_spending_account()
        current = self._spending_policy
        if not renew and current.mode == mode and (mode != "authorized" or current.limit == float(limit)):
            return True
        ledger = None if renew else self._authorization_ledgers.get(account)
        policy = new_policy(mode, limit, account_key=account, ledger=ledger)
        if mode == "authorized":
            self._authorization_ledgers[account] = policy.ledger
        self._spending_policy = policy
        self._fast_cast, self._credit_limit = mode != "safe", limit
        return True

    def capture_spending_policy(self):
        self._sync_spending_account()
        return self._spending_policy

    def spending_account_key(self):
        return self._scheduler.account_key()

    def spending_status(self):
        self._sync_spending_account()
        return self._spending_policy.status(self._scheduler.account_key())

    def poll(self):
        _main_thread()
        if not self._closed:
            self._sync_spending_account()
            self._scheduler.poll()
            for task in self.tasks:
                if task.pending_result:
                    spaces = getattr(self.app, "spaces", None)
                    scene_id = (task.engine.refinement.target or {}).get("scene_id")
                    if spaces is None or spaces.current_id == scene_id:
                        action, args = task.pending_result
                        task.pending_result = ()
                        self._version_action(task, action, *args)
                    elif not getattr(spaces, "_queue", ()):
                        task.pending_result = ()
                        task.engine.error = "The source space could not be entered. Try the result again."

    def confirm(self, task_id=None):
        task = self.get_task(task_id)
        return bool(task is not None and task.engine.confirm())

    def cancel(self, task_id=None):
        task = self.get_task(task_id)
        return bool(task is not None and self._scheduler.cancel(task))

    def retry(self, task_id=None):
        task = self.get_task(task_id)
        return bool(task is not None and self._scheduler.retry(task))

    def show_result(self, index=0, *, task_id=None):
        task = self.get_task(task_id)
        if task is None:
            return False
        return self._version_action(task, "show_result") if task.engine.is_refinement else task.engine.show_result(index)

    def switch_version(self, mode, *, task_id=None):
        task = self.get_task(task_id)
        return bool(task is not None and task.engine.is_refinement and self._version_action(task, "switch_version", mode))

    def _version_action(self, task, action, *args):
        if self._closed or task.pending_result:
            return False
        engine = task.engine
        try:
            # Existing version transactions resolve UUIDs and atomically hide
            # overlapping candidates. Navigation must happen before applying
            # so the selected candidate belongs to the source ViewLayer too.
            target = engine.refinement.target or {}
            spaces = getattr(self.app, "spaces", None)
            scene_id = target.get("scene_id")
            if scene_id and spaces is not None and spaces.current_id != scene_id:
                if not spaces.request_enter(scene_id):
                    engine.error = "The source space could not be entered. Try the result again."
                    return False
                task.pending_result = (action, args)
                engine.message = "Entering the source space to compare this result"
                return True
            accepted = getattr(engine, action)(*args)
            if accepted and (action == "show_result" or args and args[0] in {"preview", "apply"}):
                for other in self.tasks:
                    if other is not task and task.target_keys & other.target_keys and other.engine.refinement.version_id:
                        other.engine.refinement.version_mode = "original"
            return accepted
        except Exception as error:
            engine.error = str(error)
            return False

    def has_retained_version(self, obj):
        return self._engine.has_retained_version(obj)

    def restore(self, snapshot):
        _main_thread()
        if self._closed or not self._engine._alive():
            return False
        try:
            objects = self._engine.refinement._resolve_objects(snapshot)
            record = self._engine.refinement._versions().record_for_object(objects[0]) if len(objects) == 1 else None
            if record is not None:
                existing = next((task for task in self.tasks if task.engine.is_refinement and
                    task.engine.refinement.version_id == record["id"]), None)
                if existing is not None:
                    return self.select_task(existing.id)
        except Exception as error:
            self.last_start_error = str(error)
            return False
        bootstrap = not self.tasks and self._engine.is_refinement and self._engine.phase == "idle"
        engine = self._engine if bootstrap else self._new_engine("preserve_refine")
        if not engine.restore(snapshot):
            self.last_start_error = engine.error
            if not bootstrap:
                engine.close()
            return False
        previous = self._engine
        task = self._scheduler.add(engine, snapshot)
        self.selected_task_id, self._engine = task.id, engine
        if previous is not engine and self._scheduler.task_for(previous) is None:
            previous.close()
        return True

    def place_result(self, index=0, *, task_id=None):
        task = self.get_task(task_id)
        if task is None:
            return False
        return self._version_action(task, "show_result") if task.engine.is_refinement else task.engine.place_result(index)

    def close(self):
        _main_thread()
        if self._closed:
            return
        self._closed = True
        self._scheduler.close()
        self._engine.close()

    @property
    def can_place_result(self):
        return (self._engine._alive() and self._engine.phase == "ready" if self._engine.is_refinement
                else self._engine.can_place_result)
