"""One-stage paid cards and local video-frame capture, with independent inputs."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from .definitions import SUBTLE_MOTION_PROMPT, get_card, payload_compatibility_reason
from .service import RefinementCardExecution, _UNCERTAIN
from .spending import valid_limit
from ..gui.asset_drag_payload import AssetDragPayload, iter_asset_leaves
from ..scene_actions.generation_draft import GenerationDraftService
from ..scene_actions.service import _main_thread


class SingleCardExecution(RefinementCardExecution):
    """Reuse the proven quote/spend guards without creating refinement targets.

    A model used for an image replica is captured from its frozen view, so it
    does not inherit the restrictions on replacing a static editable model.
    """

    def __init__(self, app, card_id, **kwargs):
        self._source_validator = kwargs.pop("source_validator", None)
        self._place_handler = kwargs.pop("place_handler", None)
        self._view_handler = kwargs.pop("view_handler", None)
        self._placing = False
        self._placed = False
        self._local_results = ()
        super().__init__(app, **kwargs)
        self.card_id = card_id
        self.stage = {"freeze_frame": "image", "replicate": "image", "reference_fusion": "image", "summon_model": "model", "subtle_motion": "video"}[card_id]
        if self.stage == "video":
            child_kwargs = dict(generation=self._gateway, preferred_model=self.refinement._preferred_for("video"),
                                login_check=self.refinement._login_check,
                                submission_check=lambda: self._guard_submission("video"))
            if self.refinement._actions_factory is not None:
                child_kwargs["actions_factory"] = self.refinement._actions_factory
            self.refinement.video = GenerationDraftService(app, "VIDEO_GENERATION", **child_kwargs)
        self.child = getattr(self.refinement, self.stage)
        self.child._submission_check = lambda: self._guard_submission(self.stage)

    @property
    def is_refinement(self):
        return False

    @property
    def attachments(self):
        return self.child.attachments

    @property
    def results(self):
        return self._local_results if self.card_id == "freeze_frame" else tuple(self.child.results)

    @property
    def busy(self):
        return bool(self._placing or self.child.busy or self.child.phase in {"submitting", "running", "uncertain"}
                    or self.phase in {"preparing", "quoting", "image_running", "model_running", "video_running"})

    @property
    def progress(self):
        if self.phase in {"ready", "preview"}:
            return 1.0
        value = getattr(self.child, "task_progress", None)
        return max(0.0, min(1.0, value / 100 if value > 1 else value)) if isinstance(value, (int, float)) else None

    @property
    def can_place_result(self):
        return self._alive() and self.phase in {"ready", "preview"} and bool(self.results) and not self._placing and not self._placed

    def _validate_target(self):
        if self._snapshot is None:
            raise ValueError("The source reference is unavailable")
        if self._source_validator is not None:
            self._source_validator(self._snapshot)
        else:
            self.child._actions.validate_snapshot_source(self._snapshot)

    def _guard_submission(self, stage):
        _main_thread()
        if not self._alive() or self._cancelled:
            raise ValueError("Card execution was cancelled")
        if self._uncertain:
            raise ValueError(_UNCERTAIN)
        if stage != self.stage or self.phase != stage + "_running":
            raise ValueError("This card stage is not authorized to run")
        if not self.child.logged_in:
            raise ValueError("Sign in to use this card. Your reference is kept.")
        self._validate_target()
        if self._scheduler is not None:
            self._scheduler.validate_dispatch(self)

    def start(self, snapshot, card_id=None):
        _main_thread()
        if not self._alive() or self.busy or self._uncertain:
            return False
        if card_id is not None and card_id != self.card_id:
            return self._fail("Unknown action card")
        card = get_card(self.card_id)
        reason = payload_compatibility_reason(snapshot.payload, self.card_id)
        if reason:
            return self._fail(reason)
        if snapshot.issue:
            return self._fail(snapshot.issue)
        self._snapshot = snapshot
        self.target_label = snapshot.payload.label or snapshot.payload.scene_object
        self._attempt += 1
        if self.stage == "image":
            self.child.update(mode="fusion" if self.card_id == "reference_fusion" else "replicate", prompt="")
        if not self.child.add_snapshot(snapshot):
            return self._fail(self.child.error)
        self.phase, self.message = "preparing", "Preparing the card reference"
        self.error = self.setup_kind = ""
        return True

    def _start_quote(self):
        if self.child.catalog_loading or self.child.busy:
            return
        if not self._preferred_available(self.stage):
            return
        self._validate_target()
        self._apply_card_parameters(self.stage)
        self._validate_card_parameters()
        if not self.child.prepare_quote():
            self._fail(self.child.error)
            return
        self._quoted.add(self.stage)

    def _offer_single_quote(self):
        quote = self.child.quote
        if quote is None:
            return
        if not valid_limit(quote.estimated_credits):
            self._fail("A price is not available yet. Refresh the models and retry.")
            return
        self._quote_times[self.stage] = self._clock()
        self._stage_prices[self.stage] = quote.estimated_credits
        self.estimated_credits = round(self.spent_credits + quote.estimated_credits, 6)
        self.available_credits = quote.available_credits
        if self._scheduler is not None:
            self._scheduler.observe_quote(self, self.available_credits)
        self.phase, self.error = "confirm", ""
        self.message = "Review the card cost before generating"
        if not self.can_confirm:
            self.error = "Insufficient credits for this card"
        else:
            self._offer_automatic_stage(self.stage)

    def confirm(self):
        _main_thread()
        if not self.can_confirm:
            return False
        if not self._fresh(self.stage):
            self._quoted.clear()
            self._quote_times.clear()
            self.phase, self.message = "quoting", "Refreshing the card cost"
            return False
        return self._authorize_stage(self.stage)

    def _restart_quotes(self, stages):
        self._manual_stage = ""
        self.release_spending()
        self._quoted.clear()
        self._quote_times.clear()
        self.phase, self.error = "quoting", ""
        self.message = "Refreshing the card cost"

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
            if not self.child.logged_in:
                self.setup_kind = "login"
                return self._fail("Sign in to use this card. Your reference is kept.")
            self.phase, self.error = stage + "_running", ""
            self.message = "Generating the card result"
            self._stage_attempt += 1
            if not self.child.submit():
                return self._fail(self.child.error)
            return True
        except Exception as error:
            return self._fail(error)

    def poll(self):
        _main_thread()
        if not self._alive():
            return
        self.child.poll()
        if self._uncertain or self.child.phase == "uncertain":
            self._uncertain = True
            self._fail(_UNCERTAIN, uncertain=True)
            return
        if self._cancelled or self.phase not in {"preparing", "quoting", "image_running", "model_running", "video_running"}:
            return
        try:
            if self.child.phase == "error" and not (self.phase == "quoting" and self.stage not in self._quoted):
                self._fail(self.child.error)
            elif self.phase == "preparing" and not self.child.busy and self.attachments:
                self._validate_target()
                if self.card_id == "freeze_frame":
                    self._local_results = tuple(AssetDragPayload("image", item.path, label=item.name,
                        source="scene_action_result", video_frame=item.video_frame, video_time=item.video_time,
                        source_locations=getattr(item, "source_locations", [])) for item in self.attachments)
                    self.estimated_credits = 0
                    self.phase, self.message = "ready", "Current frame saved as an image"
                elif not self.child.logged_in:
                    self.setup_kind = "login"
                    self._fail("Sign in to use this card. Your reference is kept.")
                else:
                    if self.stage == "video":
                        self.child.update(prompt=SUBTLE_MOTION_PROMPT)
                    self.child.refresh_models()
                    self.phase, self.message = "quoting", "Checking the total card cost"
            elif self.phase == "quoting":
                if self.stage not in self._quoted:
                    self._start_quote()
                elif self.child.phase == "quoted":
                    self._offer_single_quote()
            elif self.child.phase == "success":
                self.phase, self.error = "ready", ""
                self.message = "Card result ready. View it or place it in the scene."
        except Exception as error:
            self._fail(error)

    def cancel(self):
        _main_thread()
        if not self._alive() or self.phase in {"idle", "ready", "preview", "uncertain"}:
            return False
        self._cancelled = True
        self.release_spending()
        self.authorized_credits = 0
        self.child.cancel_preparation()
        if self.child.task_id and self.child.phase == "running":
            try:
                from ..tasks.task import TaskManager
                TaskManager.get_instance().cancel_task(self.child.task_id)
            except Exception as error:
                self.error = str(error)
        self.phase, self.message = "cancelled", "Card cancelled. Submitted tasks remain in generation history."
        return True

    def retry(self):
        _main_thread()
        if not self.can_retry:
            return False
        try:
            self._validate_target()
            self._cancelled = False
            self.authorized_credits = 0
            self._quoted.clear()
            self._quote_times.clear()
            self._stage_prices.clear()
            if self.child.phase == "success" and self.results:
                self.phase, self.error = "ready", ""
                return True
            if self.child.task_id and self.stage != "image" and not self.child.new_attempt():
                return self._fail("The previous task is still active. Check generation history.")
            if self.setup_kind == "preferred_" + self.stage:
                self.child.preferred_model = self.refinement._preferred_for(self.stage)
            self.error = self.setup_kind = ""
            if self.attachments:
                if self.stage == "video":
                    self.child.update(prompt=SUBTLE_MOTION_PROMPT)
                self.child.refresh_models()
                self.phase = "preparing" if self.card_id == "freeze_frame" else "quoting"
            elif self.child.retry_references():
                self.phase = "preparing"
            else:
                return self._fail(self.child.error or "The source reference is unavailable")
            return True
        except Exception as error:
            return self._fail(error)

    def show_result(self, index=0):
        _main_thread()
        if not self._alive() or self.phase not in {"ready", "preview"} or not 0 <= index < len(self.results):
            return False
        try:
            payload = self.results[index]
            if not Path(payload.path).is_file():
                raise ValueError("The card result file is unavailable")
            if self._view_handler is not None:
                return bool(self._view_handler(payload))
            from .results import show_result
            return show_result(self.app, payload)
        except Exception as error:
            self.error = str(error)
            return False

    def place_result(self, index=0):
        _main_thread()
        if not self.can_place_result or not 0 <= index < len(self.results):
            return False
        try:
            payload = self.results[index]
            if not Path(payload.path).is_file():
                raise ValueError("The card result file is unavailable")
            self._placing = True
            def done(success, error=""):
                self._placing = False
                if not self._alive():
                    return
                self._placed = bool(success)
                self.error = error
                if success:
                    self.message = "Card result placed in the scene"
            if self._place_handler is not None:
                done(bool(self._place_handler(payload)))
            else:
                from .results import place_result
                place_result(self.app, payload, done, alive=self._alive)
            return self._placing or self._placed
        except Exception as error:
            self._placing = False
            self.error = str(error)
            return False

    def close(self):
        if self._closed:
            return
        if self.stage == "video":
            self.child.close()
        super().close()
