"""Cloud matte image tasks and recoverable native result conversion."""
from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from concurrent.futures import Future, ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import threading
from typing import TYPE_CHECKING

from ...logger import logger
from ...timer import Timer
from ...utils.image_processor import ImageProcessor
from ..config.model_registry import ModelRegistry
from ..account.task_query import TaskQuery
from ..core.pricing import PriceAmount, PricingKey, PricingService, format_price
from ..core.exception import SubmissionRefusedException, TripoUnavailableException
from ..clients.submission_gate import require_submission
from .document import ImageCandidate, ImageDocument, ImageSubmission, ImageTarget
from .matting_activity import begin_matting_submission, end_matting_submission
from .matting_output import finalize_matting_outputs, register_matting_output
from .matting_pixels import MATTE_VERSION, MODEL_NAME, PROMPT, RESOLUTION, aspect_ratio_for, working_canvas

if TYPE_CHECKING:
    from ..account import Account
    from ..clients.history import StudioHistory
    from ..clients.universal_client import UniversalClient


# Task ids between start_model_matting and the history task taking over, with
# the image each one cuts out; main thread only.
_PREPARING: dict[str, ImageTarget] = {}


def _release(task_id: str) -> None:
    target = _PREPARING.pop(task_id, None)
    if target is not None:
        end_matting_submission(target)


def matting_preparing(submission: ImageSubmission) -> bool:
    """Uploaded canvas still being prepared; no history task shows progress yet."""
    return submission.task_id in _PREPARING


def matting_in_flight(submission: ImageSubmission, history: StudioHistory) -> bool:
    """Still preparing here, or a history task that has not finished yet."""
    if submission.task_id in _PREPARING:
        return True
    item = history.find_by_task_identity(submission.processing_identity or submission.task_id)
    return item is not None and not item.is_finished() and not item.is_success()


def matting_price(service: PricingService) -> PriceAmount | None:
    try:
        model = ModelRegistry.get_instance().get_model(MODEL_NAME)
    except (KeyError, RuntimeError, ValueError):
        return None
    return service.resolve_model_price(MODEL_NAME, {
        PricingKey.RESOLUTION: RESOLUTION, PricingKey.BATCH_COUNT: 1,
        # The aspect ratio follows each source image and does not change the price.
        PricingKey.PARAMS: {"resolution": RESOLUTION, "aspect_ratio": "auto", "__action": "edit"},
    }, model)


def matting_price_display() -> str:
    price = matting_price(PricingService.get_instance())
    return format_price(price) if price is not None else "?"


def matting_model_contract(account: Account) -> tuple[str, str]:
    """Bind card authorization to the actual image route and account."""
    registry = ModelRegistry.get_instance()
    model = registry.get_model(MODEL_NAME)
    require_submission(account, model)
    credential = account.backend_credential
    # Bind to the key and service, excluding the per-request signer and raw token.
    credential_identity = (credential.provider, credential.header, credential.scheme,
                           credential.fingerprint)
    identity = (registry.resolve_submit_id(MODEL_NAME), registry.get_selected_channel(MODEL_NAME),
                account.base_url, account.account_id, credential_identity,
                RESOLUTION, MATTE_VERSION, PROMPT, account.session_scope.cache_key if account.session_scope else "")
    return MODEL_NAME, sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()


def _work_path(document: ImageDocument, task_id: str, suffix: str) -> Path:
    # Recovered identifiers are data, never filesystem path components.
    key = sha256(task_id.encode()).hexdigest()
    return document.workspace / "matting-work" / f"{key}.{suffix}.png"


def _cleanup(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        logger.warning("Cannot clean background-removal cache: %s", error)


def start_model_matting(
    document: ImageDocument,
    input_path: Path,
    task_id: str,
    *,
    client: UniversalClient,
    account: Account,
    report_error: Callable[[str], None],
    is_current: Callable[[], bool],
) -> str:
    """Prepare off-thread; dispatch once on the main thread using the saved UUID."""
    submission = next(item for item in document.submissions if item.task_id == task_id)
    transform = submission.matting_transform
    if transform is None:
        raise ValueError("Background-removal geometry is missing.")
    reference = _work_path(document, task_id, "reference")
    registry = ModelRegistry.get_instance()
    processing_identity = TaskQuery(task_id, scope=account.session_scope).identity
    document.bind_submission_processing_identity(task_id, processing_identity)

    def fail(message: str, *, unknown: bool = False) -> None:
        _release(task_id)
        document.set_submission_status(task_id, "unknown" if unknown else "failed")
        if not unknown:
            _cleanup(reference)
        report_error(message)

    try:
        frozen_model = deepcopy(registry.get_model(MODEL_NAME))
        frozen_model.model_id = registry.resolve_submit_id(MODEL_NAME) or frozen_model.model_id
        frozen_auth = account.task_auth(frozen_model)
        frozen_cost = matting_price(PricingService.get_instance())
    except (KeyError, RuntimeError, ValueError, SubmissionRefusedException, TripoUnavailableException):
        fail("The background-removal model is unavailable. Refresh the image model catalog before retrying.")
        return task_id

    def submit() -> None:
        _release(task_id)
        if not is_current() or document.revision != submission.base_revision:
            document.set_submission_status(task_id, "cancelled")
            _cleanup(reference)
            report_error("The image or account changed before background removal was submitted.")
            return
        try:
            actual_id = client.add_edit_task(MODEL_NAME, {
                "prompt": PROMPT, "reference_images": [reference.as_posix()],
                "resolution": RESOLUTION, "aspect_ratio": aspect_ratio_for(transform), "__action": "edit",
            }, account, task_id=task_id, frozen_auth=frozen_auth, frozen_model=frozen_model, frozen_cost=frozen_cost)
            if actual_id != task_id:
                raise RuntimeError("The background-removal task identity changed")
        except (SubmissionRefusedException, TripoUnavailableException) as error:
            # These gates run before a task/worker exists, so a corrected
            # account or route may be retried without an ambiguous paid request.
            fail(str(error))
        except Exception:
            logger.exception("Background-removal submission is ambiguous")
            fail("Background-removal submission status is unknown. Check generation history.", unknown=True)

    def prepare() -> None:
        try:
            pixels = ImageProcessor._load_straight_rgba_array(str(input_path))
            if pixels is None:
                raise ValueError("The frozen background-removal image could not be decoded.")
            canvas = working_canvas(pixels, transform)
            reference.parent.mkdir(parents=True, exist_ok=True)
            if not ImageProcessor._save_straight_rgba_array(str(reference), canvas):
                raise OSError("The background-removal reference could not be saved.")
            register_matting_output(processing_identity, input_path, transform)
            Timer.put(submit)
        except Exception as error:
            logger.exception("Cannot prepare background-removal input")
            message = str(error)
            Timer.put(lambda: fail(message))

    if task_id not in _PREPARING:
        _PREPARING[task_id] = document.target
        begin_matting_submission(document.target)
    try:
        threading.Thread(target=prepare, name="InfHeartOSMattingInput", daemon=True).start()
    except RuntimeError as error:
        fail(str(error))
    return task_id


def _convert_result(input_path: Path, result_path: Path,
                    submission: ImageSubmission) -> Path:
    transform = submission.matting_transform
    if transform is None:
        raise ValueError("Background-removal geometry is missing.")
    # Also upgrades pending v1 documents created before result finalization existed.
    identity = submission.processing_identity or submission.task_id
    register_matting_output(identity, input_path, transform)
    outputs = finalize_matting_outputs(identity, [("image/png", str(result_path))])
    return Path(outputs[0][1])


class MattingResultProcessor:
    """Only sync() mutates documents, on the caller's main-thread polling pass."""

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="InfHeartOSMatte")
        self._jobs: dict[tuple[Path, str], Future[Path]] = {}

    def sync(self, document: ImageDocument, submission: ImageSubmission, result_path: Path,
             report_error: Callable[[str], None]) -> ImageCandidate | None:
        key = (document.workspace.resolve(), submission.task_id)
        job = self._jobs.get(key)
        if job is None:
            self._jobs[key] = self._pool.submit(
                _convert_result, document.workspace / submission.input_asset, result_path, submission,
            )
            return None
        if not job.done():
            return None
        try:
            path = job.result()
            size = ImageProcessor.get_image_size(str(path))
            if size is None:
                raise ValueError("The transparent background-removal result could not be decoded.")
            return document.complete_submission(submission.task_id, path, *size)
        except Exception as error:
            logger.exception("Cannot import background-removal result")
            document.set_submission_status(submission.task_id, "failed")
            report_error(str(error))
            return None
        finally:
            self._jobs.pop(key, None)
            _cleanup(_work_path(document, submission.task_id, "reference"))


RESULT_PROCESSOR = MattingResultProcessor()


def publish_matting_candidates(document: ImageDocument, history: StudioHistory,
                               published: set[str]) -> None:
    """Upgrade old mask-only history once per candidate, on the main thread."""
    for submission in document.submissions:
        candidate_id = submission.candidate_id
        if submission.matting_transform is None or not candidate_id or candidate_id in published:
            continue
        item = history.find_by_task_identity(submission.processing_identity or submission.task_id)
        if item is None or not item.is_success():
            continue
        path = document.candidate_path(candidate_id).as_posix()
        if item.get_output_file_image() != path:
            item.outputs = [("image/png", path)]
            history.update_item(item)
        # History may move the file to its durable media store after this call.
        # Do not keep changing that path back on each editor polling pass.
        published.add(candidate_id)
