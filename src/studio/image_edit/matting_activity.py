"""Images whose background-removal request is still being submitted; main thread only."""
from __future__ import annotations

from collections import Counter

from .document import ImageTarget, TargetKind

# From the click until the history task takes over. Counted so that the
# source-resolution and preparation spans of one request may overlap.
_SUBMITTING: Counter[ImageTarget] = Counter()


def begin_matting_submission(target: ImageTarget) -> None:
    if target.kind != "none":
        _SUBMITTING[target] += 1


def end_matting_submission(target: ImageTarget) -> None:
    if _SUBMITTING[target] > 1:
        _SUBMITTING[target] -= 1
    else:
        _SUBMITTING.pop(target, None)


def matting_submitting(kind: TargetKind, owner_id: str) -> bool:
    """Any slot of ``owner_id``: one thumbnail stands for all results of a task."""
    return bool(_SUBMITTING) and any(
        target.kind == kind and target.owner_id == owner_id for target in _SUBMITTING
    )
