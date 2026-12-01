"""Route existing image sources into a draft without losing their identity."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ...i18n import _T
from ...timer import Timer
from ..image_tools.image_asset_resolver import resolve_image_asset_path_async
from .document import ImageTarget
from .matting_activity import begin_matting_submission, end_matting_submission
from .matting_entry import submit_background_removal

if TYPE_CHECKING:
    from ..core.image_asset import ImageAsset, ImageAssetList
    from ..panels.app import AIStudio


def open_history_document(path: str, task_id: str, app: AIStudio, *,
                          start_matting: bool = False, start_slicing: bool = False,
                          start_text: bool = False, start_upscale: bool = False,
                          slot_id: str = "") -> None:
    """A task result can be a target only while its persistent task ID exists.

    ``slot_id`` tells apart the results of a multi-image task, which share its ID.
    """
    owner_id = task_id.strip()
    slot = slot_id if owner_id else ""
    target = ImageTarget("history_result", owner_id, slot) if owner_id else ImageTarget()
    if start_matting:
        # The source card shows progress until preparation takes over.
        begin_matting_submission(target)

    def open_on_main_thread() -> None:
        if start_matting:
            try:
                if not app.is_closed():
                    submit_background_removal(path, app,
                        source_kind="history_result" if owner_id else "file",
                        source_owner_id=owner_id, source_slot_id=slot, target=target)
            except (OSError, ValueError, RuntimeError) as error:
                app.push_error_message(str(error))
            finally:
                end_matting_submission(target)
            return
        if app.is_closed():
            return
        try:
            if owner_id:
                opened = app.image_edit.open(
                    path,
                    source_kind="history_result",
                    source_owner_id=owner_id,
                    source_slot_id=slot,
                    target=ImageTarget("history_result", owner_id, slot),
                )
            else:
                opened = app.image_edit.open(path)
            if opened and start_text:
                app.image_edit.activate_text_replacement()
            if opened and start_upscale:
                app.image_edit.request_upscale()
            if opened and start_slicing:
                app.image_edit.activate_slicing()
        except (OSError, ValueError, RuntimeError) as error:
            app.push_error_message(str(error))

    Timer.put(open_on_main_thread)


def open_reference_document(image: ImageAsset, images: ImageAssetList, app: AIStudio, *,
                            start_matting: bool = False, start_slicing: bool = False,
                          start_text: bool = False, start_upscale: bool = False) -> None:
    """Resolve render placeholders asynchronously and reject a replaced reference."""
    if not image.id:
        Timer.put(lambda: app.push_error_message(_T("Image not found and could not be edited. It may have been deleted or moved.")))
        return
    frozen = (image.id, image.seq, image.path, image.source_type, image.render_type, image.frame)
    target = ImageTarget("reference", frozen[0], str(frozen[1]) if frozen[1] else "")
    if start_matting:
        # Resolving a render source can take a while; the cell shows progress.
        begin_matting_submission(target)

    def still_selected() -> bool:
        return not app.is_closed() and any(candidate is image for candidate in images) and (
            image.id, image.seq, image.path, image.source_type, image.render_type, image.frame
        ) == frozen

    def on_success(path: str) -> None:
        def open_on_main_thread() -> None:
            if start_matting:
                try:
                    if still_selected():
                        submit_background_removal(path, app, source_kind="reference",
                            source_owner_id=frozen[0], source_slot_id=target.slot_id,
                            target=target, source_is_current=still_selected)
                except (OSError, ValueError, RuntimeError) as error:
                    app.push_error_message(str(error))
                finally:
                    end_matting_submission(target)
                return
            if not still_selected():
                return
            try:
                opened = app.image_edit.open(
                    path,
                    source_kind="reference",
                    source_owner_id=frozen[0],
                    source_slot_id=target.slot_id,
                    target=target,
                )
                if opened and start_text:
                    app.image_edit.activate_text_replacement()
                if opened and start_upscale:
                    app.image_edit.request_upscale()
                if opened and start_slicing:
                    app.image_edit.activate_slicing()
            except (OSError, ValueError, RuntimeError) as error:
                app.push_error_message(str(error))

        Timer.put(open_on_main_thread)

    def on_error(message: str) -> None:
        def show_error() -> None:
            if start_matting:
                end_matting_submission(target)
            if still_selected():
                app.push_error_message(_translate_resolve_error(message))

        Timer.put(show_error)

    resolve_image_asset_path_async(image, on_success=on_success, on_error=on_error)


def _translate_resolve_error(message: str) -> str:
    dynamic_prefixes = (
        ("Failed to capture Blender context: ", "Failed to capture Blender context: {error}", "error"),
        ("Image file not found: ", "Image file not found: {path}", "path"),
    )
    for prefix, template, field in dynamic_prefixes:
        if message.startswith(prefix):
            return _T(template).format(**{field: message[len(prefix):]})
    return _T(message)
