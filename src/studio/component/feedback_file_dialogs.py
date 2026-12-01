"""Native file selection for Mail; the owning controller validates the receiver."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import bpy

from ..ops import FileCallbackRegistry
from ...i18n import _T
from ...logger import logger

if TYPE_CHECKING:
    from ..panels.app import AIStudio


class FeedbackFileDialogs:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self._callbacks: set[str] = set()
        self._active = True

    def save(self, file_name: str, receive: Callable[[Path], None]) -> None:
        def invoke(_context: bpy.types.Context) -> None:
            if not self._active:
                return
            callback_id = ""

            def selected(path: str) -> None:
                self._callbacks.discard(callback_id)
                receive(Path(path))

            callback_id = FileCallbackRegistry.register_callback(selected)
            if not callback_id:
                self.app.push_warning_message(_T("The file picker is busy. Close it and try again."))
                return
            self._callbacks.add(callback_id)
            try:
                result = bpy.ops.bas.file_exporter("INVOKE_DEFAULT", callback_id=callback_id,
                                                   filepath=file_name, filter_glob="*",
                                                   filename_ext=Path(file_name).suffix)
                if not ({"RUNNING_MODAL", "FINISHED"} & set(result)):
                    raise RuntimeError("File browser did not open")
            except Exception:
                FileCallbackRegistry.unregister_callback(callback_id)
                self._callbacks.discard(callback_id)
                logger.warning("Cannot open feedback file browser")
                self.app.push_error_message(_T("Unable to open the file browser"))

        self.app.schedule_action(invoke)

    def shutdown(self) -> None:
        self._active = False
        for identity in self._callbacks:
            FileCallbackRegistry.unregister_callback(identity)
        self._callbacks.clear()

    def choose(self, receive: Callable[[tuple[Path, ...]], None]) -> None:
        def invoke(_context: bpy.types.Context) -> None:
            if not self._active:
                return
            callback_id = ""

            def selected(paths: list[str]) -> None:
                self._callbacks.discard(callback_id)
                receive(tuple(Path(path) for path in paths))

            callback_id = FileCallbackRegistry.register_callback(selected)
            if not callback_id:
                self.app.push_warning_message(_T("The file picker is busy. Close it and try again."))
                return
            self._callbacks.add(callback_id)
            try:
                result = bpy.ops.bas.file_importer("INVOKE_DEFAULT", callback_id=callback_id, filter_glob="*")
                if not ({"RUNNING_MODAL", "FINISHED"} & set(result)):
                    raise RuntimeError("File browser did not open")
            except Exception:
                FileCallbackRegistry.unregister_callback(callback_id)
                self._callbacks.discard(callback_id)
                logger.warning("Cannot open feedback file browser")
                self.app.push_error_message(_T("Unable to open the file browser"))

        self.app.schedule_action(invoke)
