"""One handler set shared by all open Studio focus services."""
from __future__ import annotations

from weakref import WeakSet
from collections.abc import Callable
from typing import TYPE_CHECKING

import bpy
from bpy.app.handlers import persistent

from ...logger import logger

if TYPE_CHECKING:
    from .focus_service import FocusService

_SERVICES: WeakSet[FocusService] = WeakSet()


def _invalidate(reason: str) -> None:
    for service in tuple(_SERVICES):
        try:
            service.invalidate(reason)
        except Exception:
            logger.exception("Cannot invalidate the asset focus cache")


@persistent
def _save_pre(_unused: None = None) -> None:
    for service in tuple(_SERVICES):
        service.save_pre()


@persistent
def _load_pre(_unused: None = None) -> None:
    _invalidate("load_pre")


@persistent
def _load_post(_unused: None = None) -> None:
    _invalidate("file")


@persistent
def _undo_post(_unused: None = None) -> None:
    _invalidate("undo")


@persistent
def _redo_post(_unused: None = None) -> None:
    _invalidate("redo")


def _bindings() -> tuple[tuple[list, Callable], ...]:
    return ((bpy.app.handlers.save_pre, _save_pre), (bpy.app.handlers.load_pre, _load_pre),
            (bpy.app.handlers.load_post, _load_post), (bpy.app.handlers.undo_post, _undo_post),
            (bpy.app.handlers.redo_post, _redo_post))


def attach(service: FocusService) -> None:
    _SERVICES.add(service)
    for handlers, callback in _bindings():
        if callback not in handlers:
            handlers.append(callback)


def detach(service: FocusService) -> None:
    _SERVICES.discard(service)
    if not _SERVICES:
        for handlers, callback in _bindings():
            while callback in handlers:
                handlers.remove(callback)
