from __future__ import annotations

import threading

import bpy
from bpy.app.translations import pgettext_iface as iface

from ..i18n import OPS_TCTX
from ..logger import logger
from ..network import ProxyCheckResult, check_proxy
from ..utils import get_pref


_RUNNING = threading.Event()


class _ProxyCheckJob:
    """Plain holder the worker thread writes to; the operator only reads it on the main thread."""

    def __init__(self, proxy_url: str) -> None:
        self.proxy_url = proxy_url
        self.done = threading.Event()
        self.result: ProxyCheckResult | None = None

    def run(self) -> None:
        try:
            self.result = check_proxy(self.proxy_url)
        finally:
            self.done.set()


def _op(msgid: str) -> str:
    return iface(msgid, msgctxt=OPS_TCTX)


class TestNetworkProxy(bpy.types.Operator):
    bl_idname = "bas.test_network_proxy"
    bl_label = "Test proxy"
    bl_description = "Send one request through the proxy URL to check that it works"
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    _timer: bpy.types.Timer | None = None
    _job: _ProxyCheckJob | None = None

    @classmethod
    def poll(cls, _context: bpy.types.Context) -> bool:
        return not _RUNNING.is_set()

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        return self.execute(context)

    def execute(self, context: bpy.types.Context) -> set[str]:
        if _RUNNING.is_set():
            return {"CANCELLED"}
        _RUNNING.set()
        job = _ProxyCheckJob(str(get_pref().proxy_url))
        self._job = job
        threading.Thread(target=job.run, name="NetworkProxyCheck", daemon=True).start()
        self._timer = context.window_manager.event_timer_add(0.1, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        job = self._job
        if event.type != "TIMER" or job is None or not job.done.is_set():
            return {"PASS_THROUGH"}
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        _RUNNING.clear()
        result = job.result
        if result is not None and result.ok:
            self.report({"INFO"}, _op("Proxy is working ({latency} ms)").format(latency=result.latency_ms))
        else:
            error = result.error if result is not None else ""
            logger.warning("Proxy check failed: %s", error)
            self.report({"ERROR"}, _op("Proxy is not reachable") + (": " + error if error else ""))
        return {"FINISHED"}

    def cancel(self, context: bpy.types.Context) -> None:
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        _RUNNING.clear()


classes = (TestNetworkProxy,)
