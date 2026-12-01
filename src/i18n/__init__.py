import bpy
from bpy.app import translations as _translations
from bpy.app.translations import pgettext_iface as _iface

from .loader import _catalog, load_translations
from .proofreading import runtime as _proofreading
from .translations.zh_HANS import PANEL_TCTX, PROP_TCTX, OPS_TCTX, STUDIO_TCTX, SEQ_OPS_TCTX
from .translations.zh_hans.contexts import DEFAULT_TCTX

__all__ = [
    "PROP_TCTX",
    "PANEL_TCTX",
    "OPS_TCTX",
    "STUDIO_TCTX",
    "SEQ_OPS_TCTX",
    "DEFAULT_TCTX",
]


# 翻译结果缓存: UI 每帧重复查询同一批字符串, pgettext 反复走 gettext 查找是纯浪费。
# Blender 切换"界面翻译"不会改变 locale, 因此缓存状态必须同时包含该开关。
# 所有 UI 模块统一从这里 import _T, 不再各自定义无缓存的拷贝。
_TranslationState = tuple[str, bool]
_t_cache: dict[tuple[str, str], str] = {}
_cache_state: _TranslationState | None = None
# Locale and the interface-translation preference cannot change while one UI
# frame is being drawn, so the frame owner snapshots them once instead of
# paying two guarded RNA reads for every label drawn in that frame.
_frame_state: _TranslationState | None = None


def begin_frame_translation_state() -> None:
    global _frame_state
    _frame_state = None
    _frame_state = _translation_state()
    if _proofreading.enabled:
        _proofreading.drawn.clear()


def end_frame_translation_state() -> None:
    global _frame_state
    _frame_state = None


def _translation_state() -> _TranslationState:
    frame_state = _frame_state
    if frame_state is not None:
        return frame_state
    # The normal Blender path has both attributes available.  Keep the
    # defensive fallback for startup/shutdown and lightweight test stubs.
    try:
        locale = _translations.locale
    except (AttributeError, RuntimeError):
        locale = ""
    try:
        interface_enabled = bool(
            bpy.context.preferences.view.use_translate_interface
        )
    except (AttributeError, RuntimeError):
        interface_enabled = True
    return locale, interface_enabled


def _T(msg, ctxt=STUDIO_TCTX):
    # Dynamic labels may originate from optional RNA fields or persisted data.
    # Normalize them before calling Blender's translation API, which requires a
    # string msgid.
    if msg is None:
        msg = ""
    elif not isinstance(msg, str):
        msg = str(msg)
    global _cache_state
    state = _translation_state()
    if state != _cache_state:
        # Entries are only valid for the active locale and interface
        # translation setting.  Clearing once per state transition avoids
        # storing and comparing the state on every cached message.
        _t_cache.clear()
        _cache_state = state
    key = (msg, ctxt)
    cached = _t_cache.get(key)
    if cached is not None:
        return _proofreading.translated(msg, ctxt, cached) if _proofreading.enabled else cached
    t = _iface(msg, ctxt)
    if t == msg:
        t = _iface(msg)
    _t_cache[key] = t
    return _proofreading.translated(msg, ctxt, t) if _proofreading.enabled else t


# Blender's own spelling of a catalog locale. Its add-on lookup is case
# sensitive, and the Automatic language reports Simplified Chinese as "zh_Hans".
# "zh_CN" is the legacy Simplified Chinese identifier some profiles still carry.
_LOCALE_ALIASES: dict[str, tuple[str, ...]] = {"zh_HANS": ("zh_Hans", "zh_CN")}


def register():
    _catalog.cache_clear()
    translations = load_translations()
    for locale, aliases in _LOCALE_ALIASES.items():
        for alias in aliases:
            if locale in translations:
                translations.setdefault(alias, translations[locale])
    try:
        bpy.app.translations.register(__name__, translations)
    except RuntimeError:  # 出现这种情一般是注销插件时出现了错误，没有正常注销，然后出现了相同的翻译
        print("i18n register error", __name__)


def unregister():
    _catalog.cache_clear()
    bpy.app.translations.unregister(__name__)
