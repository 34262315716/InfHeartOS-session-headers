# Audio module for imgui button sound effects

from . import agent_sounds
from .sound_manager import register as _register_sound_manager
from .sound_manager import unregister as _unregister_sound_manager


def register():
    _register_sound_manager()
    agent_sounds.register()


def unregister():
    agent_sounds.unregister()
    _unregister_sound_manager()


__all__ = ["register", "unregister"]
