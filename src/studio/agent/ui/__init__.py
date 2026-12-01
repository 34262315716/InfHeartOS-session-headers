"""Lazy public UI exports keep leaf widgets free of panel import cycles."""

__all__ = ["AgentPanel", "RoleCenterWindow"]


def __getattr__(name: str) -> type:
    if name == "AgentPanel":
        from .agent_panel import AgentPanel

        return AgentPanel
    if name == "RoleCenterWindow":
        from .role_window import RoleCenterWindow

        return RoleCenterWindow
    raise AttributeError(name)
