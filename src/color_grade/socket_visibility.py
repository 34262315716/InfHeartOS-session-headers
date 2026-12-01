"""Mode-dependent compositor inputs not reflected in socket.enabled on 5.x."""

_COLOR_BALANCE_INPUTS = {
    "Lift/Gamma/Gain": frozenset({
        "Base Lift", "Color Lift", "Base Gamma", "Color Gamma",
        "Base Gain", "Color Gain",
    }),
    "Offset/Power/Slope (ASC-CDL)": frozenset({
        "Base Offset", "Color Offset", "Base Power", "Color Power",
        "Base Slope", "Color Slope",
    }),
    "White Point": frozenset({
        "Input Temperature", "Input Tint", "Output Temperature", "Output Tint",
    }),
}
_COLOR_BALANCE_PARAMETERS = frozenset().union(*_COLOR_BALANCE_INPUTS.values())


def input_is_visible(node, socket):
    if socket.is_linked or not socket.enabled or socket.hide:
        return False
    if socket.type == "RGBA" and socket.hide_value:
        return False
    if node.type == "COLORBALANCE":
        selector = node.inputs.get("Type")
        if selector is not None and not selector.is_linked:
            active = _COLOR_BALANCE_INPUTS.get(selector.default_value)
            if active is not None and socket.identifier in _COLOR_BALANCE_PARAMETERS:
                return socket.identifier in active
    return True
