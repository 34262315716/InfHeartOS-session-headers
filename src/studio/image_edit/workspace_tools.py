"""Image workspace rail tools: order, icons, single-key shortcuts and hover help."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WorkspaceTool:
    key: str
    icon: str
    label: str
    shortcut: str = ""
    description: str = ""


WORKSPACE_TOOLS: tuple[WorkspaceTool, ...] = (
    WorkspaceTool("ai", "material_symbols/auto_awesome", "AI Edit", "",
                  "Paint AI regions and describe changes"),
    WorkspaceTool("transform", "material_symbols/my_location", "Select and transform", "V",
                  "Select, move, scale and rotate layers"),
    WorkspaceTool("marquee", "material_symbols/select", "Marquee", "M",
                  "Select a rectangle, ellipse or object; Shift adds, Alt subtracts"),
    WorkspaceTool("lasso", "material_symbols/lasso_select", "Lasso", "L",
                  "Draw a freehand or polygonal selection"),
    WorkspaceTool("text", "material_symbols/title", "Text", "T",
                  "Add a text layer, or click a text layer to edit it"),
    WorkspaceTool("pixel_brush", "material_symbols/brush", "Paint Brush", "B",
                  "Paint pixels on the background or the selected layer"),
    WorkspaceTool("eraser", "material_symbols/ink_eraser", "Eraser", "E",
                  "Erase pixels to transparency"),
    WorkspaceTool("fill", "material_symbols/format_color_fill", "Paint Bucket", "G",
                  "Fill similar colors with the foreground color"),
    WorkspaceTool("gradient", "material_symbols/gradient", "Gradient", "",
                  "Drag to blend from the foreground to the background color"),
    WorkspaceTool("shape", "material_symbols/shapes", "Shape", "U",
                  "Draw rectangles, ellipses and lines as editable shape layers"),
    WorkspaceTool("pen", "material_symbols/edit", "Pen", "P",
                  "Draw a path to make a selection or fill a layer"),
    WorkspaceTool("wand", "material_symbols/auto_fix_high", "Magic Wand", "W",
                  "Select connected pixels of a similar color"),
    WorkspaceTool("adjust", "material_symbols/tune", "Adjustments", "",
                  "Adjust colors, blur or remove a key color"),
    WorkspaceTool("slices", "material_symbols/grid_view", "Image Slices", "C",
                  "Split the image into tiles for export"),
    WorkspaceTool("crop", "material_symbols/crop", "Crop image", "C",
                  "Trim the canvas to a box"),
)
# Crop and Image Slices share C, cycling like a Photoshop tool group.
CUT_TOOLS = ("crop", "slices")
_SHORTCUTS = {tool.shortcut: tool.key for tool in WORKSPACE_TOOLS
              if tool.shortcut and tool.key not in CUT_TOOLS}


def shortcut_tool(letter: str, current: str, last_cut_tool: str) -> str:
    """Tool selected by a plain letter key, or "" when the key is not a shortcut."""
    if letter == "C":
        if current in CUT_TOOLS:
            return CUT_TOOLS[1 - CUT_TOOLS.index(current)]
        return last_cut_tool if last_cut_tool in CUT_TOOLS else CUT_TOOLS[0]
    return _SHORTCUTS.get(letter, "")
