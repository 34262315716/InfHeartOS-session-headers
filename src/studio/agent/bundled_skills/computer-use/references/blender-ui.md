# Locating Blender UI regions in desktop coordinates

Blender exposes no accessibility tree, but this agent runs inside Blender, so exact editor geometry is available through `run_python`.

## 1. Dump window / area / region rectangles

```python
import bpy

for wi, win in enumerate(bpy.context.window_manager.windows):
    print(f"window[{wi}] client={win.width}x{win.height}")
    for area in win.screen.areas:
        print(
            f"  area {area.type}: x={area.x} y={area.y} "
            f"w={area.width} h={area.height}"
        )
        for region in area.regions:
            if region.width <= 1 or region.height <= 1:
                continue
            print(
                f"    region {region.type}: x={region.x} y={region.y} "
                f"w={region.width} h={region.height}"
            )
```

Key facts about these numbers:

- They are window-local coordinates with the origin at the BOTTOM-LEFT of the window's client area, y growing UPWARD - the opposite of desktop coordinates.
- `bpy` does not report where the window sits on the screen. Get the Blender window's desktop frame from `computer_state` (the window list includes app name and frame rectangle).

## 2. Convert to desktop coordinates

Let `frame` be the Blender window rectangle from `computer_state` (desktop points, top-left origin), and `(ax, ay, aw, ah)` an area rect from the snippet above:

```text
desktop_left = frame.x + ax
desktop_top  = (frame.y + frame.height) - (ay + ah)
center_x     = desktop_left + aw / 2
center_y     = desktop_top + ah / 2
```

Aligning to the frame's bottom edge sidesteps the title-bar height, because bpy's y origin is at the bottom of the client area which coincides with the bottom of the window frame.

## 3. Verify before relying on it

The formula can be off by a few points depending on OS decorations and display scale. Calibrate once per session:

1. Pick an unambiguous target from the rects (e.g. the center of the 3D viewport `WINDOW` region).
2. `computer_move` to the computed point, then `computer_state`.
3. Compare the observed cursor position against the intended point; apply the constant offset, if any, to subsequent coordinates.

## 4. Prefer bpy over clicking

Anything achievable with `bpy.ops` / data API through `run_python` should be done that way. Typical cases where clicking Blender is justified: interactive gizmo drags with no operator equivalent, verifying actual on-screen rendering of the UI itself, or reproducing a user-reported UI bug.
