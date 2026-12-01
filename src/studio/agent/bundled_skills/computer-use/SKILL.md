---
name: computer-use
description: Controls the desktop with the computer_* tools (cua-driver backend) - snapshot windows with accessibility trees, act on elements by token, click, type, press keys, set values, drag and scroll, all in the background without stealing the user's cursor. Use when a task requires operating GUI applications outside Blender's Python API, visually verifying on-screen results, or interacting with external software such as browsers and file managers. Load whenever the computer_state tool is available and the task involves seeing or controlling the screen.
compatibility: Requires the cua-driver package (Preferences > Agent > Computer Use); on macOS, Accessibility and Screen Recording must be granted to Blender
metadata:
  display_name: Computer use
  short_description: Operate desktop apps with screenshots, clicks and typing
  author: InfHeartOS
  category: desktop
---

# Computer Use

Drive the desktop through the `computer_*` tools. The backend is cua-driver, an in-process native driver designed for BACKGROUND control: with element addressing it acts on windows without fronting them or moving the user's real cursor.

## When to use - and when NOT to

1. Operating Blender data or preferences: NEVER click through Blender's UI when `run_python` (bpy API) can do the same thing. The Python API is faster, deterministic, and does not move the user's cursor. Computer use on Blender itself is a last resort for interactions that have no operator equivalent.
2. Verifying visual results (renders, viewport, exported files opened in other apps): observe the screen or the specific window.
3. External applications (browser, Finder, DCC tools): computer use is the primary way to interact.

## The canonical loop (element-first)

```
computer_launch_app(bundle_id)            # idempotent; returns pid + windows
  -> pick window_id from the returned windows
     (or computer_windows(pid) for an already-running app)
  -> computer_window_state(pid, window_id)   # elements[] + screenshot
  -> act by element_token                    # click / type / key / set_value
  -> computer_window_state(pid, window_id)   # verify the effect
```

Rules that make this loop work:

- **Snapshot before AND after every element action.** `element_token` / `element_index` are valid only for the LAST snapshot of that window; the next snapshot replaces them. Re-snapshot every turn, never reuse tokens from a previous turn.
- **Prefer `element_token`.** It works on backgrounded, minimized, and off-Space windows, does not move the cursor, and names exactly one element (role + label tell you what you are acting on).
- If nothing changed after an action, treat it as a silent failure: say so, re-observe, and pick a different rung - do not assume success.
- `computer_apps` is app-level discovery only ("is it running, what pid"); it does not return window ids. `computer_launch_app` is the fastest route to a pid + window_id pair and does not front the app.

## Addressing ladder (in order of preference)

1. **Element**: `element_token` (or `element_index` + `snapshot_id`) from `computer_window_state`. Use for everything that appears in the accessibility tree.
2. **Window pixels**: `pid` + `window_id` + window-local `x`/`y` from that window's screenshot. Use for canvas / video / WebGL / custom-drawn surfaces with no AX tree (Blender, game viewports).
3. **Desktop pixels**: `x`/`y` with no target - PRIMARY display only, top-left origin, matching `computer_state` geometry. Last resort; cannot reach secondary displays.

For whole-value writes into native controls (text fields, sliders, dropdowns), `computer_set_value` is more reliable than typing - it never opens menus or steals focus, and it works on minimized windows where keyboard commits fail.

## Delivery ladder (background first)

All input tools default to `delivery_mode="background"` (no focus steal). Escalate to `"foreground"` ONLY when:

- a result carries `[recovery]` advice recommending foreground, or
- a verified no-op happened (post-action snapshot shows no change), or
- the click needs physical modifier keys (cmd/shift-click).

`foreground` briefly fronts the exact window, acts, then restores the previous frontmost app; it requires `window_id`. Never start with foreground on a guess about the app's toolkit.

## Text and keys

- `computer_type` with element addressing writes into that exact field; without addressing it goes to the pid's focused element. For Chromium/Electron inputs it falls back to per-character synthesis (`delay_ms`, default 30).
- **Partial delivery**: a `type_text_incomplete` result includes `retry_from_character`; re-call `computer_type` with ONLY the remaining suffix - never resend the delivered prefix. The `[recovery]` line in the result spells this out.
- Commits (Return/Tab/Escape) go through `computer_key`, never inside the typed text. On minimized windows keyboard commits silently no-op: use `computer_set_value` or click a commit button instead.
- Shortcuts: `computer_key` with `modifiers`, e.g. key="s" + modifiers=["cmd"] on macOS; "ctrl" on Windows/Linux. Check the OS first.
- Never type credentials or secrets the user has not explicitly provided for this purpose.

## Coordinates

- Window-local coordinates come from the `computer_window_state` screenshot of that window; desktop coordinates match `computer_state` geometry.
- Screenshot images may be larger than the point size (HiDPI/Retina). Prefer element frames from the structured output. If you must estimate from the image, scale: `point_x = pixel_x * point_width / image_width` (same for y).
- After a pixel click on a small target, re-observe; if you missed, correct using the observed offset.

## Multiple displays

Desktop capture and desktop coordinates cover ONLY the primary display. For anything on a secondary display, use window addressing - `computer_windows` lists windows on ALL displays and Spaces (including minimized ones), and `computer_window_state` + element actions work regardless of which display holds the window.

## Targeting Blender's own UI

Blender draws its interface with OpenGL and exposes NO accessibility tree, so element addressing is unavailable; only the window frame is visible to the driver. You have a better source: this agent runs inside Blender. Read `references/blender-ui.md` for the `run_python` snippet that reports exact editor area/region rectangles and the formula for converting them to desktop coordinates. Use those rectangles plus the window-pixel rung, not guesses.

Clicking Blender moves the user's real cursor and may interrupt them. Warn the user before a sequence of clicks inside Blender, and keep such sequences short.

## Safety

- Destructive or irreversible UI actions (deleting files, sending messages, submitting forms, closing unsaved documents) require the user's explicit confirmation via the `question` tool first.
- If an unexpected system dialog or permission prompt appears, describe it to the user and ask how to proceed; do not dismiss it blindly.
- Stop after 2 failed attempts at the same interaction and report what you observed instead of retrying indefinitely.

## Failure handling

- Results may end with a `[recovery]` line - follow it literally; it is derived from the driver's structured verdict.
- "not installed" error: the user must install cua-driver in Preferences > Agent > Computer Use. Report this and stop; do not attempt workarounds.
- macOS permission error: the user must grant Accessibility and Screen Recording to Blender in System Settings > Privacy & Security, then restart Blender. Report and stop.
- `background_unavailable` / a foreground recommendation: re-call the same action with `delivery_mode="foreground"` (needs `window_id`), once.
- Stale element / "No cached AX state": you skipped this turn's snapshot or reused an old token - call `computer_window_state` again and re-address.
- Timeout: the action may or may not have been delivered. Always re-observe before retrying anything that mutates state.
