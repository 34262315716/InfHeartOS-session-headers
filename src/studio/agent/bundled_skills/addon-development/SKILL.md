---
name: addon-development
description: Develops and debugs Blender add-ons and extensions from inside the running Blender. Scaffolds new add-ons, edits source in the bound coding workspace, hot-reloads with reload_addon, and verifies behavior with run_python. Use when the user asks to create, modify, fix, package, or migrate a Blender add-on or extension, or mentions bl_info, blender_manifest.toml, operators, panels, PropertyGroups, keymaps, or add-on registration errors.
compatibility: Blender 4.2+ for extensions (legacy add-ons 4.0+); requires a bound coding workspace and the built-in coding tools
metadata:
  display_name: Add-on development
  short_description: Build and debug Blender add-ons in the running Blender
  author: InfHeartOS
  category: development
---

# Blender Add-on Development

Iterate on add-on source code in the bound workspace, hot-reload it into the running Blender, and prove every change with an in-Blender check. Never claim an edit works without reloading and verifying.

## Prerequisites

1. A coding workspace must be bound to this session. Calling a file or shell tool without one automatically shows the user a bind-workspace dialog, and once they pick a directory the original call continues by itself - so just proceed with the tool call; do not stop to ask for binding first. If the result says the user declined to bind, do not retry automatically: explain what you need the directory for and let them bind manually (Agent panel -> status dot -> Coding Workspace). If it says the request timed out, you may retry once to show the dialog again.
2. Locate the target add-on before editing:
   - `list_addons` shows installed modules and enabled state. Extensions appear as `bl_ext.<repository>.<id>`; legacy add-ons appear under their plain module name.
   - Match the installed module to the workspace: `run_python` with `addon_utils.modules()` and compare each module's `__file__` against the workspace path (read `references/verification.md` for the snippet).
   - If the workspace is not where Blender loads the module from, say so and agree on a sync/install step with the user before editing; do not silently edit files Blender never loads.
3. Never target this agent's own host add-on. `reload_addon` refuses it by design; treat that refusal as final, not as an obstacle to work around.

## Development loop

Follow this cycle for every change, keeping each iteration small:

1. Orient: `glob_files` / `grep_files` to map the add-on; `read_file` every file you intend to change. Find `register()` / `unregister()` first; they explain the add-on's structure.
2. Edit: `edit_file` for targeted changes, `write_file` for new files. Heed the python syntax warning appended to results; fix it before proceeding.
3. Reload: `reload_addon` with the exact module name from `list_addons`. A traceback in the result is your bug report; read it bottom-up.
4. Verify: `run_python` to confirm the change actually took effect - registration present, operator poll/run, property values (recipes in `references/verification.md`). Keep snippets short and non-blocking; they run on Blender's main thread and freeze the UI.
5. Report the verified evidence, then continue to the next change.

For scene-independent logic (parsers, math, IO), prefer `run_command` with the system Python or a headless Blender over testing in the user's live session. If the project is a git repo, commit checkpoints with `run_command` when the user asks for it.

## Creating a new add-on

Default to the Extensions format (`blender_manifest.toml`, Blender 4.2+); use legacy `bl_info` only when the user needs pre-4.2 support. When the user explicitly asks to scaffold a new add-on, read `references/addon-architecture.md` for the manifest field rules, file layout, and registration pattern - several manifest fields have validator traps. Existing-code review or explanation may skip it.

Minimum viable scaffold: `blender_manifest.toml` (or `bl_info`), `__init__.py` with `register()` / `unregister()` via `bpy.utils.register_classes_factory`, and submodules for operators/panels/properties as the add-on grows. Install and enable it once (see `references/verification.md`), then continue with the normal development loop.

## Hard rules

These are the highest-frequency Blender API mistakes; violating any of them produces bugs that pass a reload but fail later. Full explanations and wrong/right code are in `references/api-pitfalls.md` - read it before writing operators, properties, or mesh code.

1. Declare operator/PropertyGroup properties as annotations (`name: bpy.props.X(...)`), never assignments.
2. Register PropertyGroups before classes that reference them; delete bound properties (`del bpy.types.Scene.x`) before unregistering their PropertyGroup; unregister in reverse order.
3. Operate on `bpy.data` (or `bmesh` / `foreach_get/set`) in loops, not `bpy.ops`; each `bpy.ops` call re-evaluates the depsgraph.
4. `execute()` returns `{'FINISHED'}` / `{'CANCELLED'}`, never a bool; pair `self.report({'ERROR'}, ...)` with `{'CANCELLED'}`.
5. Keep `poll()` O(1); it runs on every UI redraw.
6. `bmesh.new()` requires `bm.free()`; `bmesh.from_edit_mesh()` must not be freed and needs `bmesh.update_edit_mesh()`.
7. Use `context.temp_override(...)` for context overrides; the dict-argument form was removed in Blender 4.x.
8. Never touch `bpy` from background threads; marshal through `bpy.app.timers` instead.
9. App handlers that must survive file loads need `@bpy.app.handlers.persistent`; remove handlers and keymaps in `unregister()`.
10. In extensions, use relative imports and `__package__` for preferences access; never hardcode the module name or write into the extension's own directory.

## Result format

Report: files changed (workspace-relative), reload result, the verification evidence from `run_python` (not assumptions), remaining risks or untested paths, and - for new add-ons - how the user can find it in the UI.
