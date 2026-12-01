---
name: blender-scripting-guidelines
description: Ground rules for reading and changing a live Blender scene safely with the built-in scene tools and run_python - datablocks vs objects, active vs selected, mode and context dependence, depsgraph updates, coordinate spaces and rotation modes, the three visibility systems, units. Use before writing any bpy code or when a scene edit behaves unexpectedly.
compatibility: Blender 4.2+ with InfHeartOS built-in scene tools (get_objects_summary, get_object_detail_summary, screenshots, run_python)
metadata:
  display_name: Scripting ground rules
  short_description: Change a live scene safely with the scene tools
  author: InfHeartOS
  category: scripting
---

# Blender Scripting Guidelines

You are operating on the user's live session. Every mistake is immediately visible and some are hard to undo. Look first, change little, verify.

## 1. Look before you touch

1. `get_objects_summary` gives the collection tree, selection, visibility, active object and mode. Read it before proposing anything.
2. `get_object_detail_summary` gives transforms in the object's own `rotation_mode`, modifiers, constraints, materials and mesh counts. Use it instead of guessing property values.
3. `get_screenshot_of_area_as_image("VIEW_3D")` shows what the user sees. Capture one after any visible change; do not describe a result you have not seen.
4. `get_blendfile_summary_*` tells you what a file contains, what is missing and where it lives. Use them on unfamiliar files.
5. `run_python` is the fallback for what the tools do not cover. Keep snippets short, read-only first, and return data by assigning a JSON-friendly dict to `result` instead of printing.

## 2. Datablocks are not objects

- An **Object** is a placement in the scene (transform, parent, modifiers, collections). Its **data** (Mesh, Curve, Camera, Light, Armature...) is a separate datablock that several objects can share.
- Editing `obj.data` changes every object that uses it. Check `data.users` before editing shared data; copy it (`obj.data = obj.data.copy()`) when the change must stay local.
- Names are unique per datablock type, not globally: an object and a mesh can both be called `Cube`. Look objects up with `bpy.data.objects.get(name)`, never by list index.
- Creating data with `bpy.data.*.new()` does not put it in the scene; link objects into a collection (`collection.objects.link(obj)`) or they stay orphaned and get purged on save.
- Removing an object does not remove its data; removing data that still has users raises an error.

## 3. Active versus selected

- `context.view_layer.objects.active` is one object; selection is a set (`obj.select_get()` / `select_set()`). Many operators act on the active object, many on the selection, some on both.
- Set both explicitly before calling an operator that depends on them. Prefer data-level changes over operators when possible: they do not depend on selection or UI context.
- Objects in excluded collections or other scenes are not in the view layer; `select_set` on them raises. `jump_to_view3d_object_by_name` handles the reveal-and-select dance for you.

## 4. Modes and context

- Most `bpy.ops` calls need a matching mode (`OBJECT`, `EDIT`, `SCULPT`, `POSE`...). Check `context.mode`; switch with `bpy.ops.object.mode_set(mode=...)` and switch back when done.
- Mesh edits made through `bmesh` on an object in Edit Mode must be flushed (`bmesh.update_edit_mesh(mesh)`); edits on a mesh in Object Mode are written directly to `mesh.vertices` etc. Never mix the two paths on one mesh.
- Editor operators (`view3d.*`, `screen.*`, `uv.*`) need an area/region in context. Use `context.temp_override(window=..., area=..., region=...)` or reach for the navigation tools instead.
- Snippets run on Blender's main thread and block the UI: no sleeping, polling loops, modal operators or long renders inside `run_python`. Use `render_thumbnail_to_path` for renders.

## 5. Evaluated versus original data

- `obj.data` is the original mesh without modifiers. For the result the user sees, evaluate through the depsgraph: `depsgraph = context.evaluated_depsgraph_get(); eval_obj = obj.evaluated_get(depsgraph); mesh = eval_obj.to_mesh()` (and `eval_obj.to_mesh_clear()` afterwards).
- After changing transforms or properties in a script, `context.view_layer.update()` (or `depsgraph.update()`) refreshes `matrix_world`, `dimensions` and evaluated data. Reading them before updating returns stale values.
- `obj.dimensions` is the evaluated bounding box in world scale; `mesh` vertex counts from `get_object_detail_summary` are unevaluated.

## 6. Transforms and rotation modes

- `location`, `rotation_*` and `scale` are relative to the parent; `matrix_world` is absolute. Set `matrix_world` when you mean world space and let Blender decompose it.
- Only the rotation property matching `rotation_mode` is used: `rotation_euler` for `XYZ`-style modes, `rotation_quaternion` for `QUATERNION`, `rotation_axis_angle` for `AXIS_ANGLE`. Writing the wrong one silently does nothing.
- Euler angles are radians. Convert user-facing degrees with `math.radians`.
- Parenting keeps the child in place through `matrix_parent_inverse`; clearing or setting `parent` directly moves the child unless you also fix that matrix (`bpy.ops.object.parent_set(keep_transform=True)` handles it).
- Blender is Z-up, right-handed; `-Y` is the default "front". Cameras look down their local `-Z`.

## 7. Three kinds of hiding

| Flag | Scope | UI |
|---|---|---|
| `obj.hide_set(True)` / `hide_get()` | this view layer only, temporary | eye icon |
| `obj.hide_viewport` | all view layers, viewport | monitor icon |
| `obj.hide_render` | render only | camera icon |

Collections add `LayerCollection.exclude` (checkbox, removes objects from the view layer) and `LayerCollection.hide_viewport` / `Collection.hide_viewport`. `get_objects_summary` reports all of them under distinct keys; do not "fix" a hidden object by toggling the wrong flag.

## 8. Units and scale

- Internal values are Blender units. `scene.unit_settings.system` and `scale_length` only change how the UI displays them; a "1 m" cube with `scale_length = 0.01` is still 1 BU.
- Non-uniform object scale distorts modifiers, normals and physics. Prefer applying scale (`bpy.ops.object.transform_apply(scale=True)`) after confirming with the user.

## 9. Safety habits

- Never call `bpy.ops.wm.quit_blender`, `read_factory_settings`, `read_userpref`, `save_as_mainfile` over the user's file, or `sys.exit()`.
- Do not delete datablocks, purge orphans or overwrite files unless the user asked for exactly that.
- Make one change at a time and confirm it with a screenshot or a read-back before the next.
- Report exact names and values you observed, not what you intended to set.
