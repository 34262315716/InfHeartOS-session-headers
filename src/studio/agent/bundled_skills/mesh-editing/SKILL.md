---
name: mesh-editing
description: Object-level mesh operations with a structured, undoable tool instead of run_python - apply modifiers, join objects, set origins, apply transforms, smooth or flat shading, convert curves or text to meshes, recalculate normals and merge vertices. Load when the task mentions applying or baking modifiers, joining or merging objects, origin or pivot placement, applying scale or rotation, shading, converting to mesh, flipped normals or duplicate vertices; loading unlocks edit_mesh_objects.
compatibility: Blender 4.2+ with InfHeartOS built-in scene tools
allowed-tools: edit_mesh_objects preview_scene_changes apply_scene_changes get_objects_summary get_object_detail_summary verify_scene_contract get_clean_view3d_as_image run_python
metadata:
  display_name: Mesh editing
  short_description: Apply modifiers, join, separate and clean meshes
  author: InfHeartOS
  category: modeling
---

# Mesh Editing

Inspect the object first, then send one bounded batch; every batch is one undo step.

## Tool unlocked by this Skill

- `edit_mesh_objects(operations)`: 1-32 ordered operations. Each names the target `object`; the first failing operation stops the batch, earlier ones stay applied (still one undo step) and the error names the index.

| op | fields | notes |
| --- | --- | --- |
| `apply_modifier` | `name` | Modifier must exist on the object |
| `apply_all_modifiers` | – | In stack order |
| `join` | `objects` | Others merge into `object`, which keeps its name, origin and materials; same object type only |
| `set_origin` | `mode`, `center?` | `GEOMETRY`, `CURSOR`, `CENTER_OF_MASS`, `CENTER_OF_VOLUME`, or `GEOMETRY_TO_ORIGIN` (moves the mesh, keeps the origin); `center` = `MEDIAN` / `BOUNDS` |
| `apply_transform` | `location?`, `rotation?`, `scale?` | Defaults all true; refused for animated or constrained objects |
| `shade_smooth` | `smooth?`, `auto_smooth_angle_degrees?` | Angle adds the Smooth by Angle modifier |
| `convert_to_mesh` | `keep_original?` | Curves, text, surfaces, metaballs |
| `recalculate_normals` | `inside?` | bmesh recalculation, no mode switch |
| `merge_by_distance` | `distance?` | Default 0.0001; result reports vertex counts |

## Workflow

1. `get_object_detail_summary` for the target: type, mode, modifiers, animation, constraints, vertex count.
2. Plan the batch in dependency order (for example `apply_transform` before `join`, `merge_by_distance` before `recalculate_normals`).
3. `edit_mesh_objects` once; read `applied` and `error`, fix only the failing operation and resend the rest.
4. Verify with `get_object_detail_summary` (counts, remaining modifiers) and `get_clean_view3d_as_image`; use `verify_scene_contract` for acceptance criteria.

## Rules

- Objects must be in Object mode and inside the current view layer; leave Edit mode first (`run_python` `bpy.ops.object.mode_set`) and say so.
- Booleans, mirrors, arrays, decimation: add the modifier with `apply_scene_changes` (`add_modifier`), then `apply_modifier` here. Do not rebuild geometry by hand.
- Joining keeps the target's data-block; other objects disappear. Ask before joining objects the user may still need separately.
- One Ctrl+Z reverts the whole batch; mention that when reporting destructive results.
- Anything not listed (edit-mode selections, UV work, sculpt) remains `run_python` territory - state that explicitly.
