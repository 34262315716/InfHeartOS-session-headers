---
name: animation-keyframes
description: Reads and edits object keyframe animation (actions, F-Curves, keyframes, interpolation) and moves the scene frame with structured tools instead of run_python. Load when the task mentions keyframes, animating or moving an object over time, timeline / frame range / fps, easing or interpolation, actions or F-Curves; loading unlocks get_animation_summary, get_keyframes, edit_keyframes and jump_to_frame.
compatibility: Blender 4.2+ with InfHeartOS built-in scene tools
allowed-tools: get_animation_summary get_keyframes edit_keyframes jump_to_frame get_objects_summary get_object_detail_summary verify_scene_contract get_clean_view3d_as_image run_python
metadata:
  display_name: Keyframe animation
  short_description: Read and edit keyframes, F-Curves and interpolation
  author: InfHeartOS
  category: animation
---

# Animation Keyframes

Inspect the existing animation, edit keyframes through the F-Curve API in one bounded batch, then scrub to verify.

## Tools unlocked by this Skill

- `get_animation_summary(object?, offset?, max_objects?)`: scene frame range / current frame / fps and, per animated object, the action name, F-Curve and keyframe counts, keyed frame range, data paths, NLA tracks and drivers.
- `get_keyframes(object, data_path?, max_keyframes?)`: every F-Curve of the object's action with `data_path`, array `index`, group, mute flag, modifier count and its keyframes (`frame`, `value`, `interpolation`). Rotation curves are marked `unit: radians`.
- `edit_keyframes(object, operations)`: 1-64 ordered operations in one undo step. `insert` writes keyframes without changing the object's current value and creates the action / F-Curve when missing; `remove` deletes keyframes at an exact `frame` or inside `frame_start`..`frame_end` (empty curves are removed); `set_interpolation` changes existing keyframes. The first failure stops the batch, keeps earlier operations (still one undo step) and names the failing index.
- `jump_to_frame(frame?, frame_start?, frame_end?)`: sets the current frame with a depsgraph evaluation and/or the scene range; `-1` keeps a value.

## Workflow

1. `get_animation_summary` to learn fps, frame range and which objects already animate; `get_object_detail_summary` for the current transform of the target.
2. `get_keyframes` for the object you will edit; note existing frames, data paths and interpolation so new keys blend with them.
3. Convert the request into frames and native units: seconds x fps = frame; degrees x pi / 180 = radians for `rotation_euler`; scale and location are plain floats in Blender units.
4. `edit_keyframes` once with the whole plan. Use `index: -1` with a 3-value list to key a full vector, or one `index` with a number for a single axis.
5. Verify: `get_keyframes` for structure, then `jump_to_frame` to two or three key frames and `get_clean_view3d_as_image` (or `verify_scene_contract` transform criteria) to confirm poses. Restore the frame the user was on when done.

## Rules

- Values are always native units; never send degrees into `rotation_euler`. Say the conversion you applied in your report.
- Keying a value at a frame does not move the object now; a subsequent `jump_to_frame` shows the result. Do not "fix" the current transform with scene edits unless the user asked for a static change.
- Prefer editing existing F-Curves over deleting and recreating them; keep the user's easing unless asked to change it.
- Object data animation (shape keys, camera focal length, light energy) and NLA / drivers are reported but not edited by these tools; use `run_python` for those and say so.
- Every batch is one undo step; a single Ctrl+Z reverts the whole batch.
