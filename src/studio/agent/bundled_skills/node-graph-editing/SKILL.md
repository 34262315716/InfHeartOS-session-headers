---
name: node-graph-editing
description: Inspects and edits Blender node trees (material shaders, world, compositor, light nodes, node groups incl. geometry nodes) with structured tools instead of run_python. Load when the task mentions shader/material nodes, node links or sockets, Principled BSDF inputs, texture nodes, the compositor, world/HDRI nodes, or geometry node groups; loading unlocks get_node_graph and edit_node_graph.
compatibility: Blender 4.2+ with InfHeartOS built-in scene tools
allowed-tools: get_node_graph edit_node_graph get_objects_summary get_object_detail_summary search_scene_entities verify_scene_contract get_clean_view3d_as_image run_python
metadata:
  display_name: Node editing
  short_description: Inspect and edit shader, world and compositor nodes
  author: InfHeartOS
  category: nodes
---

# Node Graph Editing

Read the graph first, then send one bounded batch of edits; verify visually afterwards.

## Tools unlocked by this Skill

- `get_node_graph(kind, name?, node?, offset?, max_nodes?)`: nodes (type = `bl_idname`, label, location, input sockets with index / type / linked / unlinked default value, outputs, node-specific properties) and links. Large trees page through `next_offset`; pass `node` to read one node in full.
- `edit_node_graph(kind, name?, operations)`: 1-64 ordered operations in one undo step. Operations run in order, so a node created by `add_node` can be used by later operations through its `name`. On the first failing operation the earlier ones stay applied (still one undo step); the error names the failing index.

`kind` selects the tree: `material` (name = material), `world` (name optional, defaults to the scene world), `compositor`, `light` (name = light data), `group` (name = node group; geometry node groups live here too).

## Workflow

1. Locate the target datablock: `get_objects_summary` / `get_object_detail_summary` give material slot names; `search_scene_entities` finds materials, node groups and images by name.
2. `get_node_graph` the tree. Note exact node names, socket indexes when names repeat (Math and Mix nodes have several inputs called `Value`/`A`/`B`), and which inputs are already linked.
3. Plan the smallest batch: create nodes, set their properties (for example `operation`, `blend_type`, `data_type`, `image`, `node_tree`), set unlinked input defaults, then link. Prefer editing the existing graph over rebuilding it.
4. `edit_node_graph` once. Read `applied` and `error`; when an error is reported, fix only that operation and resend the remaining ones.
5. Verify: `get_node_graph` again for structure, and `get_clean_view3d_as_image` in Material Preview / Rendered shading or a render thumbnail for appearance. Use `verify_scene_contract` for object-level acceptance criteria.

## Operation reference

- `add_node`: `type` is the exact `bl_idname` (`ShaderNodeTexImage`, `ShaderNodeMath`, `ShaderNodeMix`, `ShaderNodeMapping`, `ShaderNodeTexCoord`, `ShaderNodeValToRGB`, `ShaderNodeBsdfPrincipled`, `ShaderNodeOutputMaterial`, `ShaderNodeGroup`, `CompositorNodeBlur`, `GeometryNodeTransform`, `NodeFrame`, `NodeReroute` ...). Optional `name` (must be unused), `label`, `location` `[x, y]`.
- `remove_node`: deletes the node and every link attached to it.
- `set_inputs`: `{"Base Color": [0.8, 0.1, 0.1, 1.0], "Roughness": 0.35, "2": 1.5}`. Keys are socket names or indexes as strings. Values: number, integer, boolean, string, `[x, y, z]` vector, `[r, g, b]` or `[r, g, b, a]` color (linear, 0-1), or a datablock name for Object / Image / Collection / Material sockets. Linked inputs must be unlinked first; Shader / Geometry sockets can only be linked.
- `set_properties`: node-specific RNA properties by identifier, enum values by identifier (`{"operation": "MULTIPLY"}`, `{"data_type": "RGBA", "blend_type": "MIX"}`, `{"image": "wood_albedo.png"}`, `{"node_tree": "MyGroup"}`). `get_node_graph` lists the editable identifiers under `properties`; base node fields (name, label, location, mute) are not set this way.
- `link`: `from_node` + `from_socket` (output) to `to_node` + `to_socket` (input). Linking into an occupied single input replaces the old link; the result lists what was replaced.
- `unlink`: `to_node` + `to_socket` removes the link into that input; `from_node` + `from_socket` removes every link leaving that output.

## Rules

- Never guess socket names: when the same name appears more than once, use the index shown by `get_node_graph`.
- Colors and vectors are lists, not strings. Colors use linear RGB in 0-1 plus optional alpha.
- Images must already exist in `bpy.data.images`; loading a file from disk is a separate step (`run_python` with `bpy.data.images.load`).
- Enabling `use_nodes` on a material / world / light happens automatically when editing; the result reports `use_nodes_enabled`.
- Every batch is one undo step; if the user dislikes the result, one Ctrl+Z reverts the whole batch.
- Fall back to `run_python` only for work these operations cannot express (node group interfaces, frames layout, drivers).
