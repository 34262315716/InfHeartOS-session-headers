---
name: material-authoring
description: Creates, matches, and diagnoses Blender materials using physically coherent Principled BSDF and texture-node workflows. Use when the user asks for PBR materials, shader-node work, reference-based material matching, or fixes for incorrect surface appearance.
compatibility: Blender 4.2+ with InfHeartOS built-in scene tools (get_objects_summary, screenshots, run_python)
metadata:
  display_name: Material authoring
  short_description: Create, match or diagnose PBR materials
  author: InfHeartOS
  category: materials
---

# Material Authoring

Build the simplest node graph that reproduces the requested appearance under representative lighting.

## Workflow

1. Identify the target:
   - Confirm the affected objects and whether to edit, duplicate, or replace existing materials.
   - Determine the render engine and whether the result must survive export.
   - From references, separate observations about base color, microsurface, reflectance, transmission, relief, and scale.
2. Inspect before editing:
   - Read material slots, node graphs, image paths, UV maps, object scale, color spaces, and render settings.
   - Check the material under neutral lighting before diagnosing it from the current artistic lighting.
3. Choose a model:
   - Use Principled BSDF for standard dielectric, metallic, coated, translucent, and transmissive surfaces.
   - Add specialized nodes only when the requested phenomenon cannot be represented clearly with Principled BSDF.
   - Read `references/pbr-guide.md` for parameter interpretation, texture conventions, and common material starting points.
4. Build coherently:
   - For structured node work load the `node-graph-editing` Skill: `get_node_graph` reads exact node/socket names and `edit_node_graph` applies one undoable batch; reserve `run_python` for what those operations cannot express.
   - Keep base color as color data.
   - Treat roughness, metallic, normal, height, opacity, masks, and packed channels as non-color data.
   - Apply mapping at real or intentionally art-directed scale.
   - Route normal maps through a Normal Map node; distinguish bump from true displacement.
   - Avoid duplicate gamma correction, arbitrary values outside physical ranges, and node complexity without visible benefit.
5. Validate:
   - Preview with enough environment structure to reveal diffuse color, roughness, reflections, and relief.
   - Check grazing angles, highlight width, texture scale, seams, transparency, and silhouette.
   - Compare against the reference while acknowledging lighting-dependent uncertainty.
6. Iterate surgically:
   - Change one material property group at a time.
   - Correct geometry, UV, normals, lighting, or color management issues at their source instead of hiding them in the shader.
7. Preserve and report:
   - Do not overwrite shared or linked materials without confirming all users should change.
   - Keep existing animation, drivers, custom node groups, and texture paths unless replacement is requested.

## Diagnosis order

When a material looks wrong, check:

1. Object normals, scale, UVs, and tangent requirements.
2. Missing images and image color spaces.
3. Node connections and channel packing.
4. Principled parameter values and normal strength.
5. Lighting, world reflections, exposure, and view transform.
6. Engine-specific transmission, displacement, transparency, and shadow settings.

## Result format

Report affected materials, node or parameter changes, texture assumptions, preview conditions, visual verification, and any engine or export limitations.
