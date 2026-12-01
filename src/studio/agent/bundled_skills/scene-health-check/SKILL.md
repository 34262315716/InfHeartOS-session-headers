---
name: scene-health-check
description: Audits a Blender scene for structural, transform, geometry, shading, performance, and delivery problems, then optionally applies confirmed repairs. Use when the user asks to inspect, clean, optimize, validate, or troubleshoot the current scene.
compatibility: Blender 4.2+ with InfHeartOS built-in scene tools (get_objects_summary, screenshots, run_python)
metadata:
  display_name: Scene health check
  short_description: Check structure, transforms, geometry, materials and performance
  author: InfHeartOS
  category: scene-management
---

# Scene Health Check

Audit first. Do not modify the scene unless the user explicitly asks for repairs.

## Workflow

1. Establish the target:
   - Determine whether the request covers the whole scene, selected objects, or a collection.
   - Ask one focused question only when the scope or delivery target materially changes the checks.
2. Inspect before reasoning:
   - Use available Blender tools to collect scene, object, material, collection, and render information.
   - Prefer dedicated inspection tools. Use Blender Python only for checks the available tools cannot perform.
   - Capture a viewport screenshot when visual evidence helps distinguish intentional content from defects.
3. Run relevant checks:
   - Scene organization and naming.
   - Object transforms, origins, dimensions, visibility, and duplicate data.
   - Mesh topology, normals, loose geometry, non-manifold edges, and degenerate faces.
   - Materials, missing images, unused slots, and unsupported or unnecessarily complex nodes.
   - Performance risks such as extreme polygon counts, dense modifiers, subdivisions, and oversized textures.
   - Cameras, lights, render settings, units, frame range, and output path when relevant.
   - Read `references/checklist.md` when detailed criteria or Blender Python inspection guidance is needed.
4. Separate evidence from interpretation:
   - Report the affected datablock or object name, observed value, and why it matters.
   - Do not label intentional non-uniform scale, hidden helpers, linked data, or unused assets as errors without context.
5. Rank findings:
   - **Blocker**: likely prevents render, export, save, or correct evaluation.
   - **Warning**: likely causes quality, consistency, or performance problems.
   - **Info**: cleanup opportunity with no immediate failure.
6. Repair only when requested:
   - Explain destructive or appearance-changing repairs before applying them.
   - Preserve linked data, shape keys, modifiers, UVs, animation, and custom normals unless the requested repair requires changing them.
   - Make small, reversible groups of changes and verify each group.
7. Verify:
   - Re-run the affected checks.
   - Use a screenshot or test render for visual changes.
   - Do not claim a problem is fixed without observing the resulting state.

## Repair safety

Require confirmation before deleting objects or datablocks, purging orphans, applying modifiers or transforms, merging vertices, changing units, packing files, or overwriting output.

Never save over the user's file unless explicitly requested.

## Result format

Return:

1. Scope and checks performed.
2. Findings grouped by severity, with object or datablock names.
3. Repairs applied, if any.
4. Verification evidence.
5. Remaining risks or checks blocked by unavailable tools.
