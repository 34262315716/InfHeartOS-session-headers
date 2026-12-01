---
name: render-troubleshooting
description: Diagnoses Blender render failures and visual artifacts using a minimal reproducible preview and evidence-driven decision tree. Use for black or empty renders, noise, fireflies, missing materials, transparency issues, crashes, device errors, slow renders, or viewport-to-render mismatches.
compatibility: Blender 4.2+ with InfHeartOS built-in scene tools (get_objects_summary, screenshots, run_python)
metadata:
  display_name: Render troubleshooting
  short_description: Find why a render fails or shows artifacts
  author: InfHeartOS
  category: diagnostics
---

# Render Troubleshooting

Diagnose before tuning. Change one cause category at a time and preserve the user's intended look.

## Workflow

1. Capture the symptom:
   - Record the render engine, Blender version when available, frame, camera, resolution, device, output format, and exact error text.
   - Distinguish render failure, incorrect image, excessive time, and excessive memory.
   - Compare viewport, rendered viewport, and final render only when the distinction matters.
2. Inspect state:
   - Check active camera, scene and view layer, object and collection render visibility, lights, world, compositor, sequencer, render border, output path, and color management.
   - Verify external images, volumes, libraries, caches, and linked assets are available.
3. Reduce cost, not meaning:
   - Reproduce at lower resolution and samples while keeping the same engine, camera, view layer, material path, and relevant effects.
   - Do not switch engines or rebuild materials merely to make the symptom disappear.
4. Follow the matching branch:
   - Empty, black, transparent, or wrong camera.
   - Missing or incorrect objects, materials, textures, lighting, or color.
   - Noise, fireflies, aliasing, shadow, transparency, displacement, or compositing artifacts.
   - Slow render, excessive memory, device failure, crash, or hang.
   - Read `references/diagnostic-playbook.md` for branch-specific checks.
5. Form and test one hypothesis:
   - State the evidence and smallest safe test.
   - Apply a temporary or reversible test first.
   - Observe the preview and retain the change only if it addresses the symptom without unacceptable side effects.
6. Restore quality:
   - After identifying the cause, choose production settings based on the scene rather than preserving diagnostic reductions.
   - Re-test a representative crop or frame before launching a full render.
7. Report:
   - Separate confirmed cause, contributing factors, and untested possibilities.
   - Include settings changed and how the result was verified.

## Safety

Do not purge data, overwrite outputs, permanently disable scene features, clear simulation caches, switch render engines, or save over the current file without explicit approval.

Do not respond to noise by blindly increasing samples. First identify whether the dominant source is lighting, indirect illumination, volumes, transmission, caustics, geometry, or denoising.

## Result format

Return the symptom, confirmed cause or leading hypothesis, evidence, minimal fix, verification result, and any production-quality tradeoffs.
