---
name: scene-replication
description: Recreates a cinematic or memorable scene only when the user explicitly asks to replicate or rebuild that scene from a brief or reference. Use the full image-splitting, Tripo-asset, and Blender-placement workflow for that request; do not trigger from an arbitrary reference image or ordinary modeling task.
compatibility: Blender 5.0+ with InfHeartOS image/model generation tools and native asset import enabled
metadata:
  display_name: Scene replication
  short_description: Recreate a memorable shot when asked to
  author: InfHeartOS
  category: reference-recreation
---

# AI 名场面复刻

把用户描述的名场面转成可编辑、可追溯、可对比的 Blender 场景。流程不是“先搭一个大概的白盒”，而是先锁定二维视觉目标，再为每个可见元素建立独立图像参考，最后优先使用 Tripo 图生 3D 生成资产并按参考构图摆放。

## Required sequence

1. **Interpret the brief**
   - Identify the moment, subject, setting, era, camera angle, lens feel, lighting, color language, depth layers, and must-match relationships.
   - If a user reference already exists, use it as the visual target; do not generate a replacement image without a reason.
   - Record unresolved geometry, scale, and occlusion assumptions.
2. **Create the scene image**
   - When no adequate reference exists, use the registered `generate_image` tool with the user's brief and an explicit composition prompt.
   - Preserve the image as the scene reference; do not treat generated pixels as hidden geometry proof.
   - Put reference boards and non-rendering guides in `WORLD_REPLICA_<id>/00_REFERENCE`.
3. **Split visible elements**
   - Build an asset catalog from the scene image: hero subjects, structural elements, props, vegetation, vehicles, and background anchors.
   - Produce one focused image per required element. Prefer clean crops with consistent orientation, enough context for scale, and a neutral or transparent background when the generator supports it.
   - Record each crop's source image, bounding region, intended scale, depth layer, priority, and reuse policy.
4. **Generate Tripo assets**
   - Use the registered `generate_model` image-to-3D tool for every visible asset that materially affects the shot whenever a suitable crop exists.
   - Submit one representative asset first, inspect its import quality, then continue with the approved batch. Keep task IDs, source crop paths, model choice, and generation status.
   - Do not claim a model exists until its task succeeds and the output file is available.
   - Basic primitives are allowed only for invisible helpers, collision/debug guides, or a temporary layout proxy. They must never silently replace a visible asset that should have been sent to Tripo; report every fallback.
5. **Import and place**
   - Load successful model tasks through InfHeartOS's native asset loader so source metadata is retained.
   - Keep unique sources in `30_ASSET_SOURCES` and placed copies/instances in `31_ASSET_INSTANCES`.
   - Match the reference camera first, then solve scale, depth ordering, ground contact, orientation, overlap, and silhouette. Preserve unrelated user collections.
6. **Compare and validate**
   - Render a low-cost comparison from the reference camera and at least one inspection view.
   - Check composition, screen-space proportions, subject hierarchy, occlusion, contact, lighting direction, material readability, asset provenance, and editability.
   - Make only evidence-backed corrections and report deviations that cannot be solved from the available references.

## Hard rules

- Tripo generation is the default for visible 3D assets; primitive modeling is the exception and must be justified.
- Never bypass image or model generation permission gates, upload approval, budget limits, or file overwrite confirmation.
- Do not use a preview image as a substitute for a successful 3D model output.
- Do not delete or overwrite the user's scene. Build in an isolated root collection and keep source assets editable.
- If a crop is ambiguous, ask for one focused decision or record the ambiguity; do not invent hidden geometry as fact.

## Result contract

Return the scene reference, element catalog, crop-to-task mapping, successful and failed Tripo task IDs, imported/reused asset list, placement method, comparison previews, quality findings, assumptions, and rollback path.
