# Scene audit checklist

Use only the sections relevant to the user's goal. Thresholds are signals for investigation, not universal defects.

## Structure and datablocks

- Confirm scene units and scale match the intended output.
- Look for ambiguous default names, duplicate suffix chains, empty collections, unexpected hidden objects, and objects outside their intended collections.
- Identify linked or library-overridden data before proposing edits.
- Report missing external images, fonts, caches, libraries, or volume files.
- Treat orphaned datablocks as candidates, not safe-to-delete items.

## Objects and transforms

- Check unexpected non-zero rotation, non-unit scale, negative scale, extreme dimensions, and origins far from geometry.
- Do not recommend applying transforms blindly: it can affect modifiers, constraints, animation, children, normals, and export behavior.
- Check duplicate objects and shared mesh data separately; shared data may be intentional instancing.
- Check viewport/render visibility mismatches and disabled collections.

## Mesh quality

- Inspect non-manifold edges, boundary edges where a closed mesh is expected, loose vertices or edges, zero-area faces, zero-length edges, duplicate vertices, internal faces, and inconsistent normals.
- Check N-gons only when deformation, subdivision, baking, or export makes them risky.
- Check very thin triangles, extreme poles, and dense topology where they cause shading or performance problems.
- Preserve shape keys, UV layers, vertex colors, custom split normals, material indices, and vertex groups during repairs.

When dedicated mesh inspection tools are unavailable, a read-only Blender Python check may use a temporary `bmesh` copied from the mesh. Avoid entering Edit Mode or changing selection merely to inspect topology.

## Materials and images

- Identify empty material slots, duplicate materials, missing image nodes, non-color data using a color transform intended for color images, and displacement without compatible render settings.
- Check whether transparent materials have suitable blend/shadow behavior for the active render engine.
- Flag oversized images only relative to expected screen size or texel density.
- Do not consolidate similar materials when animation, drivers, library links, or intentional variants are present.

## Performance

- Record evaluated polygon counts when modifiers materially increase complexity.
- Inspect high subdivision levels, dense Geometry Nodes output, large particle or hair systems, volumetrics, displacement, and excessive light bounces.
- Distinguish viewport performance from final-render performance.
- Prefer evidence from scene statistics or a small representative test over arbitrary numeric limits.

## Camera, lighting, and render

- Verify an active camera exists when rendering is expected.
- Check camera clipping, focal length, resolution, aspect ratio, frame range, render engine, color management, samples, denoising, output format, and output path.
- Check lights disabled for render, hidden emissive objects, missing worlds, and unexpectedly strong exposure.
- Never start an expensive final render as an audit step; use a small preview when needed.

## Delivery-specific additions

For game export, also check transforms, real-world scale, triangulation policy, UV maps, material compatibility, texture paths, armature hierarchy, and animation ranges.

For still rendering, prioritize camera, shading, lighting, color management, sampling, and output settings.

For animation, prioritize frame range, dependencies, constraints, simulation caches, interpolation, and render visibility over time.
