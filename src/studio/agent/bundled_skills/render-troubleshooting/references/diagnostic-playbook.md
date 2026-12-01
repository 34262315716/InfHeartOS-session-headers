# Render diagnostic playbook

## Empty, black, or transparent output

Check in this order:

1. Correct scene, active camera, frame, and view layer.
2. Render border, resolution percentage, transparent film, holdouts, and compositor output connection.
3. Collection and object render visibility, local-view assumptions, disabled modifiers, and camera clipping.
4. Lights, world strength, exposure, and whether the material depends on unavailable environment lighting.
5. Volume density, inverted normals, alpha, transmission, shadow mode, and engine-specific refraction settings.
6. Sequencer or compositor replacing the Render Layers result.

A transparent background can be correct while the subject is still expected to render. Inspect alpha and RGB separately when possible.

## Missing or wrong objects

- Verify the intended scene and view layer.
- Compare viewport and render visibility for objects, collections, particle systems, Geometry Nodes, and modifiers.
- Check dependency on frame number, drivers, constraints, simulation caches, and render-time subdivision.
- Check camera clipping and objects positioned behind the camera.
- For linked data, verify libraries and overrides resolve in the render environment.

## Missing, pink, black, or incorrect materials

- Resolve missing image, library, volume, and cache paths.
- Verify material slots and face material indices.
- Check image color spaces and packed channels.
- Inspect normals, UV maps, generated coordinates, object scale, tangent requirements, and unapplied mapping assumptions.
- Verify engine compatibility for procedural nodes, displacement, transmission, blend modes, and shadows.
- Check whether color management or compositor transforms explain the mismatch.

Use the `material-authoring` workflow when the root cause is inside the shader rather than the render configuration.

## Noise and fireflies

Identify the noisy component before changing settings:

- Direct versus indirect illumination.
- Glossy, transmission, volume, shadow, or ambient occlusion.
- Small bright emitters or tiny light sources.
- Caustic paths and nearly specular roughness.
- Displacement or normal detail producing unstable highlights.

Possible remedies, chosen from evidence:

- Increase the size or improve placement of important lights.
- Use adaptive sampling and a suitable noise threshold.
- Enable and validate denoising.
- Adjust bounce limits or caustic behavior.
- Use restrained indirect-light clamping when isolated extreme paths cause fireflies; verify it does not flatten highlights.
- Increase samples only after the noisy path is understood.

## Jagged edges, flicker, and shadow artifacts

- Check render scale, pixel filter, temporal sampling, motion blur, and transparency.
- Inspect coplanar surfaces, z-fighting, shadow bias, contact shadows, and insufficient light size.
- For animation, compare adjacent frames and validate simulation caches, deformation, topology changes, and denoiser stability.
- Inspect thin geometry and alpha textures at final pixel size.

## Displacement and geometry artifacts

- Verify mesh scale, subdivision, displacement method, midlevel, strength, and texture color space.
- Distinguish bump-only shading from true displacement.
- Inspect modifier order and whether render subdivision differs from viewport subdivision.
- Check bounds and clipping when geometry expands substantially.

## Slow render or high memory use

Measure or isolate:

- Geometry after modifiers, subdivision, particles, hair, and Geometry Nodes evaluation.
- Texture count, dimensions, bit depth, UDIM tiles, and duplication.
- Volumes, motion blur, depth of field, displacement, and compositing.
- Sample count, light bounces, tile or scheduling behavior, persistent data, and denoising.
- CPU/GPU device selection, supported features, and out-of-memory fallback.

Use representative crops carefully: a crop may omit expensive geometry, lights, or effects and understate total cost.

Optimize the dominant resource. Do not lower every quality setting simultaneously.

## Crash, hang, or device error

- Preserve the exact error output.
- Determine whether failure occurs during dependency evaluation, kernel compilation, geometry upload, sampling, denoising, compositing, or output writing.
- Test a lower-cost copy or temporary settings change without overwriting the working file.
- Check device availability and memory pressure.
- Isolate recently added assets, modifiers, shaders, volumes, or compositor nodes.
- Avoid repeated identical full renders after a deterministic crash.

## Viewport and final render mismatch

- Compare render engine and feature level.
- Check viewport-only lights/world, scene lights/world toggles, render visibility, subdivision levels, particle percentages, and modifier visibility.
- Compare color management, exposure, compositor, sequencer, denoising, transparency, and render-time caches.
- Check camera view versus free viewport perspective.
