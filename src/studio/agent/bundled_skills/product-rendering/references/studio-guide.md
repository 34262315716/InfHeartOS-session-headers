# Product studio guide

## Camera

- Start with a normal-to-short-telephoto perspective for most packshots, then adjust to the product and reference.
- Match the final aspect ratio from the first preview; framing at a different ratio hides composition problems.
- Use camera distance to frame after choosing a perspective that preserves the desired proportions.
- Use depth of field only when it supports the brief. Verify the brand mark and defining features remain legible.
- For orthographic-looking catalog work, use a long focal length or orthographic camera deliberately rather than flattening perspective accidentally.

## Lighting roles

### Key

The key defines the dominant highlight and form. Begin with one large area light placed to create a readable gradient across the primary surfaces.

### Fill

Fill controls contrast. Keep it weaker than the key unless the brief calls for flat catalog lighting. A world contribution or reflector card can be preferable to another obvious highlight.

### Rim and separation

Use rim light to separate dark edges or transparent forms from the background. Keep it subordinate to the product shape and avoid clipping narrow edges.

### Reflection cards

Glossy products reflect shapes more than they appear to receive direct illumination. Large emissive planes or area lights can create intentional reflection bands. Ensure cards do not appear to the camera unless intended.

## Common material-lighting pairings

- **Glossy dark plastic:** broad vertical highlight, controlled fill, slightly brighter background.
- **Brushed metal:** elongated reflection, tangent-aware anisotropy, enough roughness to show the brushing direction.
- **Glass:** back or edge separation, visible environment structure, sufficient transmission bounces, and a background that reveals the silhouette.
- **Matte paper or ceramic:** large soft key, subtle fill, restrained specular response, contact shadow.
- **Polished metal:** build a readable environment around the object; increasing light intensity alone will not create useful reflections.

## Background and grounding

- A curved sweep avoids an accidental horizon for catalog work.
- A horizon can be intentional for lifestyle or architectural staging.
- Match floor roughness and light size to the desired contact-shadow softness.
- Check for z-fighting, floating products, and dark ambient-occlusion halos.
- For transparent output, verify the product still has useful reflections and edge separation without a visible world.

## Preview strategy

Use a representative but inexpensive preview:

- Final aspect ratio.
- Reduced resolution percentage.
- Moderate samples with denoising when appropriate.
- The intended color management and exposure.
- Final displacement or subdivision only when it changes silhouette or highlight flow.

Inspect in this order:

1. Silhouette and framing.
2. Perspective and product proportions.
3. Exposure and value separation.
4. Highlight placement and clipping.
5. Material identity.
6. Contact and background.
7. Noise, fireflies, and technical artifacts.

## Engine considerations

- Do not silently switch render engines; materials and appearance can change.
- In Cycles, balance samples, denoising, bounce limits, caustics, and clamp settings based on observed noise.
- In Eevee, verify screen-space or ray-traced effects, shadow quality, transparency, thickness, and reflection behavior in the installed Blender version.
- Treat color management as part of the look. Record changes to view transform, look, exposure, or gamma.
