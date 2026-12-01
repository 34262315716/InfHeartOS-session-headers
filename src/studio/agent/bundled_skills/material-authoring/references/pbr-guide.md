# PBR material guide

Values below are starting regions, not exact presets. Judge the result under representative lighting and preserve intentional stylization.

## Principled interpretation

- **Base Color** describes diffuse or metallic reflectance color, not a baked lighting photograph.
- **Metallic** is usually near 0 for dielectrics and near 1 for conductive surfaces. Mixed values are useful for masks, dirt, transitions, or art direction, not as a default for every shiny object.
- **Roughness** controls reflection spread. It does not replace bump or surface-scale detail.
- **IOR** controls dielectric reflectance and refraction. Avoid using metallic merely to make a dielectric more reflective.
- **Coat** represents a separate clear layer such as automotive clearcoat or varnish.
- **Transmission** requires thickness, refraction context, and engine-compatible settings to read as glass or liquid.
- **Subsurface** depends on object scale and should be evaluated with physically meaningful geometry dimensions.
- **Emission** adds emitted radiance; it is not a substitute for brighter base color.

## Texture data

Typical color data:

- Base color or albedo.
- Emission color.

Typical non-color data:

- Roughness, metallic, specular level or IOR masks.
- Normal and height.
- Ambient occlusion.
- Opacity and material masks.
- Packed ORM/RMA channels.

Confirm packed-channel conventions instead of assuming them. Separate channels explicitly and document the mapping.

## Normal, bump, and displacement

- A tangent-space normal texture normally passes through a Normal Map node.
- A scalar height texture normally passes through a Bump node for shading-only relief.
- True displacement changes geometry and requires compatible material settings plus sufficient subdivision.
- Do not combine strong normal, bump, and displacement by default; establish the largest scale first, then add smaller detail.
- Verify normal texture orientation and tangent basis when imported content appears inverted.

## Common starting points

### Matte plastic

- Metallic: 0.
- Moderate to high roughness.
- Dielectric IOR.
- Subtle broad bump only when visible at the shot scale.

### Glossy plastic

- Metallic: 0.
- Lower roughness with a coherent highlight.
- Optional coat for a distinct clear finish.
- Avoid pure black base color if reflected shape must remain readable.

### Bare metal

- Metallic: 1.
- Base color represents the metal reflection tint.
- Roughness and micro-normal structure define polish, machining, or wear.
- The environment must contain shapes worth reflecting.

### Painted metal

Model the visible paint as a dielectric layer; use coat for a clear finish. Exposed chips may use a metallic mask.

### Glass

- Transmission near full for clear glass.
- Low roughness unless frosted.
- Plausible IOR and real thickness.
- Verify refraction, shadow, bounce, blend, and screen-space settings for the active engine.

### Fabric

- Metallic: 0.
- Relatively high roughness.
- Sheen where appropriate.
- Weave detail at a scale consistent with object dimensions; use geometry only when silhouette requires it.

### Ceramic

- Metallic: 0.
- Glazed ceramic uses a smoother dielectric surface or coat.
- Unglazed ceramic uses higher roughness and fine irregular bump.

### Wood

- Metallic: 0.
- Grain direction must follow the object construction.
- Use multi-scale variation: broad color, grain, pores, then optional finish coat.
- Avoid baking directional lighting into base color.

## Frequent failures

- **Too plastic:** roughness lacks variation, reflections lack structure, relief scale is wrong, or every surface uses the same IOR response.
- **Too metallic:** dielectric surface was made metallic to increase reflections.
- **Flat normal map:** wrong color space, bypassed Normal Map node, zero strength, missing UVs, or incorrect channel orientation.
- **Texture looks washed out:** non-color data decoded as color, duplicate color transform, exposure issue, or insufficient contrast in the source.
- **Glass is invisible or black:** no thickness or environment contrast, incompatible engine settings, insufficient transmission bounces, or normals face inward.
- **Material changes unexpectedly on export:** unsupported procedural nodes, unapplied mapping assumptions, missing image files, or target-engine shader differences.
