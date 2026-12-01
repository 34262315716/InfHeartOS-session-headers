# Prompt Optimizer Item Artwork

Installed image-mode subject covers:

- `single_character.png`
- `two_person_interaction.png`

Runtime assets use RGB PNGs up to 384 x 512, with optimized PNG compression
and a target maximum of 400 KiB per cover. Downsize larger sources with Lanczos;
never upscale a small preview. Keep full-resolution
masters outside the packaged asset directory. The regular gallery fills a 3:4 image area;
compact cards use a 4:5 area with centered cropping. Keep key pose details
inside the central safe area.

Additional installed covers:

- group_scene.png
- creatures_pets.png
- product_still_life.png
- architecture_space.png
- vehicles_machines.png
- environment_subject.png

All eight covers are 384 x 512 with a 3:4 aspect ratio, downsampled from
full-resolution generated masters. The single/double character covers and
eleven-character group poster retain the approved cartoon style. Architecture,
vehicles, environment, and the cat cover use photorealistic imagery. The product
cover shows a white Suzanne sculpture above a dark pedestal under a spotlight.
The five realistic covers replace the previous previews at the same filenames.

Image-mode attribute covers use high_detail.png, clean_silhouette.png,
accurate_proportions.png, expressive_faces.png, dynamic_poses.png,
clothing_accessories.png, material_textures.png, and color_depth.png.
These eight installed images follow the same 384 x 512 runtime budget.

Image-mode scene covers resolve interior_space.png, city_streets.png,
natural_landscape.png, scifi_space.png, ancient_setting.png,
daytime.png, night_scene.png, and rain_snow.png. Each environment
illustrates its item's example in catalogs/image.json; retain the same
portrait dimensions and runtime budget when installing generated masters.

The eight scene images currently use the generation result's native 192 x 256
previews without upscaling. They are distinct photorealistic environments;
larger hover previews can expose their limited resolution. Replace them with
higher-resolution masters at the same filenames when those become available.

Lighting covers use warm_light.png, cool_light.png, golden_hour.png,
volumetric_light.png, neon_light.png, soft_light.png, hard_light.png,
and backlight.png. Keep the same left-facing plaster bust across the series.
Center its head-and-base silhouette and retain enough surrounding space to
show the lighting mechanism. A long cast shadow must not displace the bust.

Style covers use anime.png, cartoon_style.png, cyberpunk.png,
photorealistic.png, cinematic.png, illustration.png, retro.png, and ink_wash.png.
All eight style covers use the same large faceted Suzanne monkey head,
turned toward frame-left in the approved three-quarter view. The sphere
and torus remain in the foreground at the lower left and lower right.
Camera, silhouette, object scale, and positions stay consistent; only
the rendering medium, materials, palette, and lighting change by style.
All eight installed style images are RGB 384 x 512 (3:4), within 400 KiB. Square source tiles retain their subject proportions with top and bottom background edge extension. Generated masters and replacement backups remain outside the packaged asset directory.

Composition covers use rule_of_thirds.png, centered_composition.png,
diagonal_composition.png, symmetrical_composition.png, close_up.png,
medium_shot.png, wide_angle.png, and top_down_view.png. Keep one white round
lighthouse with a red roof and a stone pier; change framing and viewpoint
to demonstrate each composition. Do not force off-center compositions to center.
Contact-sheet masters remain outside this folder; runtime covers are individual PNGs.
Composition reference lines are baked into the generated center, diagonal,
symmetry, framing, perspective, and overhead images. Rule-of-thirds uses a
clean source photograph and a precise UI grid at one-third and two-thirds
of the visible width and height, in regular cards, compact cards and previews.
This avoids unequal AI-generated divisions and adapts the grid to frame crops.
Only the rule-of-thirds image receives this overlay. The wide-angle cover
uses an obvious low, close viewpoint with large foreground paving and
strong near-to-far scale change. All ten replacements are exactly 384 x 512;
masters are split on exact cell boundaries without aspect-changing crops.
The all-category gallery retains catalog order, with each category contiguous.

Missing artwork falls back to the existing category cover. Reload the add-on
after installing artwork to clear the cached cover lookup. Do not replace the
shared role portraits: other cards and role views still use them.
