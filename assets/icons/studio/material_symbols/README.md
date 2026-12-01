# Material Symbols Rounded

These glyphs are the official Google **Material Symbols Rounded**, filled
(`FILL=1`), weight 400, grade 0, optical size 24. They are distributed under
the Apache License, Version 2.0; see `LICENSE`.

The account menu and recognition dropper use **Material Symbols Outlined**
with the same FILL=1, weight 400, grade 0 and optical size 24 parameters.
Their exact source family is recorded per icon in `manifest.json`.

- Upstream: https://github.com/google/material-design-icons
- Browser: https://fonts.google.com/icons
- Official downloads: https://fonts.gstatic.com/s/i/short-term/release/materialsymbolsrounded/

`sources/` retains the exact downloaded SVG bytes. `manifest.json` records
each official source URL and the source/PNG SHA-256 hashes. The generated
96 x 96 RGBA textures are white with transparent backgrounds for the shared
TexturePool renderer to tint. They use a uniform 4x scale of the official 24px
viewBox, retaining the original optical padding and aspect ratio. Short glyphs
such as the more-menu dots are never enlarged to fill their own alpha bounds.

Regenerate from the retained sources offline:

```console
python tools/build_material_symbols.py
```

Updating official sources is explicit: add `--download`. Pillow and CairoSVG
are build-time dependencies only; the installed add-on requires neither.

Semantic action names live in `src/studio/gui/material_symbols.py`. The cover
and image actions deliberately share the image glyph because both describe
image media. Distinct navigation and layout actions have distinct glyphs.

The 7 update-flow icons (`system_update_alt`, `download`, `verified_user`,
`deployed_code`, `restart_alt`, `content_copy`, and `save`) were rasterized
with the resvg fallback because Cairo was unavailable on the build host. The
`--only` option merges rasterized records into the existing manifest.
The navigation rail's `vrpano` (world environment) and `invert_colors` (color
calibration) were added the same way with `--download --only`, also through
the resvg fallback, as was `visibility_off` for hiding the card tray.

The `mail/` profile contains the separate Rounded, FILL=1, weight-500 mail
icons approved for the mailbox. It has its own retained sources and manifest;
the same Apache-2.0 `LICENSE` applies. Rebuild only that profile with
`python tools/build_material_symbols.py --profile mail` (add `--download`
only to refresh its official sources). These keys never change the existing
weight-400 assets or their consumers.

The filled `bolt` for Smooth mode retains its official SVG and manifest hashes.
It was rasterized with the bundled sharp/librsvg renderer, then normalized by
the same Pillow alpha-only 384-to-96 px path; no runtime dependency is added.
