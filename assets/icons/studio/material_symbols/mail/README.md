# Filled mail icons

Official Google **Material Symbols Rounded**, optical size 24, weight 500,
FILL=1, grade 0. These reproduce the icon family and variation settings in
the approved mail design while leaving the shared weight-400 icons unchanged.

- Upstream: https://github.com/google/material-design-icons
- Browser: https://fonts.google.com/icons
- License: Apache-2.0; the complete license is retained in `../LICENSE`.
- Sources: `sources/` retains the exact official downloaded SVG bytes.
- Provenance: `manifest.json` records source URLs, source and PNG hashes,
  official viewBoxes, and alpha bounds.

Each 96 x 96 PNG has white RGB pixels and a transparent alpha background.
Rasterization first renders at 384 x 384 and then downsamples uniformly to
preserve the upstream optical metrics. The renderer tints this texture;
it never downloads a web font or performs runtime SVG rendering.

```console
python tools/build_material_symbols.py --profile mail
```

Add `--download` only to update official SVG sources. Pillow and CairoSVG
are developer dependencies; the installed add-on requires neither.

Semantic TexturePool keys are exported by `material_icon()` in
`src/studio/gui/material_symbols.py`: `mail_regular`, `mail_feedback`,
`mail_all`, `mail_unread`, `mail_read`, `mail_archived`, `mail_unarchive`,
`mail_compose`, `mail_refresh`, `mail_send`, `mail_idea`, `mail_bug`,
`mail_other` and `mail_attach`. The same icon remains visible in selected and unselected
states; selection does not replace it with a checkmark.
