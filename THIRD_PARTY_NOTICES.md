# Third-party notices

InfHeartOS's own license is provided in the root `LICENSE` file. The following
bundled components retain their own licenses. This file is included in source
distributions and must be copied into release archives.

## Fonts

### InfHeart Sans SC

Derived from Noto Sans SC, Google Fonts `ofl/notosanssc`, commit
`a85815a42757630ce188fdad368c2dfc444d4773` (upstream Noto CJK commit
`523d033d6cb47f4a80c58a35753646f5c3608a78`). The static instances are in
`src/studio/gui/app/fonts/InfHeartSansSC-*.ttf`; the complete SIL Open Font
License 1.1 is in `src/studio/gui/app/fonts/InfHeartSansSC-OFL.txt`, with the
modification and source hash in `InfHeartSansSC-NOTICE.txt`.

### Noto Sans JP and Noto Sans KR

Noto Sans JP and Noto Sans KR are © Adobe and are distributed under the SIL
Open Font License 1.1. The files `src/studio/gui/app/fonts/NotoSansJP-*.ttf`
and `NotoSansKR-*.ttf` are subsets of the official Google Fonts static files;
the licenses are in `NotoSansJP-OFL.txt` and `NotoSansKR-OFL.txt`, with the
modification in `NotoSansCJK-NOTICE.txt` and the source hashes in
`NotoSansCJK-PROVENANCE.json`.

### Noto Emoji

Noto Emoji is © Google LLC and is distributed under the SIL Open Font License
1.1. The complete notice is in `src/studio/gui/app/fonts/NotoEmoji-OFL.txt`.

### JetBrains Mono

JetBrains Mono is © The JetBrains Mono Project Authors and is distributed under
the SIL Open Font License 1.1. The complete notice is in
`src/studio/gui/app/fonts/JetBrainsMono-OFL.txt`.

## Python packages

### SlimGUI 0.7.7 / 0.7.8

SlimGUI is © Janne Hellsten and is distributed under the MIT License. The
Windows wheels bundle 0.7.7 and the macOS wheels bundle 0.7.8. Each wheel
contains its own `slimgui-<version>.dist-info/licenses/LICENSE.txt`.

### pypinyin 0.55.0

pypinyin is distributed under the MIT License. The bundled wheel contains
`pypinyin-0.55.0.dist-info/licenses/LICENSE.txt`, and the same text is kept at
`External/pypinyin_wheels/LICENSE.txt`.

### vtracer 0.6.15

vtracer is © TSANG, Hao Fung and is distributed under the MIT License. Each
bundled wheel contains `vtracer-0.6.15.dist-info/licenses/LICENSE`, and the same
text is kept at `External/vtracer_wheels/LICENSE.txt`.

### websockets 15.0.1

The bundled websockets source is distributed under the BSD 3-Clause License.
The license text is at `External/websockets/LICENSE.txt`.
Some bundled modules include code from async-timeout (Apache-2.0) and the
Python typing extensions project (PSF-2.0); their notices are in
`External/websockets/licenses/`.

The websockets license was retrieved from upstream tag `15.0.1`:
`https://raw.githubusercontent.com/python-websockets/websockets/15.0.1/LICENSE`
(SHA-256 `3d6a0c050d8bec52fabad502e45fb25bd02bcadbd70dea34d447b6a0ff4e6da8`).
The bundled `asyncio/async_timeout.py` identifies the copied projects in its
source header but does not pin their exact revision. The attribution text was
retrieved from `aio-libs/async-timeout` tag `v5.0.1` (SHA-256
`e18d7bb8f513e2c46bb585c94b585bd30720dd3ccb21ddb0786f72d16658f92c`) and the
complete license from `python/typing_extensions` tag `4.12.2` (SHA-256
`3b2f81fe21d181c499c59a256c8e1968455d6689d269aa85373bfb6af41da3bf`). These
license copies do not establish which historical code revisions were copied.

### fragfx 0.1.1

The project owner reports that fragfx was developed by a colleague and has
not yet been published in a repository. The bundled
`fragfx-0.1.1-py3-none-any.whl` has no license field or license file in its
wheel metadata. Record the copyright holder and the applicable distribution
terms before release; this provenance statement does not itself grant a license.

The wheel's `fragfx/glsl/builtins.py` attributes its simplex noise code to
Ashima Arts / Ian McEwan but labels it public domain. The identified upstream
`ashima/webgl-noise` repository provides an MIT license. Verify the exact
source revision and preserve its applicable copyright and license notice;
the colleague-developed provenance does not resolve this separate attribution.

## Japanese and Korean fonts

Noto Sans JP (v57) and Noto Sans KR (v40), static Medium/Bold/Black TTFs,
are distributed under the SIL Open Font License 1.1. Copyright, license text,
official download URLs and byte sizes are retained beside the fonts in
`src/studio/gui/app/fonts/NotoSansCJK-NOTICE.txt`, `NotoSansJP-OFL.txt`, `NotoSansKR-OFL.txt`
and `NotoSansCJK-PROVENANCE.json`.

## Icons

The Google Material Symbols assets are distributed under Apache License 2.0.
Their source notice and license remain in
`assets/icons/studio/material_symbols/README.md` and the adjacent `LICENSE`.

Heroicons settings category icons retain their MIT license and source notice
in `assets/icons/studio/settings/categories/HEROICONS_SOURCE_NOTICE.txt`.

Lucide command icons retain their ISC license and the upstream Feather-derived
MIT notice in `assets/icons/studio/commands/LUCIDE_SOURCE_NOTICE.txt`. The
navigation dumbbell icon retains its source and ISC notice in
`assets/icons/studio/navigation/DUMBBELL_SOURCE_NOTICE.txt`.
