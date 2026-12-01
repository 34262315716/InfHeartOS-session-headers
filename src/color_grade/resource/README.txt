Colorista compositor presets and native control conversion

Source: https://github.com/AIGODLIKE/Colorista
Revision: 19fff8fc9f062d054702f2ad129359d4474161bf
Upstream version: 1.3.0

CN/default/default.blend and EN/Default/default.blend are byte-for-byte
copies of upstream resource/CN/default/default.blend and
resource/EN/default/default.blend (CC0-1.0, AIGODLIKE).

../native_bindings.py adapts coloring/compositor/transfer.py
(GPL-3.0-or-later, AIGODLIKE). Host-specific scene transfer, driver
retargeting and bound-node activation live in ../preset.py.

Local topology repair: the Reduce Noise group blends from its Image input
at zero, preserving the preceding Texture/Clarity/Sharpen operations.
Its separate guide remains connected to the bilateral Determinator.

Upstream targets Blender 5.1+. This integration retains the host's 4.x
embedded-tree fallback and tests 5.x with tests/blender/blender_color_grade_smoke.py.
Re-run the smoke test whenever updating assets or migration formulas.
