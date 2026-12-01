"""The GPU side of the placeholder working effects (``gui/scene_box_batch.py``): one shader, one draw a frame.

Each vertex carries its shape's face coordinates and the effect's parameters (layout in ``scene_box_batch``); the
fragment shader works the effect out per pixel. Render state (ALPHA blend, the ImGui projection) is the ImGui
renderer's, which dispatches a batch here by its draw-list userdata; the output matches its shader (``ClipRect``
discard, sRGB to linear).
"""
from __future__ import annotations

import gpu
import numpy as np

from ...scene_box_batch import ATTRIBUTES, SCENE_FX_GPU, SceneFxBatch
from .....logger import logger

_VERTEX = """
void main() {
    pos_v = Position;
    shape_v = Shape;
    color_v = Color;
    fx_v = Fx;
    band_v = Band;
    extra_v = Extra;
    gl_Position = ModelViewProjectionMatrix * vec4(Position, 0.0, 1.0);
}
"""

_FRAGMENT = """
float fx_hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

vec4 fx_over(vec4 dst, vec3 c, float a) {
    a = clamp(a, 0.0, 1.0);
    float oa = a + dst.a * (1.0 - a);
    if (oa <= 0.0) {
        return vec4(0.0);
    }
    return vec4((c * a + dst.rgb * dst.a * (1.0 - a)) / oa, oa);
}

vec3 fx_whiter(vec3 c, float share) {
    return c + (1.0 - c) * share;
}

/* Coverage of a line ``half_px`` pixels wide on each side at ``at``, for a value changing ``fw`` a pixel. */
float fx_line(float x, float at, float half_px, float fw) {
    return clamp(half_px + 0.5 - abs(x - at) / max(fw, 1e-6), 0.0, 1.0);
}

void main() {
    if (pos_v.x < ClipRect.x || pos_v.x > ClipRect.z || pos_v.y < ClipRect.y || pos_v.y > ClipRect.w) {
        discard;
    }
    vec2 uv = shape_v.xy;
    float h = shape_v.z;
    bool side = shape_v.w > 0.5;
    vec3 c = color_v.rgb;
    int effect = int(fx_v.x + 0.5);
    float progress = fx_v.y;
    float now = fx_v.z;
    float seed = fx_v.w;
    float unit = extra_v.x;
    float flicker = extra_v.y;
    bool still = extra_v.z > 0.5;
    bool board = extra_v.w > 0.5;
    /* How far the face coordinates move a pixel, and how far this pixel is from the face's edge (pixels). */
    vec2 fu = max(vec2(length(vec2(dFdx(uv.x), dFdy(uv.x))), length(vec2(dFdx(uv.y), dFdy(uv.y)))), vec2(1e-6));
    vec2 to_edge = min(uv, 1.0 - uv) / fu;
    float edge_px = min(to_edge.x, to_edge.y);
    float fh = fwidth(h);
    vec4 o = vec4(0.0);

    if (effect == 0) {
        /* sweep */
        o = fx_over(o, c, 0.04);
        if (side && h <= progress) o = fx_over(o, c, 0.07);
        if (band_v.y > 0.0) {
            float d = dot(pos_v, vec2(0.6, -0.8)) - band_v.x;
            float m = d / band_v.y;
            vec3 glow = fx_whiter(c, 0.6);
            if (abs(m) < 1.0) o = fx_over(o, glow, band_v.z * exp(-m * m * 3.5));
            if (band_v.w > 0.0 && abs(d) < band_v.y * 0.5) {
                if (edge_px < 3.0 * unit) o = fx_over(o, glow, 0.25);
                if (edge_px < 0.9 * unit) o = fx_over(o, vec3(1.0), 0.9);
            }
        }
    }
    else if (effect == 1) {
        /* holo: the sides in six fading bands, scan lines climbing them */
        if (side) {
            float level = clamp(floor(h * 6.0), 0.0, 5.0);
            o = fx_over(o, c, (0.13 - 0.018 * level) * flicker);
            float gap = 1.0 / 9.0;
            float x = mod(h - band_v.x, gap);
            float dist = min(x, gap - x);
            float cover = clamp(0.5 * unit + 0.5 - dist / max(fh, 1e-6), 0.0, 1.0);
            o = fx_over(o, fx_whiter(c, 0.5), 0.45 * flicker * cover);
        }
    }
    else if (effect == 2) {
        /* gather: points of light settle on the faces, more as progress grows */
        float n = board ? 9.0 : 6.0;
        /* Face coordinates to pixels, exact on a foreshortened face, so each point stays round. */
        mat2 to_uv = mat2(dFdx(uv), dFdy(uv));
        mat2 to_px = abs(determinant(to_uv)) > 1e-12 ? inverse(to_uv) : mat2(1.0 / fu.x, 0.0, 0.0, 1.0 / fu.y);
        vec2 cell = floor(uv * n);
        vec3 glow = fx_whiter(c, 0.55);
        float halo = 0.0;
        float core = 0.0;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                vec2 at = cell + vec2(float(dx), float(dy));
                if (at.x < 0.0 || at.y < 0.0 || at.x >= n || at.y >= n) continue;
                vec2 id = at + vec2(seed * 0.173, seed * 0.311);
                vec2 p = (at + 0.2 + 0.6 * vec2(fx_hash(id + 1.3), fx_hash(id + 2.7))) / n;
                float twinkle = fx_hash(id + 5.1) * 6.2831853;
                float shine = 0.0;
                if (fx_hash(id + 3.9) < progress) {
                    shine = still ? 1.0 : 0.7 + 0.3 * sin(now * 3.0 + twinkle);
                }
                else if (!still && fx_hash(id + 4.4) < 0.12) {
                    /* a point on its way in: it brightens as it arrives */
                    shine = 0.6 * sqrt(fract(now * 0.45 + twinkle / 6.2831853));
                }
                if (shine <= 0.0) continue;
                float d = length(to_px * (uv - p));
                halo = max(halo, 0.16 * shine * clamp(4.2 * unit + 0.5 - d, 0.0, 1.0));
                core = max(core, 0.95 * shine * clamp(1.6 * unit + 0.5 - d, 0.0, 1.0));
            }
        }
        o = fx_over(o, c, halo);
        o = fx_over(o, glow, core);
    }
    else if (effect == 3) {
        /* wire: rungs across the sides as far as the progress (the strokes are drawn in ImGui) */
        if (side) {
            for (int k = 1; k <= 3; k++) {
                float at = float(k) / 4.0;
                if (at > progress) break;
                o = fx_over(o, c, 0.35 * fx_line(h, at, 0.5 * unit, fh));
            }
        }
    }
    else if (effect == 4) {
        /* voxel: cells fill the shape layer by layer (a board's tiles all at once, shuffled) */
        if (board) {
            vec2 grid = vec2(8.0, 10.0);
            vec2 cell = floor(uv * grid);
            vec2 f = fract(uv * grid);
            if (fx_hash(cell + seed * 0.21) < progress && all(greaterThan(f, vec2(0.08))) &&
                all(lessThan(f, vec2(0.92)))) {
                o = fx_over(o, c, 0.2 + 0.22 * mod(cell.x * 7.0 + cell.y * 3.0, 5.0) / 4.0);
            }
        }
        else {
            float count = progress * 64.0;
            float layer = min(3.0, floor(h * 4.0));
            vec2 cell = floor(uv * 4.0);
            float share = clamp((count - layer * 16.0) / 16.0, 0.0, 1.0);
            if (share >= 1.0 || fx_hash(cell + vec2(layer * 5.0, seed * 0.21)) < share) {
                vec2 f = fract(uv * 4.0);
                vec2 margin = min(f - 0.1, 0.9 - f);
                if (margin.x >= 0.0 && margin.y >= 0.0) {
                    o = fx_over(o, c, 0.3);
                    vec2 border = margin / (fu * 4.0);
                    if (min(border.x, border.y) < unit) o = fx_over(o, c, 0.65);
                }
            }
        }
    }
    else if (effect == 5) {
        /* breath: the faces and their edges glow, brightening and dimming */
        float pulse = band_v.x;
        o = fx_over(o, c, 0.03 + 0.05 * pulse);
        if (side && h <= progress) o = fx_over(o, c, 0.05);
        float strength = 0.4 + 0.6 * pulse;
        if (edge_px < 5.0 * unit) o = fx_over(o, c, 0.06 * strength);
        if (edge_px < 2.5 * unit) o = fx_over(o, c, 0.13 * strength);
    }
    else {
        /* solid: a faint fill (the scan plane is drawn in ImGui) */
        o = fx_over(o, c, 0.04);
    }
    if (o.a <= 0.0) discard;
    FragColor = vec4(pow(o.rgb, vec3(2.2)), o.a * color_v.a);
}
"""


class SceneFxRenderer:
    """Draws a frame's placeholder effects: one vertex buffer, one draw."""

    def __init__(self) -> None:
        self._format = gpu.types.GPUVertFormat()
        for name, _start, length in ATTRIBUTES:
            self._format.attr_add(id=name, comp_type="F32", len=length, fetch_mode="FLOAT")
        self._shader = self._create_shader()
        SCENE_FX_GPU.ready = True

    @staticmethod
    def _create_shader() -> gpu.types.GPUShader:
        interface = gpu.types.GPUStageInterfaceInfo("scene_fx_iface")
        interface.smooth("VEC2", "pos_v")
        interface.smooth("VEC4", "shape_v")
        for name in ("color_v", "fx_v", "band_v", "extra_v"):
            interface.flat("VEC4", name)
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "ClipRect")
        for index, (name, _start, length) in enumerate(ATTRIBUTES):
            info.vertex_in(index, f"VEC{length}", name)
        info.vertex_out(interface)
        info.fragment_out(0, "VEC4", "FragColor")
        info.vertex_source(_VERTEX)
        info.fragment_source(_FRAGMENT)
        return gpu.shader.create_from_info(info)

    def draw(self, clip: tuple[float, float, float, float], batch: SceneFxBatch) -> None:
        if not batch.shapes:
            return
        rows = batch.array()
        vbo = gpu.types.GPUVertBuf(self._format, rows.shape[0])
        for name, start, length in ATTRIBUTES:
            vbo.attr_fill(name, np.ascontiguousarray(rows[:, start:start + length]))
        shader = self._shader
        shader.bind()
        shader.uniform_float("ClipRect", clip)
        gpu.types.GPUBatch(type="TRIS", buf=vbo).draw(shader)


def create_scene_fx_renderer() -> SceneFxRenderer | None:
    """The renderer, or None when its shader does not compile here (the effects then draw in ImGui)."""
    try:
        return SceneFxRenderer()
    except Exception:
        logger.exception("placeholder effects: GPU shader unavailable; drawing them in ImGui")
        SCENE_FX_GPU.ready = False
        return None


__all__ = ["SceneFxRenderer", "create_scene_fx_renderer"]
