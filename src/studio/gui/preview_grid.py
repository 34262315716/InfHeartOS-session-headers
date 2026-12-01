"""World-anchored, antialiased floor grid for the isolated model viewport."""
from __future__ import annotations

import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix


class PreviewGrid:
    def __init__(self) -> None:
        interface = gpu.types.GPUStageInterfaceInfo("iho_preview_grid")
        interface.smooth("VEC3", "world")
        info = gpu.types.GPUShaderCreateInfo()
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_out(interface)
        info.push_constant("MAT4", "mvp")
        info.push_constant("VEC3", "eye")
        info.push_constant("FLOAT", "fadeRange")
        info.fragment_out(0, "VEC4", "color")
        info.vertex_source('''
        void main() { world = pos; gl_Position = mvp * vec4(pos, 1.0); }
        ''')
        info.fragment_source('''
        float grid(float stepSize) {
            vec2 coord = world.xy / stepSize;
            vec2 width = max(fwidth(coord), vec2(0.00001));
            vec2 line = abs(fract(coord - 0.5) - 0.5) / width;
            float coverage = 1.0 - smoothstep(0.35, 1.25, min(line.x, line.y));
            float spacing = 1.0 / max(width.x, width.y);
            return coverage * smoothstep(10.0, 55.0, spacing);
        }
        void main() {
            // Finer lines never overpower a stable major grid. Derivatives
            // fade subdivisions per pixel, including near the horizon.
            float coarse = grid(10.0) * 0.42;
            float major = grid(1.0) * 0.38;
            float minor = grid(0.2) * 0.16;
            float fine = grid(0.04) * 0.07;
            vec3 ray = world - eye;
            float fade = exp(-length(ray) / fadeRange * 2.0);
            float grazing = smoothstep(0.025, 0.20, abs(normalize(ray).z));
            float alpha = max(max(coarse, major), max(minor, fine)) * fade * grazing;
            if (alpha < 0.001) discard;
            color = vec4(vec3(0.70), alpha);
        }
        ''')
        self.shader = gpu.shader.create_from_info(info)

    def draw(self, view: Matrix, projection: Matrix, ground: float, distance: float,
             target: tuple[float, float, float]) -> None:
        extent = max(100, distance * 40)
        x, y = target[:2]
        batch = batch_for_shader(self.shader, "TRIS", {"pos": (
            (x - extent, y - extent, ground), (x + extent, y - extent, ground),
            (x + extent, y + extent, ground), (x - extent, y + extent, ground))},
            indices=((0, 1, 2), (0, 2, 3)))
        self.shader.bind()
        self.shader.uniform_float("mvp", projection @ view)
        self.shader.uniform_float("eye", view.inverted().translation)
        self.shader.uniform_float("fadeRange", max(22, distance * 3))
        batch.draw(self.shader)
