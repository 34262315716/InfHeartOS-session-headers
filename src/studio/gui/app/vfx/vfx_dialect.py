"""fragfx 的 Blender GPU 方言(纯文本层,不依赖 `gpu` 模块,可独立测试)。

与桌面 GL330 外壳的差异:

- 无 `#version` / 无 uniform 声明——声明走 `GPUShaderCreateInfo`
  (push_constant / uniform_buf / sampler),本模块只产出 fragment_source。
- uniform 打包走 UBO 而非 `uniform float UParams[N]`:push constant 只有
  128 字节预算(MVP 已占 64),装不下最多 ~33 个 float 的效果参数。
  std140 下 float 数组每元素按 16 字节对齐,因此声明为 `vec4 data[16]`,
  `param_ref` 直接发射分量访问(`vfx_block.data[1].w`),零运行时换算。
- 输出与 addon 的 imgui shader 保持一致:`ClipRect` discard 裁剪 +
  `SrgbToLinear` 输出。
"""

from __future__ import annotations

from collections.abc import Sequence

from fragfx import MAX_PARTICLES, Expr, GeneratedSource
from fragfx.core.nodes import Tex
from fragfx.core.types import DType
from fragfx.glsl import GlslDialect

#: UBO 容量:32 个 vec4 = 128 个 float 槽位。注意匿名冻结常量同样占
#: uniform 槽位:实测预设最大 66(neon)、showcase 最大 63,留一倍余量。
UBO_VEC4S = 32
MAX_UPARAMS = UBO_VEC4S * 4

_SWIZZLE = "xyzw"

VERTEX_SOURCE = """
void main() {
    vec2 p = mix(QuadRect.xy, QuadRect.zw, Position);
    Frag_Pos = p;
    gl_Position = ModelViewProjectionMatrix * vec4(p, 0.0, 1.0);
}
"""

_CONSTS = f"""const float PI = 3.14159265359;
const float HALF_PI = 1.57079632679;
const float GOLDEN_ANGLE = 2.39996322972865332;
const int MAX_PARTICLES = {MAX_PARTICLES};
"""

_HELPERS = """
bool VfxShouldClip(vec2 pos, vec4 rect) {
    return pos.x < rect.x || pos.x > rect.z || pos.y < rect.y || pos.y > rect.w;
}

vec3 VfxSrgbToLinear(vec3 srgb) {
    return pow(srgb, vec3(2.2));
}
"""


class BlenderGlslDialect(GlslDialect):
    """GLSL 家族方言:表达式体与库函数源码与桌面版完全共享,只换
    uniform 访问方式与外壳。结构 key 不受方言影响(纪律红线)。"""

    def emit(self, node: Expr, refs: Sequence[str]) -> str:
        if isinstance(node, Tex):
            uv = refs[0]
            return f"textureGrad(Texture, fract({uv}), dFdx({uv}), dFdy({uv}))"
        return super().emit(node, refs)

    def param_ref(self, t: DType, slot: int, n: int) -> str:
        comps = [f"vfx_block.data[{(slot + j) >> 2}].{_SWIZZLE[(slot + j) & 3]}" for j in range(n)]
        if n == 1:
            return comps[0]
        return f"{t.code}({', '.join(comps)})"

    def assemble(self, gen: GeneratedSource) -> str:
        """`GPUShaderCreateInfo.fragment_source` 的完整内容。

        声明(Frag_Pos varying、FragColor、ClipRect/QuadRect push constant、
        vfx_block UBO、Texture sampler)由 create_info 侧提供,见 `vfx.py`。
        """
        body = gen.body  # 以 `    Out_Color = vN;` 结尾,写入本地变量
        return (
            _CONSTS
            + gen.libs
            + _HELPERS
            + "\nvoid main() {\n"
            + "    if (VfxShouldClip(Frag_Pos, ClipRect)) discard;\n"
            + "    vec4 Out_Color;\n"
            + body
            + "\n    FragColor = vec4(VfxSrgbToLinear(Out_Color.rgb), Out_Color.a);\n"
            + "}\n"
        )
