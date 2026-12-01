"""fragfx 特效的 Blender GPU renderer。

实现 fragfx contract.md 的执行契约:按结构 key 缓存 `GPUShader`、
uniform 整包走 UBO、共享单位 quad batch(覆盖矩形经 `QuadRect`
push constant 变换,零每帧几何创建)。

特效经 `emit()` 作为 draw-list 回调 userdata 进命令流,由
`renderer.render_ex_v3/v2` 在命令循环里按序分派到 `draw_effect`。
"""

from __future__ import annotations

import gpu
import fragfx

from fragfx import Effect
from .scene_fx import create_scene_fx_renderer
from .vfx_dialect import MAX_UPARAMS, UBO_VEC4S, VERTEX_SOURCE, BlenderGlslDialect
from ...scene_box_batch import SceneFxBatch
from ...texture import TexturePool
from .....logger import logger


def _unsupported_renderer(_dl: object, _cmd: object, _effect: object) -> None:
    """emit 挂载的兜底回调:本 renderer 按 userdata 分派、从不执行它;
    盲跑回调的后端会在此 fail-fast。"""
    raise RuntimeError("this renderer does not draw fragfx effects (callback was run instead of dispatching userdata)")


def emit(draw_list, effect: "Effect | None") -> None:
    """把特效挂到 draw list 当前位置(模块级回调,零闭包分配)。"""
    if effect is None:
        return
    draw_list.add_callback(_unsupported_renderer, effect)


class VfxEffectRenderer:
    """按结构 key 缓存编译产物;每次绘制 = bind + UBO 更新 + 2 个
    push constant + 共享 quad batch.draw。"""

    def __init__(self):
        self._dialect = BlenderGlslDialect()
        # structure key -> (shader, uses_texture, n_params)
        self._programs: dict[tuple, tuple[gpu.types.GPUShader, bool, int]] = {}
        self._failed_keys: set[tuple] = set()
        self._ubo = gpu.types.GPUUniformBuf(gpu.types.Buffer("FLOAT", MAX_UPARAMS))
        self._batch = self._make_quad_batch()
        self.effect_compile_count = 0
        # Placeholder working effects ride the same callback dispatch (gui/scene_box_batch.py).
        self._scene_fx = create_scene_fx_renderer()

    @staticmethod
    def _make_quad_batch() -> gpu.types.GPUBatch:
        fmt = gpu.types.GPUVertFormat()
        fmt.attr_add(id="Position", comp_type="F32", len=2, fetch_mode="FLOAT")
        vbo = gpu.types.GPUVertBuf(fmt, 4)
        vbo.attr_fill("Position", [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
        ibo = gpu.types.GPUIndexBuf(type="TRIS", seq=[(0, 1, 2), (0, 2, 3)])
        return gpu.types.GPUBatch(type="TRIS", buf=vbo, elem=ibo)

    def _create_shader(self, color: "fragfx.Expr") -> tuple[gpu.types.GPUShader, bool, int]:
        order, index = fragfx.linearize(color)
        gen = fragfx.generate(order, index, dialect=self._dialect)
        if gen.n_params > MAX_UPARAMS:
            raise ValueError(f"effect needs {gen.n_params} uniform floats; UBO cap is {MAX_UPARAMS}")

        vert_out = gpu.types.GPUStageInterfaceInfo(f"fragfx_iface_{len(self._programs)}")
        vert_out.smooth("VEC2", "Frag_Pos")

        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")  # batch.draw 自动从 gpu.matrix 填充
        info.push_constant("VEC4", "ClipRect")
        info.push_constant("VEC4", "QuadRect")  # (p_min.xy, p_max.xy), display 坐标
        info.typedef_source(f"struct VfxParams {{ vec4 data[{UBO_VEC4S}]; }};")
        info.uniform_buf(0, "VfxParams", "vfx_block")
        if gen.uses_texture:
            info.sampler(0, "FLOAT_2D", "Texture")
        info.vertex_in(0, "VEC2", "Position")
        info.vertex_out(vert_out)
        info.fragment_out(0, "VEC4", "FragColor")
        info.vertex_source(VERTEX_SOURCE)
        info.fragment_source(self._dialect.assemble(gen))

        shader = gpu.shader.create_from_info(info)
        self.effect_compile_count += 1
        return shader, gen.uses_texture, gen.n_params

    def warmup(self) -> None:
        """预编译特效程序(默认全部 fragfx 预设),消除首帧编译卡顿。"""
        for template in fragfx.preset_templates():
            if template.key in self._programs:
                continue
            if template.key in self._failed_keys:
                continue
            try:
                self._programs[template.key] = self._create_shader(template.color)
            except Exception:
                logger.exception("fragfx warmup: shader compile failed")
                self._failed_keys.add(template.key)

    def draw_effect(self, clip: tuple, effect: object) -> None:
        """绘制一个特效命令。渲染状态(ALPHA blend 等)由 imgui renderer
        在帧开始时设置,与契约的 src-over 要求一致。"""
        if not isinstance(effect, Effect):
            if isinstance(effect, SceneFxBatch) and self._scene_fx is not None:
                self._scene_fx.draw(clip, effect)
            return
        key, values = self._effect_program_data(effect)
        if key in self._failed_keys:
            return

        entry = self._ensure_entry(key, effect)
        if not entry:
            return

        shader, uses_texture, n_params = entry
        shader.bind()

        if uses_texture:
            tex = TexturePool.get_tex(effect.texture_id)
            if not tex:
                return
            shader.uniform_sampler("Texture", tex)

        if n_params:
            padded = list(values) + [0.0] * (MAX_UPARAMS - len(values))
            self._ubo.update(gpu.types.Buffer("FLOAT", MAX_UPARAMS, padded))

        shader.uniform_block("vfx_block", self._ubo)
        shader.uniform_float("ClipRect", clip)
        shader.uniform_float("QuadRect", (*effect.p_min, *effect.p_max))
        self._batch.draw(shader)

    @staticmethod
    def _effect_program_data(effect: "Effect"):
        key, values = effect.key, effect.values
        if key and values:
            return key, values

        order, index = fragfx.linearize(effect.color)
        return (
            key if key else fragfx.structure_key(order, index),
            values if values else fragfx.collect_params(order),
        )

    def _ensure_entry(self, key, effect: "Effect") -> tuple[gpu.types.GPUShader, bool, int]:
        if entry := self._programs.get(key):
            return entry
        try:
            entry = self._create_shader(effect.color)
            self._programs[key] = entry
            return entry
        except Exception:
            logger.exception("fragfx: shader compile failed; effect disabled")
            self._failed_keys.add(key)
