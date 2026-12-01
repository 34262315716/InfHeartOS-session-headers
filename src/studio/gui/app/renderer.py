import gpu
import bpy
import ctypes
import numpy as np
import sys
import time
from pathlib import Path
from mathutils import Matrix

from .. import frame_stats
from ..texture import TexturePool
from ..typography import BODY_BASE, FONT_MANAGER_SCALE
from ....logger import logger
from ....i18n.locales import active_locale

try:
    from slimgui import imgui
except ModuleNotFoundError:
    print("ERROR: imgui was not found")

FONTS_PATH = Path(__file__).parent / "fonts"
_GPUVertBuf = gpu.types.GPUVertBuf
_GPUIndexBuf = gpu.types.GPUIndexBuf
_GPUBatch = gpu.types.GPUBatch

try:
    _MEMCMP = ctypes.CDLL(
        "msvcrt" if sys.platform == "win32" else None
    ).memcmp
    _MEMCMP.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    _MEMCMP.restype = ctypes.c_int
except (AttributeError, OSError, TypeError):
    _MEMCMP = None


def _get_blender_clipboard(*_args):
    """Native input widgets share Blender's system clipboard on user demand."""
    try:
        return str(bpy.context.window_manager.clipboard or "")
    except (AttributeError, ReferenceError, RuntimeError):
        return ""


def _set_blender_clipboard(*args):
    if not args:
        return
    try:
        bpy.context.window_manager.clipboard = str(args[-1])
    except (AttributeError, ReferenceError, RuntimeError):
        pass


def _install_clipboard_bridge():
    # Each renderer owns a separate ImGui context. These module callbacks do
    # not retain an app or stale WindowManager through shutdown/re-enable.
    platform = imgui.get_platform_io()
    platform.platform_get_clipboard_text_fn = _get_blender_clipboard
    platform.platform_set_clipboard_text_fn = _set_blender_clipboard


class FontManager:
    BOLD_FONT = FONTS_PATH / "InfHeartSansSC-Bold.ttf"
    MEDIUM_FONT = FONTS_PATH / "InfHeartSansSC-Medium.ttf"
    MONO_FONT = FONTS_PATH / "JetBrainsMono-Regular.ttf"
    EMOJI_FONT = FONTS_PATH / "NotoEmoji-Regular.ttf"

    def __init__(self, io: "imgui.IO", ctx: "imgui.Context") -> None:
        self.io = io
        self.ctx = ctx
        self.scale = 24
        self.heavy_font: "imgui.Font | None" = None
        self.bold_font: "imgui.Font | None" = None
        self.medium_font: "imgui.Font | None" = None
        self.mono_font: "imgui.Font | None" = None
        self._profiles: dict[str, tuple["imgui.Font", "imgui.Font"]] = {}
        self._family = ""
        self._emoji_bytes = b""

    font_scale = FONT_MANAGER_SCALE

    def load_font_default(self) -> None:
        self._emoji_bytes = self.EMOJI_FONT.read_bytes()
        self.ensure_locale()
        self.mono_font = self.load_font_from_file(self.MONO_FONT, self.scale)
        # Code remains monospaced for Latin and can display mixed CJK comments.
        self._merge_font(self.MEDIUM_FONT.read_bytes())
        self._merge_font((FONTS_PATH / "NotoSansJP-Medium.ttf").read_bytes())
        self._merge_font((FONTS_PATH / "NotoSansKR-Medium.ttf").read_bytes())
        self._merge_font(self._emoji_bytes)

    def ensure_locale(self) -> None:
        """Select regional Han forms before NewFrame; retain existing font handles.

        Only the first visit to a region loads its two weights. The shared
        mono face and previously visited regions survive language changes so
        cached Markdown layouts never refer to removed fonts.
        """
        locale = active_locale()
        family = "JP" if locale == "ja_JP" else "KR" if locale == "ko_KR" else "SC"
        if family == self._family:
            return
        fonts = self._profiles.get(family)
        if fonts is None:
            loaded = []
            for style in ("Bold", "Medium"):
                prefix = "InfHeartSansSC" if family == "SC" else "NotoSans" + family
                font = self.load_font_from_file(FONTS_PATH / f"{prefix}-{style}.ttf", self.scale)
                # Merge only missing glyphs: regional primary forms always win.
                # The JP and KR faces omit Han glyphs that SC already draws; JP
                # keeps JIS X 0208 kanji in Japanese forms and adds rare Japanese
                # kanji absent from the SC character map.
                if family != "SC":
                    self._merge_font((FONTS_PATH / f"InfHeartSansSC-{style}.ttf").read_bytes())
                if family != "JP":
                    self._merge_font((FONTS_PATH / f"NotoSansJP-{style}.ttf").read_bytes())
                if family != "KR":
                    self._merge_font((FONTS_PATH / f"NotoSansKR-{style}.ttf").read_bytes())
                self._merge_font(self._emoji_bytes)
                loaded.append(font)
            fonts = (loaded[0], loaded[1])
            self._profiles[family] = fonts
        self.bold_font, self.medium_font = fonts
        # Headings keep the heavy role, drawn with the 700 face; no 900 face ships.
        self.heavy_font = self.bold_font
        self._family = family

    def _merge_font(self, data: bytes) -> None:
        cfg = imgui.FontConfig()
        cfg.merge_mode = True
        self.io.fonts.add_font_from_memory_ttf(data, self.scale, cfg)

    def load_font_from_file(self, fp: Path = None, scale: float = 40):
        ts = time.time()
        font = self.io.fonts.add_font_from_memory_ttf(fp.read_bytes(), scale)
        logger.debug(f"Font Init -> {time.time() - ts:.2f}s")
        return font

    # 30px 粗体 1级标题
    def push_h1_font(self, size_base=30):
        imgui.push_font(self.heavy_font, size_base * self.font_scale)

    # 30px 中等 1级标题
    def push_h2_font(self, size_base=30):
        imgui.push_font(self.medium_font, size_base * self.font_scale)

    # 24px 中等 3级标题
    def push_h3_font(self, size_base=24):
        imgui.push_font(self.medium_font, size_base * self.font_scale)

    # 20px 中等 4级标题
    def push_h4_font(self, size_base=20):
        imgui.push_font(self.medium_font, size_base * self.font_scale)

    # 20px 中等 5级标题
    def push_h5_font(self, size_base=18):
        imgui.push_font(self.medium_font, size_base * self.font_scale)

    # 正文: 默认为工作台正文角色 (gui/typography.BODY)
    def push_content_font(self, size_base: float = BODY_BASE) -> None:
        imgui.push_font(self.medium_font, size_base * self.font_scale)

    def push_bold_font(self, size_base: float = BODY_BASE) -> None:
        """Use the packaged 700 face for explicit emphasis, at normal text scale."""
        imgui.push_font(self.bold_font, size_base * self.font_scale)

    def pop_font(self, n=1):
        for _ in range(n):
            imgui.pop_font()

    def destroy(self):
        pass


class Renderer:
    _GEOMETRY_CACHE_MAX_BYTES = 8 * 1024 * 1024
    _GEOMETRY_CACHE_MISS_LIMIT = 3
    _GEOMETRY_CACHE_BACKOFF_FRAMES = 8

    def __init__(self, *, gpu_batch_cache: bool = True):
        self.invalidate_geometry_cache()
        self._gpu_batch_cache_enabled = bool(gpu_batch_cache)
        self._ctx = imgui.create_context()
        self.ensure_ctx()
        self.io = imgui.get_io()
        _install_clipboard_bridge()
        self.io.delta_time = 1.0 / 60.0
        self.io.backend_flags |= imgui.BackendFlags.RENDERER_HAS_VTX_OFFSET
        self.io.backend_flags |= imgui.BackendFlags.RENDERER_HAS_TEXTURES
        self.io.backend_flags |= imgui.BackendFlags.HAS_MOUSE_CURSORS
        self.font_manager = FontManager(self.io, self._ctx)
        self.font_manager.load_font_default()

        self.prepare_shader()
        self.M = Matrix.Identity(4)
        self.V = Matrix.Identity(4)
        self.P = Matrix.Identity(4)
        # 3D 模式 (POST_VIEW) 下开启后 UI 会被场景物体遮挡; 只读深度, 不写入
        self.depth_test = False
        try:
            from .vfx import VfxEffectRenderer
            self._vfx = VfxEffectRenderer()
            self._vfx.warmup()
        except Exception:
            self._vfx = None
        self._v4_warned = False
        self._v5_ok: bool | None = None  # 首帧探测 DrawData.get_render_data_merged
        logger.debug("Renderer initialized")

    def prepare_shader(self):
        self.invalidate_geometry_cache()
        logger.debug("Preparing shader")
        # self._bl_shader = gpu.types.GPUShader(self.VERTEX_SHADER_SRC, self.FRAGMENT_SHADER_SRC)
        vert_out = gpu.types.GPUStageInterfaceInfo("sdn_imgui_interface")
        vert_out.smooth("VEC2", "FragUV")
        vert_out.smooth("VEC4", "InColor")
        vert_out.smooth("VEC2", "VertPos")

        shader_info = gpu.types.GPUShaderCreateInfo()
        shader_info.push_constant("MAT4", "ModelViewProjectionMatrix")
        shader_info.push_constant("VEC4", "ClipRect")
        shader_info.sampler(0, "FLOAT_2D", "Texture")
        shader_info.vertex_in(0, "VEC2", "Position")
        shader_info.vertex_in(1, "VEC2", "UV")
        shader_info.vertex_in(2, "VEC4", "Color")
        shader_info.vertex_out(vert_out)
        shader_info.fragment_out(0, "VEC4", "FragColor")

        shader_info.vertex_source("""
        void main() {
            FragUV = UV;
            InColor = Color;
            VertPos = Position;
            gl_Position = ModelViewProjectionMatrix * vec4(Position.xy, 0, 1);
        }
        """)

        shader_info.fragment_source("""
        bool ShouldClip(vec2 pos, vec4 rect) {
            return pos.x < rect.x || pos.x > rect.z || pos.y < rect.y || pos.y > rect.w;
        }

        vec3 LinearToSrgb(vec3 linear) {
            return pow(linear, vec3(1.0 / 2.2));
        }

        vec3 SrgbToLinear(vec3 srgb) {
            return pow(srgb, vec3(2.2));
        }

        void main() {
            if (ShouldClip(VertPos, ClipRect)) discard; // 如果超出裁剪区域，则不渲染
            FragColor = InColor * texture(Texture, FragUV);
            FragColor = vec4(SrgbToLinear(FragColor.rgb), FragColor.a);
        }
        """)

        self._bl_shader: gpu.types.GPUShader = gpu.shader.create_from_info(shader_info)

        # 预创建顶点格式，避免每帧重复创建; 颜色用 U8 + INT_TO_FLOAT_UNIT,
        # GPU 侧做归一化
        self._vert_fmt_v2 = gpu.types.GPUVertFormat()
        self._vert_fmt_v2.attr_add(id="Position", comp_type="F32", len=2, fetch_mode="FLOAT")
        self._vert_fmt_v2.attr_add(id="UV", comp_type="F32", len=2, fetch_mode="FLOAT")
        self._vert_fmt_v2.attr_add(id="Color", comp_type="U8", len=4, fetch_mode="INT_TO_FLOAT_UNIT")

        # SlimGUI supplies three contiguous arrays. Separate attribute buffers
        # let attr_fill copy each array directly instead of scattering it into
        # a 20-byte interleaved vertex record. Keep v2 for the older backends.
        formats = []
        for name, comp_type, length, fetch_mode in (
            ("Position", "F32", 2, "FLOAT"),
            ("UV", "F32", 2, "FLOAT"),
            ("Color", "U8", 4, "INT_TO_FLOAT_UNIT"),
        ):
            fmt = gpu.types.GPUVertFormat()
            fmt.attr_add(id=name, comp_type=comp_type, len=length, fetch_mode=fetch_mode)
            formats.append(fmt)
        self._vert_fmt_v5 = tuple(formats)

    def ensure_ctx(self):
        if not self._ctx:
            return
        imgui.set_current_context(self._ctx)

    def invalidate_geometry_cache(self):
        """Release renderer-owned snapshots and GPU resources together."""
        self._geometry_cache = None
        self._geometry_cache_misses = 0
        self._geometry_cache_skip_frames = 0

        self._index_cache = None
        self._index_cache_misses = 0
        self._index_cache_skip_frames = 0

    def set_gpu_batch_cache_enabled(self, enabled: bool):
        if self._gpu_batch_cache_enabled == bool(enabled):
            return
        self.invalidate_geometry_cache()
        self._gpu_batch_cache_enabled = bool(enabled)

    @staticmethod
    def _geometry_window_key():
        # A missing/expired window is not evidence of a reusable GPU context.
        try:
            window = bpy.context.window
            return window.as_pointer() if window is not None else None
        except ReferenceError:
            return None

    @staticmethod
    def _geometry_arrays_equal(left, right) -> bool:
        """Compare contiguous frame buffers without four NumPy dispatches."""
        if left is right:
            return True
        if left.shape != right.shape or left.dtype != right.dtype:
            return False
        if left.nbytes == 0:
            return True
        if (
            _MEMCMP is None
            or not left.flags.c_contiguous
            or not right.flags.c_contiguous
        ):
            return bool(np.array_equal(left, right))
        return _MEMCMP(left.ctypes.data, right.ctypes.data, left.nbytes) == 0

    def _get_v5_index_buffer(self, indices, *, allow_cache=True):
        # UV scrolling, hover colors and dragging usually leave topology intact.
        # Keep an owned snapshot independent of the whole-frame cache backoff.
        window = self._geometry_window_key() if self._gpu_batch_cache_enabled else None
        eligible = (
            allow_cache and self._gpu_batch_cache_enabled and bool(window) and self._ctx is not None
            and indices.nbytes <= self._GEOMETRY_CACHE_MAX_BYTES
        )
        if not eligible:
            self._index_cache = None
            self._index_cache_misses = self._index_cache_skip_frames = 0
            return _GPUIndexBuf(type="TRIS", seq=indices)
        if self._index_cache_skip_frames:
            self._index_cache_skip_frames -= 1
            return _GPUIndexBuf(type="TRIS", seq=indices)
        cached = self._index_cache
        if cached is not None:
            ctx, old_window, snapshot, ibo = cached
            if ctx is self._ctx and old_window == window and self._geometry_arrays_equal(snapshot, indices):
                self._index_cache_misses = 0
                if frame_stats.ENABLED:
                    frame_stats.count("gpu_index_cache_hit")
                return ibo
        ibo = _GPUIndexBuf(type="TRIS", seq=indices)
        self._index_cache_misses += 1
        if self._index_cache_misses >= self._GEOMETRY_CACHE_MISS_LIMIT:
            self._index_cache = None
            self._index_cache_misses = 0
            self._index_cache_skip_frames = self._GEOMETRY_CACHE_BACKOFF_FRAMES
        else:
            snapshot = indices.copy(order="C")
            snapshot.flags.writeable = False
            self._index_cache = (self._ctx, window, snapshot, ibo)
        return ibo

    def _get_v5_batch(self, positions, uvs, colors, indices, shader):
        geometry = (positions, uvs, colors, indices)
        backoff = self._gpu_batch_cache_enabled and self._geometry_cache_skip_frames > 0
        if backoff:
            self._geometry_cache_skip_frames -= 1
            if frame_stats.ENABLED:
                frame_stats.count("gpu_cache_skip")
        cacheable = self._gpu_batch_cache_enabled and not backoff
        window_key = self._geometry_window_key() if cacheable else None
        snapshot_bytes = sum(array.nbytes for array in geometry) if cacheable else 0
        cacheable = (
            cacheable and bool(window_key) and self._ctx is not None
            and snapshot_bytes <= self._GEOMETRY_CACHE_MAX_BYTES
        )
        if not cacheable and not backoff:
            if frame_stats.ENABLED:
                if not self._gpu_batch_cache_enabled:
                    frame_stats.count("gpu_cache_disabled")
                elif not window_key or self._ctx is None:
                    frame_stats.count("gpu_cache_no_context")
                else:
                    frame_stats.count("gpu_cache_oversize")
            self.invalidate_geometry_cache()
        cached = self._geometry_cache
        if cached is not None:
            ctx, window, old_shader, fmt, snapshot, _vbo, _ibo, batch = cached
            if (
                ctx is self._ctx and window == window_key
                and old_shader is shader and fmt is self._vert_fmt_v5
                and all(
                    old.shape == new.shape and old.dtype == new.dtype
                    and self._geometry_arrays_equal(old, new)
                    for old, new in zip(snapshot, geometry)
                )
            ):
                self._geometry_cache_misses = 0
                if frame_stats.ENABLED:
                    frame_stats.count("gpu_cache_hit")
                    frame_stats.count("gpu_cache_bytes", snapshot_bytes)
                return batch
        if cacheable:
            if frame_stats.ENABLED:
                frame_stats.count("gpu_cache_miss")
            self._geometry_cache_misses += 1
            if self._geometry_cache_misses >= self._GEOMETRY_CACHE_MISS_LIMIT:
                # Continuously changing geometry should not pay a copy every frame.
                self._geometry_cache = None
                self._geometry_cache_misses = 0
                self._geometry_cache_skip_frames = self._GEOMETRY_CACHE_BACKOFF_FRAMES
                cacheable = False
        try:
            position_vbo = _GPUVertBuf(self._vert_fmt_v5[0], positions.shape[0])
            position_vbo.attr_fill("Position", positions)
            uv_vbo = _GPUVertBuf(self._vert_fmt_v5[1], uvs.shape[0])
            uv_vbo.attr_fill("UV", uvs)
            color_vbo = _GPUVertBuf(self._vert_fmt_v5[2], colors.shape[0])
            color_vbo.attr_fill("Color", colors)
            vbos = (position_vbo, uv_vbo, color_vbo)
            ibo = self._get_v5_index_buffer(
                indices, allow_cache=backoff or snapshot_bytes <= self._GEOMETRY_CACHE_MAX_BYTES,
            )
            batch = _GPUBatch(type="TRIS", buf=position_vbo, elem=ibo)
            batch.vertbuf_add(uv_vbo)
            batch.vertbuf_add(color_vbo)
            if cacheable:
                # SlimGUI may overwrite its frame views on the next new_frame.
                snapshot = tuple(array.copy(order="C") for array in geometry)
                for array in snapshot:
                    array.flags.writeable = False
                self._geometry_cache = (
                    self._ctx, window_key, shader, self._vert_fmt_v5,
                    snapshot, vbos, ibo, batch,
                )
        except Exception:
            self.invalidate_geometry_cache()
            raise
        if frame_stats.ENABLED:
            frame_stats.count("gpu_batch_build")
            if cacheable:
                frame_stats.count("gpu_cache_bytes", snapshot_bytes)
        return batch

    def begin(self):
        self.font_manager.push_content_font()

    def end(self):
        self.font_manager.pop_font()

    def set_mvp_matrix(self, m, v, p):
        self.M = m
        self.V = v
        self.P = p

    def _update_texture(self, tex: "imgui.TextureData"):
        # OK / DESTROYED / WANT_CREATE / WANT_UPDATES / WANT_DESTROY
        if frame_stats.ENABLED:
            frame_stats.count("tex_check")
        if tex.status == imgui.TextureStatus.WANT_CREATE:
            if frame_stats.ENABLED:
                frame_stats.count("tex_update")
            pixels = np.frombuffer(tex.get_pixels(), dtype=np.uint8) / np.float32(255)
            gpu_buf = gpu.types.Buffer("FLOAT", (tex.width, tex.height, 4), pixels)
            gpu_tex = gpu.types.GPUTexture(gpu_buf.dimensions[:2], data=gpu_buf)
            tex_id = TexturePool.push_tex(gpu_tex)
            tex.set_tex_id(tex_id)
            tex.set_status(imgui.TextureStatus.OK)
        elif tex.status == imgui.TextureStatus.WANT_UPDATES:
            if frame_stats.ENABLED:
                frame_stats.count("tex_update")
            TexturePool.pop_tex(tex.get_tex_id())
            pixels = np.frombuffer(tex.get_pixels(), dtype=np.uint8) / np.float32(255)
            gpu_buf = gpu.types.Buffer("FLOAT", (tex.width, tex.height, 4), pixels)
            gpu_tex = gpu.types.GPUTexture(gpu_buf.dimensions[:2], data=gpu_buf)
            tex_id = TexturePool.push_tex(gpu_tex)
            tex.set_tex_id(tex_id)
            tex.set_status(imgui.TextureStatus.OK)
        elif tex.status == imgui.TextureStatus.WANT_DESTROY and tex.unused_frames > 0:
            self._destroy_texture(tex)

    def _destroy_texture(self, tex: "imgui.TextureData"):
        if frame_stats.ENABLED:
            frame_stats.count("tex_destroy")
        TexturePool.pop_tex(tex.get_tex_id())
        tex.set_tex_id(0)
        tex.set_status(imgui.TextureStatus.DESTROYED)

    def render(self, draw_data: "imgui.DrawData"):
        try:
            self._render_frame(draw_data)
        except Exception:
            self.invalidate_geometry_cache()
            raise

    def _render_frame(self, draw_data: "imgui.DrawData"):

        io = self.io
        shader = self._bl_shader

        display_width, display_height = io.display_size
        fb_scale = draw_data.framebuffer_scale
        fb_width = int(display_width * fb_scale[0])
        fb_height = int(display_height * fb_scale[1])

        if fb_width == 0 or fb_height == 0:
            self.invalidate_geometry_cache()
            return

        if draw_data.textures is not None:
            for tex_data in draw_data.textures:
                self._update_texture(tex_data)

        old_vm = gpu.matrix.get_model_view_matrix()
        old_pm = gpu.matrix.get_projection_matrix()
        gpu.matrix.push()
        try:
            gpu.matrix.load_matrix(self.V @ self.M)
            gpu.matrix.load_projection_matrix(self.P)
            shader.bind()
            gpu.state.blend_set("ALPHA")
            gpu.state.depth_mask_set(False)
            gpu.state.face_culling_set("NONE")
            gpu.state.depth_test_set("LESS_EQUAL" if self.depth_test else "NONE")
            gpu.state.scissor_test_set(True)
            gpu.state.point_size_set(5.0)
            gpu.state.program_point_size_set(False)
            self._render_commands(draw_data, shader)
        finally:
            try:
                if self.depth_test:
                    gpu.state.depth_test_set("NONE")
            finally:
                gpu.matrix.pop()
                gpu.matrix.load_matrix(old_vm)
                gpu.matrix.load_projection_matrix(old_pm)

    def _render_commands(self, draw_data, shader):
        if self._v5_ok is None:
            self._v5_ok = hasattr(draw_data, "get_render_data_merged")
        try:
            if self._v5_ok:
                self.render_ex_v5(draw_data, shader)
            else:
                self.render_ex_v4(draw_data, shader)
        except Exception:
            self.invalidate_geometry_cache()
            if self._v5_ok:
                self._v5_ok = False
                logger.exception("render_ex_v5 failed; falling back to render_ex_v4")
                try:
                    self.render_ex_v4(draw_data, shader)
                except Exception:
                    self._v4_warned = True
                    logger.exception("render_ex_v4 failed; falling back to render_ex_v3")
                    self.render_ex_v3(draw_data, shader)
            else:
                if not self._v4_warned:
                    self._v4_warned = True
                    logger.exception("render_ex_v4 failed; falling back to render_ex_v3")
                self.render_ex_v3(draw_data, shader)

    def render_ex_v5(self, draw_data: "imgui.DrawData", shader: "gpu.types.GPUShader"):
        """v5: DrawData 级整帧合并 —— 所有 command list 合并为三个属性 VBO 和一个 IBO/Batch
        (顶点基址已在 C++ 侧折进索引), 缓存未命中时做 3 次 attr_fill + 1 次建 batch,
        按状态合并连续 draw_range。需要 slimgui >= 0.7.7。"""
        _get_tex = TexturePool.TEXTURE_ID_MAP.get
        _uniform_sampler = shader.uniform_sampler
        _uniform_float = shader.uniform_float

        positions, uvs, colors, indices, cmd_list = draw_data.get_render_data_merged()
        if not cmd_list:
            self.invalidate_geometry_cache()
            return
        stats_on = frame_stats.ENABLED
        stats_count = frame_stats.count
        if stats_on:
            stats_count("render_cmds", len(cmd_list))
            stats_count("render_vertices", int(positions.shape[0]))
            stats_count("render_indices", int(indices.shape[0]))
        _draw_range = None
        if positions.shape[0] and indices.shape[0]:
            batch = self._get_v5_batch(positions, uvs, colors, indices, shader)
            _draw_range = batch.draw_range
        else:
            self.invalidate_geometry_cache()

        # A pending range uses the currently bound texture and clip. Compare
        # that state once, then either extend the range or submit it before
        # any state change; callbacks remain explicit submission boundaries.
        vfx = self._vfx
        unset = object()
        last_tex_id = unset
        last_clip = unset
        pending_start = 0
        pending_count = 0
        draw_range_count = 0

        try:
            for tex_id, clip, idx_offset, elem_count, cb, userdata in cmd_list:
                if cb:
                    if pending_count:
                        if stats_on:
                            draw_range_count += 1
                        _draw_range(shader, elem_start=pending_start, elem_count=pending_count)
                        pending_count = 0
                    if userdata and vfx:
                        vfx.draw_effect(clip, userdata)
                        shader.bind()
                        last_tex_id = unset
                        last_clip = unset
                    continue
                if _draw_range is None or not elem_count:
                    continue
                same_tex = tex_id == last_tex_id
                same_clip = clip == last_clip
                if pending_count:
                    if same_tex and same_clip and pending_start + pending_count == idx_offset:
                        pending_count += elem_count
                        continue
                    if stats_on:
                        draw_range_count += 1
                    _draw_range(shader, elem_start=pending_start, elem_count=pending_count)
                    pending_count = 0
                if not same_tex:
                    tex = _get_tex(tex_id)
                    if tex is None:
                        last_tex_id = unset
                        last_clip = unset
                        continue
                    _uniform_sampler("Texture", tex)
                    last_tex_id = tex_id
                if not same_clip:
                    _uniform_float("ClipRect", clip)
                    last_clip = clip
                pending_start = idx_offset
                pending_count = elem_count

            if pending_count:
                if stats_on:
                    draw_range_count += 1
                _draw_range(shader, elem_start=pending_start, elem_count=pending_count)
        finally:
            if stats_on and draw_range_count:
                stats_count("draw_range", draw_range_count)

    def render_ex_v4(self, draw_data: "imgui.DrawData", shader: "gpu.types.GPUShader"):
        """v4: 用 get_render_data_merged —— 每个 command list 拿到整表折叠索引 + 每命令
        (idx_offset, elem_count), 只建一个 index buffer + 一个 batch, 逐命令用 draw_range
        分段绘制。相比 v3 省掉每命令重建 GPUIndexBuf/GPUBatch, 也省掉 Python 侧的拼接。
        """
        self.invalidate_geometry_cache()
        vert_fmt = self._vert_fmt_v2
        _get_tex = TexturePool.TEXTURE_ID_MAP.get
        _uniform_sampler = shader.uniform_sampler
        _uniform_float = shader.uniform_float

        for cmds in draw_data.commands_lists:
            positions, uvs, colors, indices, cmd_list = cmds.get_render_data_merged()

            vbo = _GPUVertBuf(vert_fmt, positions.shape[0])
            vbo.attr_fill("Position", positions)
            vbo.attr_fill("UV", uvs)
            vbo.attr_fill("Color", colors)

            # 整表一次性建 index buffer + batch (该 list 只有 callback 时 indices 为空, 跳过)
            _draw_range = None
            if indices.shape[0]:
                ibo = _GPUIndexBuf(type="TRIS", seq=indices)
                batch = _GPUBatch(type="TRIS", buf=vbo, elem=ibo)
                _draw_range = batch.draw_range

            for tex_id, clip, idx_offset, elem_count, cb, userdata in cmd_list:
                if cb:
                    if userdata and self._vfx:
                        self._vfx.draw_effect(clip, userdata)
                        shader.bind()  # effect 绑了自己的 shader, 恢复 imgui 的
                    continue
                tex = _get_tex(tex_id)
                if not tex:
                    continue
                _uniform_sampler("Texture", tex)
                _uniform_float("ClipRect", clip)
                _draw_range(shader, elem_start=idx_offset, elem_count=elem_count)

    def render_ex_v3(self, draw_data: "imgui.DrawData", shader: "gpu.types.GPUShader"):
        """v3: 打包所有数据+预切索引, Python侧极简循环"""
        self.invalidate_geometry_cache()
        vert_fmt = self._vert_fmt_v2
        _get_tex = TexturePool.TEXTURE_ID_MAP.get
        _uniform_sampler = shader.uniform_sampler
        _uniform_float = shader.uniform_float

        for cmds in draw_data.commands_lists:
            positions, uvs, colors, cmd_list = cmds.get_render_data()

            vtx_count = positions.shape[0]
            vbo = _GPUVertBuf(vert_fmt, vtx_count)
            vbo.attr_fill("Position", positions)
            vbo.attr_fill("UV", uvs)
            vbo.attr_fill("Color", colors)

            for tex_id, clip, indices, *cb_info in cmd_list:
                cb, userdata = cb_info or (None, None)
                if cb:
                    if userdata and self._vfx:
                        # fragfx 特效按 userdata 在此按序分派绘制。
                        self._vfx.draw_effect(clip, userdata)
                        shader.bind()  # effect绑了自己的 shader, 恢复 imgui 的
                    continue
                tex = _get_tex(tex_id)
                if not tex:
                    continue
                _uniform_sampler("Texture", tex)
                _uniform_float("ClipRect", clip)
                ibo = _GPUIndexBuf(type="TRIS", seq=indices)
                batch = _GPUBatch(type="TRIS", buf=vbo, elem=ibo)
                batch.draw(shader)

    def shutdown(self):
        self.invalidate_geometry_cache()
        ctx = self._ctx
        if ctx is None:
            return
        # Another Studio (second Blender window) may be current or even inside
        # its frame. Platform IO and font teardown act on the current context,
        # and destroying the current context leaves ImGui with no context, so
        # bind ours for the teardown and hand the previous one back afterwards.
        previous = imgui.get_current_context()
        self.ensure_ctx()
        try:
            # Destroy all textures
            for tex in imgui.get_platform_io().textures:
                if tex.ref_count != 1:
                    continue
                self._destroy_texture(tex)
            self.font_manager.destroy()
        finally:
            imgui.destroy_context(ctx)
            self._ctx = None
            if previous is not None and previous is not ctx:
                imgui.set_current_context(previous)
