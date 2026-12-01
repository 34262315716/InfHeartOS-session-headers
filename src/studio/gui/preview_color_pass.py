"""GPU-only correction of native material-preview output."""
from __future__ import annotations

import gpu
from gpu_extras.batch import batch_for_shader


class PreviewColorPass:
    """GPU-only correction; identity keeps native material preview unchanged."""
    def __init__(self) -> None:
        self._scratch = None
        self._shader = None
        self._batch = None

    def apply(self, target: gpu.types.GPUOffScreen, gain: tuple[float, float, float]) -> None:
        # Native material-preview lighting bypasses Scene exposure. Adjust its
        # display-linear output here, before guides/backdrop are composited.
        if self._shader is None:
            info = gpu.types.GPUShaderCreateInfo()
            interface = gpu.types.GPUStageInterfaceInfo('preview_color_uv')
            interface.smooth('VEC2', 'uv')
            info.vertex_in(0, 'VEC2', 'pos')
            info.vertex_out(interface)
            info.sampler(0, 'FLOAT_2D', 'source')
            info.push_constant('VEC3', 'gain')
            info.fragment_out(0, 'VEC4', 'fragColor')
            info.vertex_source('void main(){uv=pos*.5+.5;gl_Position=vec4(pos,0,1);}')
            info.fragment_source('''
                vec3 linearize(vec3 c){return mix(c/12.92,pow((c+.055)/1.055,vec3(2.4)),step(vec3(.04045),c));}
                vec3 encode(vec3 c){return mix(c*12.92,1.055*pow(max(c,vec3(0)),vec3(1./2.4))-.055,step(vec3(.0031308),c));}
                void main(){
                    vec4 c=texture(source,uv);
                    vec3 straight=c.a>1e-6 ? max(c.rgb/c.a,vec3(0)) : vec3(0);
                    fragColor=vec4(encode(linearize(straight)*gain)*c.a,c.a);
                }
            ''')
            self._shader = gpu.shader.create_from_info(info)
            self._batch = batch_for_shader(self._shader, 'TRI_FAN', {'pos':((-1,-1),(1,-1),(1,1),(-1,1))})
        if self._scratch is None or (self._scratch.width, self._scratch.height) != (target.width, target.height):
            if self._scratch is not None:
                self._scratch.free()
            self._scratch = gpu.types.GPUOffScreen(target.width, target.height, format='RGBA16F')
        blend, depth, mask = gpu.state.blend_get(), gpu.state.depth_test_get(), gpu.state.depth_mask_get()
        try:
            gpu.state.blend_set('NONE')
            gpu.state.depth_test_set('NONE')
            gpu.state.depth_mask_set(False)
            for destination, source, multiplier in ((self._scratch,target.texture_color,(1,1,1)),(target,self._scratch.texture_color,gain)):
                with destination.bind():
                    self._shader.bind()
                    self._shader.uniform_sampler('source',source)
                    self._shader.uniform_float('gain',multiplier)
                    self._batch.draw(self._shader)
        finally:
            gpu.state.blend_set(blend)
            gpu.state.depth_test_set(depth)
            gpu.state.depth_mask_set(mask)

    def free(self) -> None:
        if self._scratch is not None:
            self._scratch.free()
            self._scratch = None
