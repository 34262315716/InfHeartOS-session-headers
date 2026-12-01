from . import color_eyedropper, preview_runtime, preview_textures, preview_video_still, preview_view


def register():
    color_eyedropper.register()
    preview_runtime.register()
    preview_video_still.register()
    preview_view.register()


def unregister():
    from .texture import TexturePool

    preview_view.unregister()
    preview_video_still.unregister()
    preview_runtime.unregister()
    preview_textures.shutdown_workers()
    TexturePool.shutdown()
    color_eyedropper.unregister()
