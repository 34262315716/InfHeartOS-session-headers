"""Scene refinement: frozen targets, reversible model versions and orchestration."""


def register():
    from .versions import register as register_versions
    from .image_scene import register_image_scene
    register_versions()
    register_image_scene()


def unregister():
    from .versions import unregister as unregister_versions
    from .image_scene import unregister_image_scene
    unregister_image_scene()
    unregister_versions()
