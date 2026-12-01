"""Image-edit modes.

The image editor owns mask layers, prompt composition and submission. Its
state lives in ``layers.py`` and drawing in ``canvas.py``. Pure state helpers
never import SlimGUI so they stay unit-testable without Blender. The
chroma-key surface uses ``editor_surface.py`` for the shared exclusive-window
shell and keeps its pure matte calculation in ``src/chroma_key/matting.py``.
"""
