# Add-on Architecture Reference

Extension vs legacy format, manifest rules, file layout, and registration patterns.

## Choosing a format

| | Extension (recommended) | Legacy add-on |
|---|---|---|
| Metadata | `blender_manifest.toml` | `bl_info` dict in `__init__.py` |
| Blender support | 4.2+ | all versions (deprecated, still loads) |
| Module name at runtime | `bl_ext.<repository>.<id>` (e.g. `bl_ext.user_default.my_tool`) | plain module name |
| Imports between own modules | relative imports required | relative imports recommended |
| Third-party dependencies | bundle Python wheels via manifest | not supported cleanly |
| Distribution | extensions.blender.org / zip | zip ("Install legacy Add-on") |

Both formats may coexist in one add-on (manifest wins on 4.2+; `bl_info` is the pre-4.2 fallback).

## blender_manifest.toml

```toml
schema_version = "1.0.0"

id = "my_tool"                 # valid Python identifier; conventionally equals the folder name
version = "0.1.0"              # semantic version
name = "My Tool"
tagline = "One line description"   # HARD LIMIT 64 chars, must NOT end with a period
maintainer = "Name <email@example.com>"
type = "add-on"

blender_version_min = "4.2.0"

license = ["SPDX:GPL-2.0-or-later"]   # ARRAY of strings, not a bare string
copyright = ["2026 Author Name"]      # array as well

# Optional:
# website = "https://..."
# tags = ["Object", "Mesh"]           # must come from Blender's known tag list
# permissions = { files = "Import/export data files", network = "Fetch updates" }
```

Validator traps (all rejected by `blender --command extension validate` and the UI):

- `tagline` longer than 64 chars or ending with `.`
- `license` / `copyright` written as bare strings instead of arrays
- `id` that is not a valid Python identifier
- unknown `tags`

Extensions are sandbox-declared: without `permissions`, the platform assumes no network/file/clipboard access. Extensions must not write into their own installation directory; use `bpy.utils.extension_path_user(__package__, path="...", create=True)` for per-user data.

## Legacy bl_info

```python
bl_info = {
    "name": "My Tool",
    "author": "Author Name",
    "version": (0, 1, 0),
    "blender": (3, 6, 0),        # minimum Blender version as a tuple
    "location": "View3D > Sidebar > My Tool",
    "description": "One line description",
    "category": "Object",
}
```

## File layout

```
my_tool/
  blender_manifest.toml   # or bl_info inside __init__.py for legacy
  __init__.py             # registration entry point ONLY
  operators.py
  panels.py
  properties.py
  utils.py                # pure helpers; keep bpy usage minimal for testability
```

Keep `__init__.py` thin. Everything importable without `bpy` side effects is easier to reload and to test headlessly.

## Registration pattern

```python
import bpy
from bpy.utils import register_classes_factory

from . import operators, panels, properties   # RELATIVE imports

classes = (
    properties.MYTOOL_PG_settings,     # PropertyGroups FIRST
    operators.OBJECT_OT_mytool_run,
    panels.VIEW3D_PT_mytool,
)

_register, _unregister = register_classes_factory(classes)

def register():
    _register()
    bpy.types.Scene.mytool = bpy.props.PointerProperty(type=properties.MYTOOL_PG_settings)

def unregister():
    del bpy.types.Scene.mytool         # delete bound props BEFORE unregistering classes
    _unregister()                      # factory unregisters in reverse order
```

Rules encoded above:

1. `register_classes_factory` registers forward and unregisters in reverse; hand-written loops frequently get the reverse wrong.
2. A `PropertyGroup` must be registered before any class referencing it via `PointerProperty` / `CollectionProperty`.
3. Bound properties (`bpy.types.Scene.mytool`) must be deleted before their `PropertyGroup` class is unregistered, or reload/unregister fails and leaks.
4. Class naming follows `CATEGORY_TYPE_name`: `OBJECT_OT_mytool_run`, `VIEW3D_PT_mytool`, `MYTOOL_PG_settings`; `bl_idname` of an operator must be `category.name` (e.g. `object.mytool_run`).

## Preferences

```python
class MyToolPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__          # NEVER a hardcoded module name

    api_key: bpy.props.StringProperty(name="API Key", subtype='PASSWORD')

    def draw(self, context):
        self.layout.prop(self, "api_key")

# access:
prefs = bpy.context.preferences.addons[__package__].preferences
```

`__package__` is what makes the same code work as a legacy add-on and as `bl_ext.<repo>.<id>`. Sub-packages needing the top-level identifier should import the top package relatively instead of manipulating `__package__`.

## Keymaps

Register in `register()`, store the (km, kmi) pairs, and remove them in `unregister()`:

```python
_keymaps: list = []

def register():
    ...
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc:  # kc is None in background mode
        km = kc.keymaps.new(name="3D View", space_type='VIEW_3D')
        kmi = km.keymap_items.new("object.mytool_run", type='J', value='PRESS', ctrl=True)
        _keymaps.append((km, kmi))

def unregister():
    for km, kmi in _keymaps:
        km.keymap_items.remove(kmi)
    _keymaps.clear()
    ...
```

## Migrating legacy -> extension

1. Add `blender_manifest.toml`; move metadata out of `bl_info` (keep `bl_info` only if pre-4.2 support is required).
2. Convert absolute self-imports (`import my_tool.utils`) to relative (`from . import utils`).
3. Replace hardcoded module names with `__package__` (preferences access, keymap idnames stay unchanged).
4. Move any writes into the add-on's own folder to `bpy.utils.extension_path_user(__package__, ...)`.
5. Bundle third-party libraries as wheels declared in the manifest instead of vendoring or pip-installing.
6. Package: zip the folder so the manifest sits at the zip root's single top-level directory.
