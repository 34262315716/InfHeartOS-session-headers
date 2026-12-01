# Verification Recipes

Concrete `run_python` / `run_command` snippets for the develop-reload-verify loop. Keep every `run_python` snippet short: it executes on Blender's main thread and freezes the UI until it returns.

## Match the installed module to the workspace

Run once before editing, so edits target files Blender actually loads:

```python
import addon_utils
needle = "my_tool"   # part of the module name or path
for mod in addon_utils.modules():
    name = mod.__name__
    if needle in name or needle in (mod.__file__ or ""):
        default, enabled = addon_utils.check(name)
        print(name, "| enabled:", enabled, "|", mod.__file__)
```

- If `__file__` is inside the workspace: edit + `reload_addon` directly.
- If it points elsewhere (installed copy): agree with the user on a sync step - either bind the installed location as the workspace, or edit the workspace and reinstall/copy before each reload. State which one is in effect.

## Install and enable a new add-on

Legacy add-on living in the workspace: copy or link it into the user scripts add-on directory, then enable:

```python
import bpy, addon_utils
target = bpy.utils.user_resource('SCRIPTS', path="addons", create=True)
print(target)   # copy the add-on folder here with run_command, then:
```

```python
import addon_utils
addon_utils.enable("my_tool", default_set=True, persistent=True)
```

Extension zip: prefer asking the user to use Preferences -> Get Extensions -> Install from Disk. The equivalent operator exists under `bpy.ops.extensions`; if you need it, introspect first (`run_python`: `print(bpy.ops.extensions.package_install_files.get_rna_type().functions.keys() if hasattr(bpy.ops, "extensions") else "n/a")`) rather than guessing the signature. After install, `list_addons` shows the final `bl_ext.<repo>.<id>` name.

## Verify registration after reload_addon

```python
import bpy
ok = []
ok.append(("operator", hasattr(bpy.types, "OBJECT_OT_mytool_run")))
ok.append(("panel", hasattr(bpy.types, "VIEW3D_PT_mytool")))
ok.append(("scene prop", hasattr(bpy.types.Scene, "mytool")))
print(ok)
```

`hasattr(bpy.types, "<ClassName>")` works for any registered class. For an operator you can also check `bpy.ops.object.mytool_run.poll()` (returns bool without running).

## Run an operator safely

```python
import bpy
op = bpy.ops.object.mytool_run
print("poll:", op.poll())
if op.poll():
    result = op()
    print("result:", result)
```

Only run mutating operators when the user expects it - this executes in their live scene. For destructive tests, build a throwaway datablock first (`bpy.data.meshes.new(...)`) or use headless Blender (below).

## Inspect state and properties

```python
import bpy
s = bpy.context.scene.mytool
print({p.identifier: getattr(s, p.identifier) for p in s.bl_rna.properties if not p.is_readonly})
```

## Headless smoke test (clean environment)

Scene-independent or destructive tests belong in a subprocess, not the user's session. Get the binary path with `run_python`:

```python
import bpy; print(bpy.app.binary_path)
```

Write a test script into the workspace, then via `run_command`:

```
"<binary_path>" -b --factory-startup --python tests/smoke.py --python-exit-code 1
```

- `-b` background, `--factory-startup` ignores user prefs/add-ons, `--python-exit-code 1` makes unhandled Python exceptions fail the command (otherwise Blender exits 0 and hides the failure).
- Inside the script, enable the add-on from its source location by appending the workspace parent to `sys.path` + `addon_utils.enable`, or install it first.
- Assert with plain `assert`/`sys.exit(1)`; print evidence so the command output shows what was checked.

## Reading errors

- `reload_addon` returns the disable/enable traceback in its result - read it bottom-up; the first frame inside the add-on's own files is usually the fix site.
- `run_python` returns the exception traceback plus captured stdout/stderr.
- Register-time errors ("already registered", "missing bl_rna") usually mean unregister() didn't clean up - see pitfall 10 in `references/api-pitfalls.md`.
