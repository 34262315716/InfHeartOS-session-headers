# bpy API Pitfalls

The highest-frequency mistakes in AI-written add-on code, with corrections. Sourced from community "AI mistakes" catalogs and Blender release notes.

## 1. Properties: annotation, not assignment

```python
# WRONG - silently ignored as a property; breaks the redo panel
class Bad(bpy.types.Operator):
    distance = bpy.props.FloatProperty(default=0.5)

# RIGHT - annotation form (required since 2.8)
class Good(bpy.types.Operator):
    distance: bpy.props.FloatProperty(name="Distance", default=0.5, min=0.0)
```

Applies to `Operator`, `PropertyGroup`, `AddonPreferences` - every property owner.

## 2. Operator return values and error reporting

```python
def execute(self, context):
    obj = context.active_object
    if obj is None or obj.type != 'MESH':
        self.report({'ERROR'}, "Select a mesh object")
        return {'CANCELLED'}          # never return True/False
    ...
    return {'FINISHED'}
```

- Re-check inputs in `execute` even when `poll` filters, because scripts call `bpy.ops.*` directly and bypass the UI.
- `bl_options = {'REGISTER', 'UNDO'}` for anything that mutates data; without `'UNDO'`, Ctrl-Z skips the operator.
- Use `self.report(...)`, not `print(...)`, for user-visible outcomes.

## 3. bpy.ops in loops

Each `bpy.ops` call runs poll, pushes undo, and re-evaluates the depsgraph.

```python
# WRONG - O(n) depsgraph evaluations
for obj in selected:
    bpy.ops.object.shade_smooth()

# RIGHT - direct data access
for obj in selected:
    if obj.type == 'MESH':
        for poly in obj.data.polygons:
            poly.use_smooth = True
```

For bulk attribute access use `foreach_get` / `foreach_set` with flat buffers:

```python
import numpy as np
count = len(me.vertices)
coords = np.empty(count * 3, dtype=np.float32)
me.vertices.foreach_get("co", coords)
coords[2::3] += 1.0
me.vertices.foreach_set("co", coords)
me.update()
```

(numpy ships with Blender; plain `array.array` also works.)

## 4. bmesh lifecycle

```python
# Object mode: you own the bmesh - free it
bm = bmesh.new()
try:
    bm.from_mesh(me)
    ...
    bm.to_mesh(me)
    me.update()
finally:
    bm.free()

# Edit mode: Blender owns the bmesh - do NOT free
bm = bmesh.from_edit_mesh(me)
...
bmesh.update_edit_mesh(me)
```

Leaked `bmesh.new()` handles and freed edit-mode bmeshes both crash or corrupt.

## 5. Context overrides

The positional dict override was removed in Blender 4.x:

```python
# WRONG (removed API)
bpy.ops.object.delete({"selected_objects": [obj]})

# RIGHT (3.2+)
with bpy.context.temp_override(selected_objects=[obj]):
    bpy.ops.object.delete()
```

`context.active_object` can legitimately be `None` (headless runs, empty selection, deliberate overrides) - always guard.

## 6. poll must be O(1)

`poll` runs on every UI redraw. No scene iteration, no depsgraph evaluation, no imports. Restrict to checks like `context.active_object is not None and context.active_object.type == 'MESH'`.

## 7. Threads and timers

`bpy` is not thread-safe. Background threads must not read or write Blender data; marshal results back via `bpy.app.timers.register`:

```python
def _apply_result():
    bpy.context.scene.mytool.status = "done"
    return None            # None = run once; a float = re-run after that many seconds

threading.Thread(target=lambda: (do_network_work(), bpy.app.timers.register(_apply_result))).start()
```

## 8. Handlers

```python
from bpy.app.handlers import persistent

@persistent                 # without this, the handler is dropped on file load
def on_load(_dummy):
    ...

def register():
    bpy.app.handlers.load_post.append(on_load)

def unregister():
    if on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(on_load)
```

Unremoved handlers survive add-on reloads and stack up duplicate calls - a classic reload-loop bug.

## 9. Depsgraph and evaluated data

Reading render-time results (modifiers applied, animation evaluated) requires the evaluated object:

```python
deps = bpy.context.evaluated_depsgraph_get()
obj_eval = obj.evaluated_get(deps)
me_eval = obj_eval.to_mesh()      # temporary mesh
...
obj_eval.to_mesh_clear()
```

Writing to evaluated data is an error; write to the original datablock.

## 10. Reload-safe module state

`reload_addon` disables the add-on, purges its modules from `sys.modules`, and re-enables it. Code holding references across reloads (class instances stored on `bpy.types`, draw handlers, timers, subscriptions via `bpy.msgbus`) must clean up in `unregister()`. If behavior only breaks on the second reload, look for state that `unregister()` forgot to remove.
