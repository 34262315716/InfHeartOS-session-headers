import bpy

addon_keymaps = []

_SETTINGS_KEYMAP_NAME = "3D View"
_SETTINGS_KEYMAP_SPACE_TYPE = "VIEW_3D"
_SETTINGS_KEYMAP_EVENT = "ACCENT_GRAVE"
_SETTINGS_KEYMAP_SHIFT = False


def register():

    kc = bpy.context.window_manager.keyconfigs.addon
    if kc:
        km = kc.keymaps.new(
            name=_SETTINGS_KEYMAP_NAME,
            space_type=_SETTINGS_KEYMAP_SPACE_TYPE,
            region_type="WINDOW",
        )
        kmi = km.keymap_items.new(
            # Blender exposes the physical tilde/grave key as ACCENT_GRAVE.
            # Route it through the existing entry operator so the shortcut
            # toggles the whole AI Studio surface, not the settings dialog.
            "bas.open_ai_studio",
            type=_SETTINGS_KEYMAP_EVENT,
            value="PRESS",
            alt=True,
            shift=_SETTINGS_KEYMAP_SHIFT,
        )
        addon_keymaps.append((km, kmi))

        km = kc.keymaps.new(name='Sequencer', space_type='SEQUENCE_EDITOR')
        kmi = km.keymap_items.new('wm.tool_set_by_id', type='C', value='PRESS')
        kmi.properties.name = 'builtin.blade'
        addon_keymaps.append((km, kmi))
        kmi = km.keymap_items.new('wm.tool_set_by_id', type='V', value='PRESS')
        kmi.properties.name = 'builtin.select_box'
        addon_keymaps.append((km, kmi))

        # Addon keymaps run before Blender's default Ctrl+Q, so running agents
        # get a confirmation instead of being killed mid-turn.
        km = kc.keymaps.new(name='Window', space_type='EMPTY')
        kmi = km.keymap_items.new('bas.quit_guard', type='Q', value='PRESS', ctrl=True)
        addon_keymaps.append((km, kmi))


def unregister():
    for km, kmi in addon_keymaps:
        km.keymap_items.remove(kmi)
    addon_keymaps.clear()
