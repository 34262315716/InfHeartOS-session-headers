"""Offline child Blender packs a private scene snapshot, never its source file."""
from pathlib import Path
import sys
import bpy

path = Path(sys.argv[sys.argv.index('--') + 1]).resolve()
bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
# Pack eligible images/fonts in this private process. Missing dependencies must
# remain visible errors rather than publishing a supposedly portable snapshot.
for image in bpy.data.images:
    if image.source == 'FILE' and not image.packed_file and not Path(bpy.path.abspath(image.filepath)).is_file():
        raise RuntimeError('Model texture is missing: ' + image.filepath)
bpy.ops.file.pack_all()
for image in bpy.data.images:
    if image.source in {'FILE', 'GENERATED'} and not image.packed_file:
        image.pack()
bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True, check_existing=False)
