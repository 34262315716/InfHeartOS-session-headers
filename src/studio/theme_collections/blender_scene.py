"""Main-thread parametric assets and stable, locally editable theme instances."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import tempfile

import bpy
from mathutils import Matrix, Euler

from ..assets.import_service import AssetImportService
from ..core.model_import import import_model_into_scene
from .plan import ThemeSlot, ThemeScene
from .service import ThemeCollectionService


def _material(slot: ThemeSlot) -> bpy.types.Material:
    signature = json.dumps([slot.color, sorted(slot.capabilities)])
    token = hashlib.sha256(signature.encode()).hexdigest()[:16]
    for candidate in bpy.data.materials:
        if candidate.get('theme_material') == token:
            return candidate
    material = bpy.data.materials.new('Theme material · ' + token)
    material['theme_material'] = token
    material.diffuse_color = (*slot.color, 1)
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = (*slot.color, 1)
    bsdf.inputs['Roughness'].default_value = .36
    bsdf.inputs['Metallic'].default_value = .7 if 'mechanical' in slot.capabilities else .15
    if 'emissive' in slot.capabilities:
        bsdf.inputs['Emission Color'].default_value = (*slot.color, 1)
        bsdf.inputs['Emission Strength'].default_value = 3
    if 'transparent' in slot.capabilities:
        bsdf.inputs['Transmission Weight'].default_value = .9
        bsdf.inputs['IOR'].default_value = 1.45
    return material


def _box(name: str, size: tuple, location: tuple, material: bpy.types.Material,
         collection: bpy.types.Collection, parent: bpy.types.Object | None = None) -> bpy.types.Object:
    x, y, z = (v * .5 for v in size)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),(-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)], [],
        [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
    mesh.materials.append(material)
    item = bpy.data.objects.new(name, mesh)
    collection.objects.link(item)
    item.parent = parent
    item.location = location
    return item


def create_module(slot: ThemeSlot, collection: bpy.types.Collection) -> bpy.types.Object:
    root = bpy.data.objects.new(slot.name, None)
    collection.objects.link(root)
    material = _material(slot)
    x, y, z = slot.size
    if slot.kind == 'material':
        _box(slot.name, (x,y,z), (0,0,z/2), material, collection, root)
    elif slot.recipe == 'cylinder':
        vertices = [(math.cos(i*math.tau/32)*x/2, math.sin(i*math.tau/32)*y/2, h) for h in (0,z) for i in range(32)]
        faces = [tuple(reversed(range(32))), tuple(range(32,64))] + [(i,(i+1)%32,(i+1)%32+32,i+32) for i in range(32)]
        mesh = bpy.data.meshes.new(slot.name)
        mesh.from_pydata(vertices, [], faces)
        mesh.materials.append(material)
        item = bpy.data.objects.new(slot.name, mesh)
        collection.objects.link(item)
        item.parent = root
    elif slot.recipe == 'fence':
        for px in (-x/2, x/2):
            _box('Post', (.06,.06,z), (px,0,z/2), material, collection, root)
        for height in (.15,z-.1):
            _box('Rail', (x,.045,.04), (0,0,height), material, collection, root)
        for i in range(max(2, min(32, int(x/.2)))):
            px=-x/2+x*(i+1)/(max(2,min(32,int(x/.2)))+1)
            _box('Bar', (.02,.02,z-.25), (px,0,z/2), material, collection, root)
    elif slot.recipe == 'workbench':
        _box('Top', (x,y,.1), (0,0,z-.05), material, collection, root)
        for px in (-x*.42,x*.42):
            for py in (-y*.42,y*.42):
                _box('Leg', (.07,.07,z-.1), (px,py,(z-.1)/2), material, collection, root)
    elif slot.recipe == 'mechanical_arm':
        _box('Base', (x,y,z*.12), (0,0,z*.06), material, collection, root)
        previous = root
        for index, height in enumerate((z*.45,z*.35,z*.2)):
            pivot = bpy.data.objects.new('Joint ' + str(index + 1), None)
            collection.objects.link(pivot)
            pivot.parent = previous
            pivot.location.z = z*.12 if index == 0 else (z*.45 if index == 1 else z*.35)
            pivot['theme_joint_axis'] = 'Z' if index == 0 else 'Y'
            _box('Link', (x*.2,y*.2,height), (0,0,height/2), material, collection, pivot)
            pivot.rotation_euler[1] = .25 * index
            previous = pivot
        root['theme_capability'] = 'mechanical_pivot_sample'
    else:
        _box(slot.name, slot.size, (0,0,z/2), material, collection, root)
    return root


def build_asset(owner: ThemeCollectionService, key: str, slot_id: str, digest: str) -> str:
    plan = owner.validate_slot(key, slot_id, digest)
    slot = plan.slot(slot_id)
    if slot.route != 'parametric':
        raise ValueError('This asset is not a parametric module')
    collection = bpy.data.collections.new('Theme export')
    before_materials = set(bpy.data.materials)
    try:
        create_module(slot, collection)
        with tempfile.TemporaryDirectory(prefix='iho-theme-') as directory:
            path = Path(directory) / (slot.id + '.blend')
            bpy.data.libraries.write(str(path), {collection}, fake_user=True, compress=True)
            asset = AssetImportService(owner.store).import_file(path, display_name=slot.name)
            owner.bind_asset(key, slot.id, asset.id, digest)
            return asset.id
    finally:
        for item in list(collection.objects):
            data = item.data
            bpy.data.objects.remove(item, do_unlink=True)
            if isinstance(data, bpy.types.Mesh) and data.users == 0:
                bpy.data.meshes.remove(data)
        bpy.data.collections.remove(collection)
        for material in set(bpy.data.materials) - before_materials:
            if material.users == 0:
                bpy.data.materials.remove(material)


def _matrix_values(item: bpy.types.Object) -> list[float]:
    return [v for row in item.matrix_basis for v in row]


def _rna_values(value: bpy.types.bpy_struct) -> dict:
    result = {}
    for prop in value.bl_rna.properties:
        key = prop.identifier
        if key == 'rna_type' or prop.is_readonly:
            continue
        if prop.type in {'BOOLEAN', 'INT', 'FLOAT', 'STRING', 'ENUM'}:
            raw = value.path_resolve(key)
            result[key] = raw if isinstance(raw, (str, int, float, bool)) else sorted(raw) if isinstance(raw, set) else list(raw)
        elif prop.type == 'POINTER':
            raw = value.path_resolve(key)
            if isinstance(raw, bpy.types.ID):
                result[key] = raw.name_full
    return result


def _node_signature(tree: bpy.types.NodeTree, seen: set[str]) -> dict:
    if tree.name_full in seen:
        return {'tree': tree.name_full}
    seen.add(tree.name_full)
    nodes = []
    for node in tree.nodes:
        inputs = []
        for socket in node.inputs:
            if 'default_value' in socket.bl_rna.properties:
                raw = socket.path_resolve('default_value')
                inputs.append((socket.identifier, raw.name_full if isinstance(raw, bpy.types.ID) else raw if raw is None or isinstance(raw, (str, int, float, bool)) else list(raw)))
        entry = [_rna_values(node), inputs]
        if node.type == 'GROUP' and node.node_tree:
            entry.append(_node_signature(node.node_tree, seen))
        nodes.append(entry)
    links = [(link.from_node.name, link.from_socket.identifier, link.to_node.name, link.to_socket.identifier) for link in tree.links]
    return {'nodes': nodes, 'links': links}


def _content_signature(root: bpy.types.Object) -> str:
    data = []
    for item in sorted([root, *root.children_recursive], key=lambda o: o.name):
        mesh = item.data
        geometry = ([(tuple(v.co)) for v in mesh.vertices],
                    [(tuple(face.vertices), face.material_index, face.use_smooth) for face in mesh.polygons],
                    [[tuple(loop.uv) for loop in layer.data] for layer in mesh.uv_layers]) if isinstance(mesh, bpy.types.Mesh) else ()
        materials = []
        for slot in item.material_slots:
            material = slot.material
            if material:
                materials.append([material.name_full, _rna_values(material),
                                  _node_signature(material.node_tree, set()) if material.node_tree else {}])
        data.append([item.name, item.parent.name if item.parent else '',
                     _matrix_values(item) if item != root else [], geometry, materials,
                     [_rna_values(modifier) for modifier in item.modifiers]])
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _manual(item: bpy.types.Object) -> bool:
    baseline = item.get('theme_transform', [])
    transform_changed = bool(baseline) and any(abs(a-b)>1e-5 for a,b in zip(baseline, _matrix_values(item)))
    content = item.get('theme_content', '')
    return transform_changed or (bool(content) and content != _content_signature(item))


def scene_diff(owner: ThemeCollectionService, key: str, scene: ThemeScene, *, graybox: bool) -> list[dict]:
    theme = owner.get(key).theme
    roots = {o['theme_instance']: o for o in bpy.context.scene.objects if o.get('theme_collection') == key and o.get('theme_scene') == scene.id and o.get('theme_instance')}
    result = []
    for instance in scene.instances:
        root = roots.pop(instance.id, None)
        asset_id = theme['results'].get(instance.slot_id, '')
        if root and (_manual(root) or instance.locked):
            action = 'keep'
        elif not root:
            action = 'add'
        elif root.get('theme_asset') != ('graybox' if graybox else asset_id):
            action = 'replace'
        else:
            target = Matrix.LocRotScale(instance.location, Euler(instance.rotation).to_quaternion(), instance.scale)
            action = 'move' if any(abs(a-b)>1e-5 for a,b in zip(_matrix_values(root), [v for row in target for v in row])) else 'keep'
        if root and action == 'keep' and bool(root.get('theme_locked')) != instance.locked:
            action = 'lock'
        result.append(dict(id=instance.id, action=action, locked=bool(root and _manual(root)) or instance.locked))
    result.extend(dict(id=key, action='keep' if _manual(root) or root.get('theme_locked') else 'remove', locked=bool(_manual(root) or root.get('theme_locked'))) for key,root in roots.items())
    return result


def _remove_tree(root: bpy.types.Object) -> None:
    for child in list(root.children):
        _remove_tree(child)
    data = root.data
    materials = [slot.material for slot in root.material_slots if slot.material]
    bpy.data.objects.remove(root, do_unlink=True)
    if isinstance(data, bpy.types.Mesh) and data.users == 0:
        bpy.data.meshes.remove(data)
    for material in materials:
        if material.users == 0:
            bpy.data.materials.remove(material)


def assemble(owner: ThemeCollectionService, key: str, scene_id: str, digest: str, *, graybox: bool = False) -> list[dict]:
    plan = owner.validate_execution(key, digest)
    scene = next(s for s in plan.scenes if s.id == scene_id)
    if not graybox:
        owner.validate_samples(key, plan)
        for slot_id in {item.slot_id for item in scene.instances}:
            asset_id = owner.get(key).theme['results'].get(slot_id, '')
            if asset_id:
                actual = owner._references(owner.store.load(), [asset_id])[asset_id]
                if actual != owner.get(key).theme.get('result_hashes', {}).get(slot_id):
                    raise ValueError('A produced asset changed; bind it again before continuing')
    changes = scene_diff(owner, key, scene, graybox=graybox)
    theme = owner.get(key).theme
    snapshot = owner.store.load()
    roots = {o['theme_instance']: o for o in bpy.context.scene.objects if o.get('theme_collection') == key and o.get('theme_scene') == scene.id and o.get('theme_instance')}
    staged: dict[str, bpy.types.Object] = {}
    before = set(bpy.data.objects)
    before_collections = set(bpy.data.collections)
    before_meshes = set(bpy.data.meshes)
    before_materials = set(bpy.data.materials)
    moved = {k: (o.matrix_basis.copy(), list(o.get('theme_transform', [])), bool(o.get('theme_locked')), o.get('theme_content', '')) for k,o in roots.items()}
    known = {m.get('theme_material'): m for m in before_materials if m.get('theme_material')}
    target = bpy.data.collections.new('Theme · ' + scene.name)
    bpy.context.scene.collection.children.link(target)
    try:
        for instance in scene.instances:
            change = next(c for c in changes if c['id'] == instance.id)
            if change['action'] not in {'add', 'replace'}:
                continue
            slot = plan.slot(instance.slot_id)
            asset_id = theme['results'].get(slot.id, '')
            if graybox:
                root = create_module(ThemeSlot(id=slot.id, name=slot.name, route='parametric', size=slot.size, color=slot.color), target)
            else:
                asset = snapshot.assets.get(asset_id)
                if asset is None or asset.hidden or asset.media_type.value != 'model':
                    raise ValueError('Complete or bind every scene model before assembly: ' + slot.name)
                names = import_model_into_scene(str(owner.store.managed_path(asset)))
                imported = [bpy.data.objects[n] for n in names]
                if not imported:
                    raise ValueError('Model import produced no objects')
                root = bpy.data.objects.new(slot.name, None)
                target.objects.link(root)
                imported_set = set(imported)
                for item in imported:
                    if item.parent not in imported_set:
                        item.parent = root
                    for current in list(item.users_collection):
                        current.objects.unlink(item)
                    target.objects.link(item)
                # Appended copies with the same theme material share one datablock.
                for item in imported:
                    if isinstance(item.data, bpy.types.Mesh):
                        for index, material in enumerate(item.data.materials):
                            token = material.get('theme_material') if material else ''
                            if token:
                                if token in known:
                                    item.data.materials[index] = known[token]
                                else:
                                    known[token] = material
            root['theme_collection'], root['theme_scene'], root['theme_instance'] = key, scene.id, instance.id
            root['theme_asset'] = 'graybox' if graybox else asset_id
            staged[instance.id] = root
        # Stage every import before replacing existing user-visible instances.
        for instance in scene.instances:
            change = next(c for c in changes if c['id'] == instance.id)
            if change['action'] in {'keep', 'lock'}:
                roots[instance.id]['theme_locked'] = instance.locked
                continue
            root = staged.get(instance.id) or roots[instance.id]
            root.location, root.rotation_euler, root.scale = instance.location, instance.rotation, instance.scale
            root['theme_transform'] = _matrix_values(root)
            root['theme_locked'] = instance.locked
            root['theme_content'] = _content_signature(root)
        owner.scene_receipt(key, scene.id, {'digest': digest, 'graybox': graybox, 'changes': changes})
    except Exception:
        for item in set(bpy.data.objects) - before:
            bpy.data.objects.remove(item, do_unlink=True)
        for ident, (matrix, baseline, locked, content) in moved.items():
            roots[ident].matrix_basis = matrix
            roots[ident]['theme_transform'] = baseline
            roots[ident]['theme_locked'] = locked
            roots[ident]['theme_content'] = content
        for collection in set(bpy.data.collections) - before_collections:
            bpy.data.collections.remove(collection)
        for mesh in set(bpy.data.meshes) - before_meshes:
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        for material in set(bpy.data.materials) - before_materials:
            if material.users == 0:
                bpy.data.materials.remove(material)
        raise
    for change in changes:
        if change['action'] in {'replace', 'remove'} and change['id'] in roots:
            _remove_tree(roots[change['id']])
    for collection in set(bpy.data.collections) - before_collections:
        if not collection.objects and not collection.children:
            bpy.data.collections.remove(collection)
    for material in set(bpy.data.materials) - before_materials:
        if material.users == 0:
            bpy.data.materials.remove(material)
    return changes


def save_scene_asset(owner: ThemeCollectionService, key: str, scene_id: str) -> str:
    """Save the assembled objects as a reusable existing-library .blend asset."""
    roots = [o for o in bpy.context.scene.objects if o.get('theme_collection') == key and o.get('theme_scene') == scene_id]
    if not roots:
        raise ValueError('Assemble the scene before saving it as an asset')
    collection = bpy.data.collections.new('Theme scene export')
    try:
        for root in roots:
            for item in [root, *root.children_recursive]:
                if item.name not in collection.objects:
                    collection.objects.link(item)
        with tempfile.TemporaryDirectory(prefix='iho-theme-scene-') as directory:
            path = Path(directory) / (scene_id + '.blend')
            bpy.data.libraries.write(str(path), {collection}, fake_user=True, compress=True)
            asset = AssetImportService(owner.store).import_file(path, display_name=owner.get(key).name + ' · ' + scene_id)
            owner.store.assign_collection([asset.id], key)
            receipt = dict(owner.get(key).theme['scenes'].get(scene_id, {}), asset_id=asset.id)
            owner.scene_receipt(key, scene_id, receipt)
            return asset.id
    finally:
        bpy.data.collections.remove(collection)
