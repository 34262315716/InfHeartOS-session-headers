"""Frozen board requests and bounded, transactional editable scene assembly.

All Blender access is main-thread-only. Plans contain data, never Python code.
Source requests live on their board and successful plans live in the new Scene,
so retries, renames, save/reopen and asynchronous Genesis runs keep their target.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
from threading import current_thread, main_thread
from uuid import uuid4

SLOT_ID_PROP = "iho_scene_slot_uuid"
SLOT_DATA_PROP = "iho_scene_slot"
SCENE_PLAN_PROP = "iho_reference_scene"
REQUESTS_PROP = "iho_scene_requests"
REFERENCE_PROP = "iho_scene_reference_image"
MAX_SLOTS = 64
MAX_PARTS = 256
PRIMITIVES = ("cube", "sphere", "cylinder", "cone")
_AUTHORIZED_REQUESTS = {}


def _clear_authorizations(*_args):
    _AUTHORIZED_REQUESTS.clear()


def register_image_scene():
    """A restored file never inherits permission from an old in-flight run."""
    import bpy
    bpy.app.handlers.persistent(_clear_authorizations)
    if _clear_authorizations not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_clear_authorizations)


def unregister_image_scene():
    import bpy
    while _clear_authorizations in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_clear_authorizations)
    _clear_authorizations()


def _authorize(snapshot):
    register_image_scene()
    _AUTHORIZED_REQUESTS[snapshot["request_id"]] = snapshot["document_id"]


def cancel_scene_request(request_id):
    """Revoke an in-flight draft before cancelling its Genesis worker."""
    _main_thread()
    _AUTHORIZED_REQUESTS.pop(str(request_id), None)


def _main_thread():
    if current_thread() is not main_thread():
        raise RuntimeError("Scene refinement must run on Blender's main thread")


def _record(value, name, allowed):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {name} fields: {', '.join(sorted(unknown))}")
    return value


def _number(value, name, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be a finite number between {low} and {high}")
    return float(value)


def _vector(value, name, length=3, low=-10000, high=10000):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{name} must contain {length} numbers")
    return [_number(v, name, low, high) for v in value]


def _label(value, name):
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise ValueError(f"{name} must be a nonempty string of at most 128 characters")
    return value.strip()


def _part(value):
    _record(value, "part", ("primitive", "location", "rotation", "dimensions", "color"))
    primitive = value.get("primitive", "cube")
    if primitive not in PRIMITIVES:
        raise ValueError("Primitive must be cube, sphere, cylinder or cone")
    return dict(primitive=primitive,
        location=_vector(value.get("location", [0, 0, 0]), "part location"),
        rotation=_vector(value.get("rotation", [0, 0, 0]), "part rotation", low=-360, high=360),
        dimensions=_vector(value.get("dimensions", [1, 1, 1]), "part dimensions", low=.001, high=10000),
        color=_vector(value.get("color", [.5, .5, .5]), "part color", low=0, high=1))


def validate_plan(value):
    """Reject the complete batch before creating any Blender datablock."""
    _record(value, "plan", ("name", "objects", "camera", "lights", "world_color"))
    objects = value.get("objects")
    if not isinstance(objects, list) or not 1 <= len(objects) <= MAX_SLOTS:
        raise ValueError(f"Plan requires 1–{MAX_SLOTS} objects")
    result, keys, total = [], set(), 0
    for item in objects:
        _record(item, "object", ("key", "name", "location", "rotation", "parts", "source_region",
                                  "support_key", "refinement_priority", "refinement_reason"))
        key = _label(item.get("key"), "object key")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", key) or key in keys:
            raise ValueError("Object keys must be unique ASCII letters, digits, underscores or hyphens")
        keys.add(key)
        parts = item.get("parts")
        if not isinstance(parts, list) or not parts:
            raise ValueError("Each object requires at least one primitive part")
        total += len(parts)
        if total > MAX_PARTS:
            raise ValueError(f"Plan exceeds {MAX_PARTS} primitive parts")
        region = _vector(item.get("source_region"), "source region [left, top, right, bottom]", 4, 0, 1)
        if region[0] >= region[2] or region[1] >= region[3]:
            raise ValueError("Source region must have positive width and height")
        priority = item.get("refinement_priority", 0)
        if type(priority) is not int or not 0 <= priority <= 3:
            raise ValueError("Refinement priority must be an integer from 0 to 3")
        support = item.get("support_key", "")
        if not isinstance(support, str):
            raise ValueError("Support key must be a string")
        reason = item.get("refinement_reason", "")
        if not isinstance(reason, str) or len(reason) > 300:
            raise ValueError("Refinement reason must be at most 300 characters")
        result.append(dict(key=key, name=_label(item.get("name", key), "object name"),
            location=_vector(item.get("location", [0, 0, 0]), "object location"),
            rotation=_vector(item.get("rotation", [0, 0, 0]), "object rotation", low=-360, high=360),
            parts=[_part(part) for part in parts], source_region=region,
            support_key=support, refinement_priority=priority, refinement_reason=reason))
    parents = {item["key"]: item["support_key"] for item in result}
    for key, support in parents.items():
        if support and support not in keys:
            raise ValueError(f"Unknown support object: {support}")
        chain = {key}
        while support:
            if support in chain:
                raise ValueError("Support relationships cannot contain a cycle")
            chain.add(support)
            support = parents[support]
    camera = value.get("camera", {})
    _record(camera, "camera", ("location", "target", "lens", "type", "ortho_scale", "resolution"))
    cam = dict(location=_vector(camera.get("location", [8, -10, 7]), "camera location"),
               target=_vector(camera.get("target", [0, 0, 1]), "camera target"),
               lens=_number(camera.get("lens", 50), "camera lens", 10, 200),
               type=camera.get("type", "PERSP"),
               ortho_scale=_number(camera.get("ortho_scale", 10), "camera scale", .01, 10000),
               resolution=_vector(camera.get("resolution", [1280, 720]), "resolution", 2, 64, 4096))
    if cam["type"] not in ("PERSP", "ORTHO") or cam["location"] == cam["target"]:
        raise ValueError("Camera needs a valid type and a distinct look-at target")
    lights = value.get("lights", [dict(location=[2, -4, 7], target=[0, 0, 0], energy=1000, size=5)])
    if not isinstance(lights, list) or not 1 <= len(lights) <= 8:
        raise ValueError("Plan requires 1–8 area lights")
    lighting = []
    for light in lights:
        _record(light, "light", ("location", "target", "energy", "size", "color"))
        record = dict(location=_vector(light.get("location", [0, 0, 5]), "light location"),
            target=_vector(light.get("target", [0, 0, 0]), "light target"),
            energy=_number(light.get("energy", 1000), "light energy", 0, 100000),
            size=_number(light.get("size", 5), "light size", .01, 1000),
            color=_vector(light.get("color", [1, 1, 1]), "light color", low=0, high=1))
        if record["location"] == record["target"]:
            raise ValueError("Light requires a distinct look-at target")
        lighting.append(record)
    return dict(name=_label(value.get("name", "Reference scene"), "scene name"), objects=result,
                camera=cam, lights=lighting,
                world_color=_vector(value.get("world_color", [.12, .12, .12]), "world color", low=0, high=1))


def recommended_slots(slots, limit=3):
    if type(limit) is not int or not 1 <= limit <= 3:
        raise ValueError("Choose one to three key objects")
    return sorted((item for item in slots if item.get("refinement_priority", 0) > 0),
                  key=lambda item: -item["refinement_priority"])[:limit]


def _decode(item, prop, fallback):
    try:
        value = json.loads(item.get(prop, ""))
        return value if isinstance(value, type(fallback)) else deepcopy(fallback)
    except (TypeError, ValueError):
        return deepcopy(fallback)


def prepare_board(context, board=None, *, key_refinement=False, key_limit=3, directory=None):
    """Freeze original pixels and identity. No network request or scene creation."""
    _main_thread()
    import bpy
    from ..spaces.identity import OBJECT_ID_PROP, PORTAL_PROP, SCENE_ID_PROP, identity
    from ..spaces.provenance import capture_source_locations
    from ..assets.paths import app_data_dir
    from ...utils.asset_transfer import _object_image, _snapshot_image, scene_asset_payload
    board = board if board is not None else getattr(context, "active_object", None)
    if board is None or context.scene.objects.get(board.name) != board:
        raise ValueError("Select an image board in the current space")
    payload = scene_asset_payload(context, board)
    image = _object_image(board)
    if payload is None or payload.media_kind != "image" or image is None:
        raise ValueError("Select an image board to create a scene")
    recommended_slots((), key_limit)
    sources = capture_source_locations(context, (board,))
    request_id = str(uuid4())
    root = Path(directory) if directory else app_data_dir() / "refinement" / "scene_references"
    root.mkdir(parents=True, exist_ok=True)
    original = Path(_snapshot_image(image))
    reference = root / (request_id + original.suffix.lower())
    with original.open("rb") as source, reference.open("xb") as target:
        shutil.copyfileobj(source, target)
    snapshot = dict(schema=1, request_id=request_id, document_id=sources[0]["document_id"],
        source_scene_id=identity(context.scene, SCENE_ID_PROP), board_id=identity(board, OBJECT_ID_PROP),
        board_name=board.name, previous_portal=str(board.get(PORTAL_PROP, "")),
        reference_path=str(reference.resolve()), reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
        source_locations=sources, key_refinement=bool(key_refinement), key_limit=key_limit)
    requests = _decode(board, REQUESTS_PROP, [])
    if not isinstance(requests, list):
        requests = []
    board[REQUESTS_PROP] = json.dumps([*requests[-7:], snapshot], ensure_ascii=False)
    _authorize(snapshot)
    return deepcopy(snapshot)


def _resolve_request(request_id):
    import bpy
    from ..spaces.identity import IDENTITIES, SCENE_ID_PROP, OBJECT_ID_PROP, PORTAL_PROP, identity
    from ..spaces.store import document_id
    scenes = IDENTITIES.ensure(bpy.data.scenes, SCENE_ID_PROP)
    IDENTITIES.ensure(bpy.data.objects, OBJECT_ID_PROP)
    for board in bpy.data.objects:
        requests = _decode(board, REQUESTS_PROP, [])
        for snapshot in requests if isinstance(requests, list) else ():
            if not isinstance(snapshot, dict) or snapshot.get("request_id") != request_id:
                continue
            # Blender duplicates custom properties. A copy cannot claim the
            # original board's queued request, nor block the original match.
            if identity(board, OBJECT_ID_PROP) != snapshot.get("board_id"):
                continue
            scene = scenes.get(snapshot["source_scene_id"])
            if (snapshot["document_id"] != document_id() or scene is None or scene.objects.get(board.name) != board):
                raise ValueError("The source board or file changed; prepare a new scene request")
            if str(board.get(PORTAL_PROP, "")) != snapshot.get("previous_portal", ""):
                raise ValueError("The board's associated space changed; prepare a new scene request")
            return deepcopy(snapshot), board
    raise ValueError("The frozen image-scene request is unavailable; select the board and retry")


def request_result(request_id):
    """Return verified created-space data, including after file save/reopen."""
    _main_thread()
    import bpy
    from ..spaces.identity import SCENE_ID_PROP, identity
    from ..spaces.store import document_id
    doc = document_id()
    for scene in bpy.data.scenes:
        data = _decode(scene, SCENE_PLAN_PROP, {})
        if (data.get("request_id") == request_id and data.get("document_id") == doc
                and data.get("scene_id") == identity(scene, SCENE_ID_PROP)):
            slots = list_scene_slots(identity(scene, SCENE_ID_PROP))
            return dict(scene_id=identity(scene, SCENE_ID_PROP), scene_name=scene.name,
                        request_id=request_id, slots=slots,
                        recommended=recommended_slots(slots, data.get("key_limit", 3)) if data.get("key_refinement") else [])
    return None


def start_genesis(runtime, snapshot, *, instructions="", key_refinement=None, key_limit=None):
    """Start the user's explicit scene action through the existing Genesis runtime."""
    _main_thread()
    from ..agent.attachment_inputs import PendingAttachment
    current, board = _resolve_request(snapshot["request_id"])
    if not getattr(runtime.config, "blender_tools_enabled", lambda: True)():
        raise ValueError("Enable built-in Blender tools before creating a scene")
    reference = Path(current["reference_path"])
    if not reference.is_file() or hashlib.sha256(reference.read_bytes()).hexdigest() != current["reference_sha256"]:
        raise ValueError("The frozen scene reference is unavailable or changed")
    limit = current["key_limit"] if key_limit is None else key_limit
    recommended_slots((), limit)
    recommend = current["key_refinement"] if key_refinement is None else key_refinement
    # The tool reads the persisted frozen request, not this prompt. Keep UI
    # options and tool options identical even when the user edited a draft.
    previous_requests = board[REQUESTS_PROP]
    previous_authorization = _AUTHORIZED_REQUESTS.get(current["request_id"])
    requests = _decode(board, REQUESTS_PROP, [])
    for request in requests:
        if request.get("request_id") == current["request_id"]:
            request["key_refinement"], request["key_limit"] = bool(recommend), limit
    board[REQUESTS_PROP] = json.dumps(requests, ensure_ascii=False)
    prompt = (
        "根据附件图像，在 InfHeartOS 创建一个新的、可编辑的关联场景。先分析参考镜头、尺度、结构和主要物体，"
        "再调用 create_scene_from_reference；不要用 run_python 绕过此事务工具。"
        f"冻结请求 ID：{current['request_id']}。"
        "优先还原参考镜头构图，隐藏部分可以合理推测但必须说明。Z 轴向上，单位米；"
        "每个物体有独立 key、中心位置、角度制旋转和由局部 primitive parts 组成的可编辑形体。"
        "source_region 使用原图左上为原点的归一化 [left,top,right,bottom]。"
        "用 support_key 记录杯子位于桌子上等支撑关系。墙地及规则结构用程序几何；"
        "主体家具和道具先搭建有辨识度的雏形，并按重要性设置 refinement_priority=1..3，其余为 0。"
        f"{'推荐最多 ' + str(limit) + ' 件后续精炼物体。' if recommend else '本次只创建场景雏形，保留手动精炼入口。'}"
        "不要自动调用付费图像或模型生成，也不要删除或改动来源场景。"
        "创建成功后报告场景名称、重点物体和单图推测限制；生成完成不自动切换用户当前场景。"
    )
    if instructions.strip():
        prompt += "\n用户补充要求：\n" + instructions.strip()
    session = None
    try:
        session = runtime.create_session()
        from .tool_scope import bind_scene_session
        bind_scene_session(session, current["request_id"])
        runtime.activate_role(session.id, "scene-recreator")
        _authorize(current)
        attachment = PendingAttachment(path=str(reference), name=current["board_name"],
                                       source_locations=current["source_locations"])
        if not runtime.send(session.id, prompt, [attachment], origin_label="Image to scene"):
            raise ValueError("Agent Mode could not start; check the selected model and connection")
    except Exception:
        board[REQUESTS_PROP] = previous_requests
        if previous_authorization is None:
            _AUTHORIZED_REQUESTS.pop(current["request_id"], None)
        else:
            _AUTHORIZED_REQUESTS[current["request_id"]] = previous_authorization
        if session is not None:
            runtime.delete_session_tree(session.id)
        raise
    return session.id


def _make_mesh(part, name, resources):
    import bpy
    import bmesh
    mesh = bpy.data.meshes.new(name)
    resources.append((bpy.data.meshes, mesh))
    bm = bmesh.new()
    try:
        primitive = part["primitive"]
        if primitive == "cube":
            bmesh.ops.create_cube(bm, size=1)
        elif primitive == "sphere":
            bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=.5)
        else:
            bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=24,
                                 radius1=.5, radius2=.5 if primitive == "cylinder" else 0., depth=1.)
        for vertex in bm.verts:
            for axis in range(3):
                vertex.co[axis] *= part["dimensions"][axis]
        bm.to_mesh(mesh)
        mesh.update()
    finally:
        bm.free()
    return mesh


def _aim(obj, location, target):
    from mathutils import Vector
    obj.location = location
    obj.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()


def create_scene(request_id, plan, *, failure_hook=None):
    """Atomic new Scene + board link. Never mutates source geometry or selection."""
    _main_thread()
    import bpy
    from ..spaces.identity import IDENTITIES, SCENE_ID_PROP, OBJECT_ID_PROP, PORTAL_PROP, identity
    plan = validate_plan(plan)
    existing = request_result(request_id)
    if existing:
        return dict(existing, already_created=True)
    snapshot, board = _resolve_request(request_id)
    if _AUTHORIZED_REQUESTS.get(request_id) != snapshot["document_id"]:
        raise ValueError("The file was reopened or the scene request expired; start Image to scene again")
    path = Path(snapshot["reference_path"])
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != snapshot["reference_sha256"]:
        raise ValueError("The frozen scene reference is unavailable or changed")
    resources, objects = [], []
    scene, old_portal = None, board.get(PORTAL_PROP)
    try:
        scene = bpy.data.scenes.new(plan["name"])
        scene[SCENE_ID_PROP] = str(uuid4())
        scene_id = identity(scene, SCENE_ID_PROP)
        try:
            scene.render.engine = "BLENDER_EEVEE"
        except TypeError:
            scene.render.engine = "BLENDER_EEVEE_NEXT"
        scene.render.resolution_x, scene.render.resolution_y = map(int, plan["camera"]["resolution"])
        scene.render.resolution_percentage = 100
        scene.world = bpy.data.worlds.new(plan["name"] + " World")
        resources.append((bpy.data.worlds, scene.world))
        scene.world.color = plan["world_color"]
        scene.world.use_nodes = True
        background = scene.world.node_tree.nodes.get("Background")
        if background is not None:
            background.inputs["Color"].default_value = (*plan["world_color"], 1)
            background.inputs["Strength"].default_value = .5
        image = bpy.data.images.load(str(path), check_existing=False)
        resources.append((bpy.data.images, image))
        image.pack()
        scene[REFERENCE_PROP] = image
        slots = []
        roots = {}
        for item in plan["objects"]:
            root = bpy.data.objects.new(item["name"], None)
            objects.append(root)
            scene.collection.objects.link(root)
            root.location = item["location"]
            root.rotation_euler = [math.radians(n) for n in item["rotation"]]
            root.empty_display_type = "PLAIN_AXES"
            root.empty_display_size = .2
            root[OBJECT_ID_PROP] = str(uuid4())
            slot_id = str(uuid4())
            root[SLOT_ID_PROP] = slot_id
            slot = dict(slot_id=slot_id, object_id=root[OBJECT_ID_PROP], key=item["key"], name=item["name"],
                scene_id=scene_id, document_id=snapshot["document_id"], request_id=request_id,
                board_id=snapshot["board_id"], source_scene_id=snapshot["source_scene_id"],
                source_region=item["source_region"], source_locations=snapshot["source_locations"],
                reference_path=str(path), support_key=item["support_key"],
                refinement_priority=item["refinement_priority"], refinement_reason=item["refinement_reason"],
                status="blockout")
            root[SLOT_DATA_PROP] = json.dumps(slot, ensure_ascii=False)
            slots.append(slot)
            roots[item["key"]] = root
            for index, part in enumerate(item["parts"]):
                mesh = _make_mesh(part, item["name"] + f" {index + 1}", resources)
                obj = bpy.data.objects.new(mesh.name, mesh)
                objects.append(obj)
                scene.collection.objects.link(obj)
                obj.parent = root
                obj.location = part["location"]
                obj.rotation_euler = [math.radians(n) for n in part["rotation"]]
                obj[OBJECT_ID_PROP] = str(uuid4())
                # Children carry only the slot key; the root alone owns metadata.
                obj[SLOT_ID_PROP] = slot_id
                material = bpy.data.materials.new(mesh.name + " Material")
                resources.append((bpy.data.materials, material))
                material.diffuse_color = (*part["color"], 1)
                material.use_nodes = True
                shader = material.node_tree.nodes.get("Principled BSDF")
                if shader is not None:
                    shader.inputs["Base Color"].default_value = (*part["color"], 1)
                    shader.inputs["Roughness"].default_value = .65
                mesh.materials.append(material)
            if failure_hook:
                failure_hook("object", len(slots))
        scene.view_layers[0].update()
        for slot in slots:
            root = roots[slot["key"]]
            support = roots.get(slot["support_key"])
            slot["support_slot_id"] = support[SLOT_ID_PROP] if support is not None else ""
            root[SLOT_DATA_PROP] = json.dumps(slot, ensure_ascii=False)
        camera_data = bpy.data.cameras.new("Reference Camera")
        resources.append((bpy.data.cameras, camera_data))
        camera = bpy.data.objects.new("Reference Camera", camera_data)
        objects.append(camera)
        scene.collection.objects.link(camera)
        camera[OBJECT_ID_PROP] = str(uuid4())
        _aim(camera, plan["camera"]["location"], plan["camera"]["target"])
        camera_data.lens, camera_data.type = plan["camera"]["lens"], plan["camera"]["type"]
        camera_data.ortho_scale = plan["camera"]["ortho_scale"]
        scene.camera = camera
        for index, light in enumerate(plan["lights"]):
            data = bpy.data.lights.new(f"Reference Light {index + 1}", "AREA")
            resources.append((bpy.data.lights, data))
            data.energy, data.size, data.color = light["energy"], light["size"], light["color"]
            obj = bpy.data.objects.new(data.name, data)
            objects.append(obj)
            scene.collection.objects.link(obj)
            obj[OBJECT_ID_PROP] = str(uuid4())
            _aim(obj, light["location"], light["target"])
        scene[SCENE_PLAN_PROP] = json.dumps(dict(snapshot, schema=1, scene_id=scene_id, plan=plan), ensure_ascii=False)
        if failure_hook:
            failure_hook("before_bind", len(slots))
        # Resolve again immediately before committing the only source mutation.
        _resolve_request(request_id)
        board[PORTAL_PROP] = scene_id
        IDENTITIES.ensure(bpy.data.scenes, SCENE_ID_PROP)
        IDENTITIES.ensure(bpy.data.objects, OBJECT_ID_PROP)
        return dict(scene_id=scene_id, scene_name=scene.name, request_id=request_id, slots=slots,
                    recommended=recommended_slots(slots, snapshot["key_limit"]) if snapshot["key_refinement"] else [],
                    already_created=False)
    except Exception:
        if old_portal is None:
            if PORTAL_PROP in board:
                del board[PORTAL_PROP]
        else:
            board[PORTAL_PROP] = old_portal
        for obj in reversed(objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        if scene is not None:
            bpy.data.scenes.remove(scene, do_unlink=True)
        # Meshes were created before their materials; remove owners first so
        # their dependent materials have zero users when reached.
        for collection, item in resources:
            if item.users == 0:
                collection.remove(item)
        raise


def resolve_slot_root(obj):
    """Resolve a selected primitive to the complete editable object root."""
    _main_thread()
    current = obj
    while current is not None:
        slot = _decode(current, SLOT_DATA_PROP, {})
        if slot and slot.get("slot_id") == current.get(SLOT_ID_PROP):
            return current
        current = current.parent
    return None


def slot_for_object(obj):
    """Resolve a selected primitive child to its stable slot root metadata."""
    root = resolve_slot_root(obj)
    return dict(_decode(root, SLOT_DATA_PROP, {}), object_name=root.name) if root is not None else None


def list_scene_slots(scene_id):
    _main_thread()
    import bpy
    from ..spaces.identity import SCENE_ID_PROP, identity
    scene = next((s for s in bpy.data.scenes if identity(s, SCENE_ID_PROP) == scene_id), None)
    if scene is None:
        raise ValueError("The scene no longer exists")
    return [dict(slot, object_name=obj.name) for obj in scene.objects
            if (slot := _decode(obj, SLOT_DATA_PROP, {})) and slot.get("scene_id") == scene_id]


def crop_slot_reference(slot_id, *, directory=None):
    """Return a reviewable rectangular crop; never imply semantic segmentation."""
    _main_thread()
    import bpy
    from array import array
    from ..assets.paths import app_data_dir
    from ..spaces.identity import SCENE_ID_PROP, OBJECT_ID_PROP, identity
    matches = [(obj, _decode(obj, SLOT_DATA_PROP, {})) for obj in bpy.data.objects
               if obj.get(SLOT_ID_PROP) == slot_id and SLOT_DATA_PROP in obj]
    matches = [(obj, slot) for obj, slot in matches if identity(obj, OBJECT_ID_PROP) == slot.get("object_id")]
    if len(matches) != 1:
        raise ValueError("The scene asset slot is unavailable or duplicated")
    obj, slot = matches[0]
    scene = next((s for s in bpy.data.scenes if identity(s, SCENE_ID_PROP) == slot["scene_id"]), None)
    if scene is None or scene.objects.get(obj.name) != obj:
        raise ValueError("The scene asset slot no longer belongs to its original space")
    image = scene.get(REFERENCE_PROP)
    if image is None:
        raise ValueError("The original scene reference is unavailable")
    root = Path(directory) if directory else app_data_dir() / "refinement" / "scene_crops"
    root.mkdir(parents=True, exist_ok=True)
    destination = root / (slot_id + ".png")
    width, height = map(int, image.size)
    x0, y0, x1, y1 = slot["source_region"]
    left, top = math.floor(x0 * width), math.floor(y0 * height)
    right, bottom = math.ceil(x1 * width), math.ceil(y1 * height)
    crop_width, crop_height = right - left, bottom - top
    if crop_width < 8 or crop_height < 8:
        raise ValueError("The source region is too small; use an isolated model view instead")
    pixels = array("f", [0.0]) * (width * height * 4)
    image.pixels.foreach_get(pixels)
    cropped = array("f")
    for row in range(height - bottom, height - top):
        start = (row * width + left) * 4
        cropped.extend(pixels[start:start + crop_width * 4])
    output = bpy.data.images.new("Scene Asset Reference", width=crop_width, height=crop_height,
                                 alpha=True, float_buffer=bool(image.is_float))
    try:
        output.colorspace_settings.name = image.colorspace_settings.name
        output.alpha_mode = image.alpha_mode
        output.pixels.foreach_set(cropped)
        output.filepath_raw = str(destination)
        output.file_format = "PNG"
        output.save()
    finally:
        bpy.data.images.remove(output)
    return dict(path=str(destination.resolve()), slot_id=slot_id, source_region=slot["source_region"],
                source_locations=slot["source_locations"], needs_review=True,
                note="Rectangular source crop; check occlusion and neighboring objects before generating")


def get_slot_reference(obj, *, directory=None):
    slot = slot_for_object(obj)
    return crop_slot_reference(slot["slot_id"], directory=directory) if slot else None
