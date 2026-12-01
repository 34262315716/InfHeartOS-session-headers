---
name: ai-studio-asset-loader
description: "通过 InfHeartOS 资产建造台任务编号（如 #002、#013、#014）解析并原生载入图像画板、视频画板和 3D 模型；也用于区分画板类型、避免重复导入、恢复来源关联和排查编号加载失败。触发词：载入#、加载#、导入#、任务号、资产编号、资产建造台、图像画板、视频画板、Gen_XXX、按编号加载。"
compatibility: Blender 5.1 and InfHeartOS with StudioHistory, image_plane, video_plane, and model_import modules loaded
allowed-tools: run_python get_objects_summary get_object_detail_summary
metadata:
  display_name: Load asset by number
  short_description: Load studio assets by their task number, such as #013
  author: local-user
  version: 1.0.0
  language: zh-CN
---

# InfHeartOS 资产编号加载

当用户要求载入资产建造台中的 `#XXX` 任务，或讨论 AI Studio 图像画板、视频画板、模型的原生载入方式时，遵循本 Skill。

## 核心定义

- `#XXX` 是 `StudioHistoryItem.index` 的三位显示形式，不是任务 UUID，也不是历史列表下标。
- 编号可能不连续；删除历史项不会重新编号。
- 历史运行时来源是 `StudioHistory.get_instance().items`。
- 历史权威索引持久化在当前 `.blend` 的标记 Text 数据块；旧版本各场景的
  `bpy.context.scene.blender_ai_studio_property.generate_history` 只在首次读取时迁移，
  因此历史不是当前场景私有的。
- 生成结果文件保存在稳定的用户数据 `generation_history` 目录（用户明确配置的非临时
  输出目录优先）；`.blend` 内保存的是索引和来源元数据，跨机器单独复制 `.blend` 不会自动携带外部媒体。
- 图像画板与视频画板必须严格区分：
  - 图像画板：`canvas_type == "IMAGE"`，材质引用 `Image.source == "FILE"`。
  - 视频画板：`canvas_type == "VIDEO"`，材质引用 `Image.source == "MOVIE"`，并通常有 `obj["bas_video_path"]`。
- 3D 模型不是画板，`canvas_type` 应为 `NONE`。

## 行为规则

1. 用户给出一个或多个编号时，先解析全部编号，再逐项执行；接受 `#14`、`#014`、`载入#015、#016` 等写法。
2. 只按 `item.index` 匹配，不按列表位置匹配。
3. 要求任务有可用输出。状态为成功或 `outputs` 非空才可加载。
4. 优先使用 `item.generation_type` 判断任务类型；无效时根据 MIME 类型和扩展名回退。
5. 多输出任务只加载主任务类型：
   - 图像任务取第一个 `image/*`。
   - 视频任务只取第一个 `video/*`，忽略 JPEG 等预览图。
   - 模型任务只取第一个 `model/*` 或 `.glb/.gltf`，忽略 WebP 等预览图。
6. 加载前验证本地输出路径存在。若外部结果文件被清理，报告具体编号和路径，不猜测、不加载预览替代品。
7. 默认静态加载，不自动创建飞入、关键帧或其他动画；只有用户明确要求时才加动画。
8. 不切换工作区或编辑器，不改变宿主 AI Studio 的可见 UI。
9. 加载后验证类型、对象数量、来源路径和去重标记，并报告每个编号是 `imported` 还是 `reused`。

## 获取历史

先定位已启用的插件包，再从同一包读取模块。兼容旧安装目录，不使用固定的下载目录名称：

```python
import sys

active_packages = [
    name for name, module in tuple(sys.modules.items())
    if getattr(module, "__addon_enabled__", False)
    and getattr(module, "bl_info", {}).get("name") in {"InfHeartOS", "InfHeartOS"}
]
if len(active_packages) != 1:
    raise RuntimeError("需要先启用唯一的 InfHeartOS 插件实例")
addon_package = active_packages[0]
history_mod = sys.modules[f"{addon_package}.src.studio.clients.history.history"]
history = history_mod.StudioHistory.get_instance()
by_index = {item.index: item for item in history.items}
item = by_index.get(14)
```

若模块未加载，报告 InfHeartOS 尚未初始化，不要自行仿造历史记录。

## 类型解析

将 `item.generation_type` 转成字符串后判断 `IMAGE`、`VIDEO`、`MODEL`。若未知，按以下顺序回退：

```python
outputs = item.outputs
if any(mime.startswith("video/") for mime, _ in outputs):
    kind = "VIDEO"
elif any(mime.startswith("model/") or path.lower().endswith((".glb", ".gltf"))
         for mime, path in outputs):
    kind = "MODEL"
elif any(mime.startswith("image/") for mime, _ in outputs):
    kind = "IMAGE"
else:
    kind = "UNSUPPORTED"
```

不要因为视频或模型任务附带预览图，就将任务误判为图像。

## 原生载入入口

### 图像画板

```python
image_mod = sys.modules[
    f"{addon_package}.src.utils.image_plane"
]
obj = image_mod.import_image_as_plane(bpy.context, image_path)
```

原生行为包括：最长边归一化为 1 Blender 单位、底边原点、竖直放置、`UVMap`、透明与自发光混合材质、Fake User，以及 `canvas_type = IMAGE`。

不要手工用 Principled BSDF 代替原生材质。

### 视频画板

```python
video_mod = sys.modules[
    f"{addon_package}.src.utils.video_plane"
]
obj = video_mod.import_video_as_plane(bpy.context, video_path)
```

原生行为包括：MOVIE Image、自动刷新、循环播放、视频宽高解析、原生画板材质、底边原点、`canvas_type = VIDEO` 和 `bas_video_path`。

### 3D 模型

```python
model_mod = sys.modules[
    f"{addon_package}.src.studio.core.model_import"
]
object_names = model_mod.import_model_into_scene(model_path)
objects = [bpy.data.objects.get(name) for name in object_names]
objects = [obj for obj in objects if obj]
```

仅对 `.glb/.gltf` 使用该入口。它会调用 Blender glTF 导入器，并执行 AI Studio 的模型预处理。模型不应设置图像或视频 `canvas_type`。

## 去重策略

### 统一任务标记

成功解析或导入后，为对应场景对象写入：

```python
obj["bas_asset_task_index"] = int(item.index)
obj["bas_asset_task_label"] = f"#{item.index:03d}"
obj["bas_asset_task_id"] = item.task_id
obj["bas_asset_source_path"] = source_path
obj["bas_asset_generation_type"] = kind
```

模型任务可能导入多个对象；给全部导入对象写相同任务标记。

### 优先复用已标记对象

首先查找：

```python
existing = [
    obj for obj in bpy.context.scene.objects
    if obj.get("bas_asset_task_index") == item.index
]
```

找到且类型、源路径有效时直接复用。

### 兼容未标记的旧画板

对于图像和视频，比较材质图像节点的绝对路径与输出路径，并结合 `get_canvas_type(obj)`：

```python
canvas_mod = sys.modules[
    f"{addon_package}.src.utils.canvas_type"
]
canvas_type = canvas_mod.get_canvas_type(obj)
```

只有路径相同且画板类型匹配时才复用，并补写统一任务标记。

### 兼容未标记的旧模型

模型导入器默认不保存源路径。加载前：

1. 优先查统一任务标记。
2. 若用户明确指出某个现有对象属于该编号，对比对象与待导入模型的名称、拓扑、尺寸或已知生成 ID。
3. 证据充分时标记并复用原对象。
4. 不确定时先向用户确认，不要静默删除或把任意模型关联到任务。

若误导入了完全相同的副本，只删除本次新导入的副本及其零用户网格/材质，保留用户原对象、原位置和原命名。

## 位置与选择

- 原生加载函数可能改变选择和活动对象，这是可接受的加载结果。
- 多编号加载完成后，可选中所有解析到的资产并将第一个设为活动对象。
- 除非用户要求排列，不要移动已有资产。
- 新导入资产若用户要求排列，应在加载验证完成后单独处理。

## 验证清单

对每个编号验证：

- 历史项存在。
- 输出类型与主任务类型一致。
- 输出文件存在。
- 场景中至少有一个关联对象。
- 同一编号没有意外重复实例。
- 图像画板的 `canvas_type == IMAGE`。
- 视频画板的 `canvas_type == VIDEO` 且主输出为视频。
- 模型的 `canvas_type == NONE`。
- `bas_asset_task_index`、`task_id`、来源路径、生成类型已写入。

报告示例：

```text
#002 IMAGE reused  Gen_....png_plane
#013 VIDEO imported Gen_....mp4_video_plane
#014 MODEL reused   tripo_node_....
```

## 失败处理

逐项报告，其他编号继续加载：

- `not_found`：编号不在当前场景历史中。
- `not_ready`：任务未完成且没有输出。
- `file_missing`：历史存在，但本地结果文件已被清理或未随 `.blend` 一起提供。
- `unsupported_type`：音频、文本或未知类型，本 Skill 不自动放入场景。
- `import_failed`：原生导入函数返回空值或抛出异常。
- `ambiguous_existing_model`：存在疑似旧模型，但证据不足以自动关联。

不要把失败项伪装成成功，也不要使用预览图替代视频或模型主输出。
