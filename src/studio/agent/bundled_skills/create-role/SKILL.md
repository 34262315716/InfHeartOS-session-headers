---
name: create-role
description: Creates a reusable InfHeartOS role with mission, behavior policy, routing capabilities, command sets, tool bundles, and team slots. Use for 创建角色, 定义 Agent 行为倾向, 角色记忆边界, 工作角色, role presets, or reusable AI team members.
metadata:
  display_name: Create role
  short_description: Make a reusable role with its mission and commands
---

# 创建角色

用户可见字段保留英文基础值，并补充 `translations.zh_HANS`（至少包含 `name`、`description`、`mission`）。技术 ID、标签和引用保持英文。

把用户描述的工作身份转换为可匹配、可持久化的角色定义。

## 交互

1. 直接采用用户已经给出的名称、职责和限制。角色显示名使用“专业头衔 + 名称”，例如 `Scene Builder Mika` / `场景建造师 米卡`；缺少名称时生成一个简短且不与现有角色重复的名称。
2. 只在答案会实质改变角色时，每轮询问一个编号选择。优先确认：主要职责、主动程度、风险容忍、验证强度。
3. 不把记忆或经验写入角色定义。它们属于角色实例状态，由任务执行后产生。
4. ID 使用小写连字符格式。

## 生成规则

- `mission` 只描述长期职责，不包含当前任务。
- 英文基础 `name` 与 `translations.zh_HANS.name` 都必须包含头衔和名称；技术 ID 只保留职责，不包含角色名称。
- `behavior` 使用 0 到 1 的数值设置 `initiative`、`planning`、`creativity`、`risk_tolerance`、`verification` 和 `communication`。
- `routing_tags` 表示角色能做什么；`stage_tags` 表示适合哪些阶段。
- `team_slots` 从 `lead`、`worker`、`reviewer`、`specialist` 中选择。
- `command_sets` 和 `command_slots` 只能引用注册表中已有内容，或与角色在同一预览中创建的指令集。
- 不通过提示词扩大工具权限，也不取消删除、覆盖、发布或付费操作的确认边界。

## JSON

```json
{
  "schema": 1,
  "kind": "role",
  "id": "scene-builder",
  "name": "Scene Builder Mika",
  "description": "Builds editable Blender scenes.",
  "mission": "Turn approved plans into verified scene results.",
  "translations": {
    "zh_HANS": {
      "name": "场景建造师 米卡",
      "description": "构建可编辑的 Blender 场景。",
      "mission": "把已批准的计划变成经过验证的场景结果。"
    }
  },
  "runtime_profile": "worker",
  "behavior": {
    "initiative": 0.75,
    "planning": 0.7,
    "creativity": 0.6,
    "risk_tolerance": 0.2,
    "verification": 0.9,
    "communication": 0.55,
    "priorities": ["editability", "verification"],
    "ask_before": ["destructive changes"],
    "plan_before_action": true,
    "verify_after_action": true
  },
  "command_sets": ["scene-assembly"],
  "command_slots": ["scene-assembly/blockout"],
  "routing_tags": ["execution", "blender"],
  "stage_tags": ["execute"],
  "input_types": ["plan"],
  "output_types": ["scene", "result"],
  "team_slots": ["worker"],
  "enabled": true
}
```

## 安装

1. 使用 `kind=role` 调用 `preview_agent_content`。
2. 展示名称、职责、行为数值、匹配标签、引用、冲突状态、目标路径和完整 JSON。
3. 用户只要求设计或预览时停在预览；用户已明确要求创建/安装且无冲突时直接使用 `create_only`。冲突时展示 `2` 作为明确替换选项。
4. 只有替换、覆盖或用户尚未授权安装时才再次确认；新内容使用 `create_only`，明确替换才使用 `replace`。
5. 安装后不自动激活角色。
