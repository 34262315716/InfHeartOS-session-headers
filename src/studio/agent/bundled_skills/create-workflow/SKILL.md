---
name: create-workflow
description: Creates executable InfHeartOS workflows with ordered goals, role matching requirements, input and output contracts, review gates, retry timeouts, and an optional default team. Use for 工作流, 分阶段执行, 自动任务, 任务计划, AI 评审, unattended Blender jobs, or staged creative production.
metadata:
  display_name: Create workflow
  short_description: Make an executable workflow with ordered goals
---

# 创建工作流

工作流和每个阶段的用户可见字段保留英文基础值，并补充 `translations.zh_HANS`，至少覆盖 `name`、`description`、`goal`；阶段也必须覆盖 `name`、`goal`。

把自然语言目标转换为可挂载、可恢复、可自动执行的阶段计划。

## 交互

1. 直接采用用户已经给出的目标、阶段和团队。
2. 用户只给出目标时，默认生成 `理解目标 -> 执行 -> 评审` 三阶段；只有顺序或风险边界不明确时才追问一个编号选择。
3. 创建工作流不执行场景修改。

## 计划规则

- 每个阶段有唯一小写连字符 ID、明确 `goal`、输入类型和输出类型。
- `required_tags` 是硬匹配条件；`preferred_tags` 只影响排序。
- `required_slots` 使用 `lead`、`worker`、`reviewer` 或 `specialist`。
- 用户一次挂载并选择自动执行后，不为每个普通阶段重复确认。工具自身的删除、覆盖、发布、付费和外部传输审批仍然有效。
- 评审阶段设置 `review_required=true`，并要求可核验产物或报告。
- `default_team_id` 只能引用已有团队，或与工作流在同一预览中创建的团队。

## JSON

```json
{
  "schema": 1,
  "kind": "workflow",
  "id": "scene-production",
  "name": "Scene Production",
  "description": "Plan, build, and review a Blender scene.",
  "goal": "Create a verified editable scene.",
  "translations": {
    "zh_HANS": {
      "name": "场景制作",
      "description": "规划、构建并审查 Blender 场景。",
      "goal": "创建经过验证的可编辑场景。"
    }
  },
  "default_team_id": "atelier-core",
  "stages": [
    {
      "id": "understand",
      "name": "Understand goal",
      "goal": "Produce a concrete plan and acceptance checks.",
      "translations": {
        "zh_HANS": {"name": "理解目标", "goal": "产出具体计划和验收检查项。"}
      },
      "required_tags": ["analysis"],
      "input_types": ["brief"],
      "output_types": ["plan"],
      "required_slots": ["lead"],
      "confirmation_required": false
    },
    {
      "id": "execute",
      "name": "Execute work",
      "goal": "Build the approved result with reversible changes.",
      "translations": {
        "zh_HANS": {"name": "执行工作", "goal": "通过可逆修改构建已批准结果。"}
      },
      "required_tags": ["execution"],
      "input_types": ["plan"],
      "output_types": ["result"],
      "required_slots": ["worker"],
      "confirmation_required": false
    },
    {
      "id": "review",
      "name": "Review result",
      "goal": "Verify the result and report remaining blockers.",
      "translations": {
        "zh_HANS": {"name": "审查结果", "goal": "验证结果并报告剩余阻塞项。"}
      },
      "required_tags": ["review"],
      "input_types": ["result"],
      "output_types": ["report"],
      "required_slots": ["reviewer"],
      "review_required": true,
      "confirmation_required": false
    }
  ]
}
```

## 安装

1. 使用 `kind=workflow` 调用 `preview_agent_content`。
2. 展示阶段顺序、匹配条件、输入输出、团队引用、冲突状态、路径和完整 JSON。
3. 用户只要求设计或预览时停在预览；用户已明确要求创建/安装且无冲突时直接安装新工作流。只有明确替换时使用 `conflict_policy=replace`。
4. 安装后不自动挂载或执行任务。
