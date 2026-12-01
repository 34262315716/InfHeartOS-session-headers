---
name: create-team
description: Creates reusable InfHeartOS teams from registered roles, with stage ownership, team slots, and sequential, parallel, or hybrid coordination. Use for 创建 AI 团队, 多角色协作, 自动组队, 固定角色组合, role teams, or reusable creative production crews.
metadata:
  display_name: Create team
  short_description: Make a team from registered roles
---

# 创建团队

团队的用户可见字段保留英文基础值，并补充 `translations.zh_HANS`（至少包含 `name`、`description`、`goal`）。成员角色 ID、槽位和阶段 ID 保持英文技术值。

把多个已注册角色组合成可由工作流复用的团队模板。

## 交互

1. 采用用户已经指定的角色、岗位和协调方式。
2. 未指定时先让用户选择：`1` 规划执行评审三人组、`2` 精简双角色、`3` 专家小组、`0` 自定义。
3. 角色能力不足时先说明缺口，不能用不存在的角色 ID 填充。

## 组合规则

- `members` 只能引用注册表中已有角色，或与团队在同一预览中创建的角色。
- `slot` 使用 `lead`、`worker`、`reviewer` 或 `specialist`。
- `stage_ids` 为空表示可参与任意匹配阶段；填写时只负责指定阶段。
- `coordination_mode=sequential` 是默认且已完整支持的执行方式。只有阶段互不依赖时才选 `parallel`；存在串行与并行混合时选 `hybrid`。
- 团队模板不保存任务状态、记忆、经验或具体角色实例 ID。

## JSON

```json
{
  "schema": 1,
  "kind": "team",
  "id": "atelier-core",
  "name": "Atelier Core",
  "description": "Planning, execution, and review team.",
  "goal": "Complete Blender tasks with independent review.",
  "translations": {
    "zh_HANS": {
      "name": "工作室核心团队",
      "description": "负责规划、执行和审查的团队。",
      "goal": "通过独立审查完成 Blender 任务。"
    }
  },
  "coordination_mode": "sequential",
  "members": [
    {"role_id": "brief-analyst", "slot": "lead", "stage_ids": ["understand"]},
    {"role_id": "scene-builder", "slot": "worker", "stage_ids": ["execute"]},
    {"role_id": "quality-reviewer", "slot": "reviewer", "stage_ids": ["review"]}
  ],
  "enabled": true
}
```

## 安装

1. 使用 `kind=team` 调用 `preview_agent_content`。
2. 展示成员、岗位、阶段归属、协调方式、冲突状态、路径和完整 JSON。
3. 用户只要求设计或预览时停在预览；用户已明确要求创建/安装且无冲突时直接安装新团队。替换必须明确确认。
4. 安装后不自动挂载任务，也不修改正在执行的团队。
