---
name: create-command-set
description: Creates reusable InfHeartOS command sets for the viewport role bar, including insert or send behavior and optional Agent Skill references. Use for 创建指令集, 快捷指令, 底部指令栏, role commands, command shortcuts, or reusable action loadouts.
metadata:
  display_name: Create command set
  short_description: Make a reusable command set for the viewport role bar
---

# 创建指令集

指令集和每条指令的用户可见字段保留英文基础值，并补充 `translations.zh_HANS`；指令 `prompt` 也应提供中文版本。技术 ID、`mode`、`skill_ref` 和图标路径保持英文。

把高频动作整理成可由角色和底部指令栏复用的指令集合。

## 交互

1. 采用用户已有的领域、动作和数量要求。
2. 用户只给出领域时默认使用标准 6 项；只有规模会实质改变交付或用户明确要求时，才询问精简 4 项、标准 6 项、完整 10 项或自定义。
3. 不询问能从上下文可靠推断的内容。

## 设计规则

- 每条指令只完成一个清晰动作，覆盖准备、执行、检查和交付，而不是堆叠同义按钮。
- `mode=send` 仅用于无需补充参数、点击即可安全执行的完整指令。
- `mode=insert` 用于仍需用户补充对象、范围、尺寸或风格的指令。
- `prompt` 写明目标、范围、安全边界和验证要求。
- 仅在确实需要完整专业流程时填写 `skill_ref`；引用前确认该 Agent Skill 已注册。
- 指令 ID 使用小写连字符格式，集合最多 10 项。

## JSON

```json
{
  "schema": 1,
  "kind": "command_set",
  "id": "scene-assembly",
  "name": "Scene Assembly",
  "description": "Frequent commands for editable scene construction.",
  "translations": {
    "zh_HANS": {
      "name": "场景组装",
      "description": "用于可编辑场景构建的常用指令。"
    }
  },
  "commands": [
    {
      "id": "blockout",
      "name": "Blockout",
      "description": "Create a reversible scene blockout.",
      "prompt": "Create a reversible blockout for the described scene and verify scale and placement.",
      "mode": "insert",
      "icon": "generation/genesis",
      "translations": {
        "zh_HANS": {
          "name": "创建白盒",
          "description": "创建可逆的场景白盒。",
          "prompt": "为描述的场景创建可逆白盒，并验证比例和位置。"
        }
      }
    }
  ]
}
```

## 安装

1. 使用 `kind=command_set` 调用 `preview_agent_content`。
2. 展示每条指令的顺序、模式、Skill 引用、冲突状态、路径和完整 JSON。
3. 用户只要求设计或预览时停在预览；用户已明确要求创建/安装且无冲突时直接使用 `create_only`。替换现有内容必须再次明确选择。
4. 只有替换、覆盖或用户尚未授权安装时才确认后调用 `install_agent_content`，安装后不自动改动当前指令栏。
