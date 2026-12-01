---
name: create-agent-content
description: Routes InfHeartOS content creation to the correct specialist Skill for roles, command sets, workflows, or reusable teams. Use when the user asks to create Agent content, configure roles, build commands, define workflows, assemble AI teams, or wants a numbered creation menu.
metadata:
  display_name: Create Agent content
  short_description: Pick the right skill to create roles, command sets or workflows
---

# Agent 内容创建向导

## 双语内容

所有用户可见的 `name`、`description`、`mission`、`goal`、阶段文本和指令文本都要保留英文基础值，并在同一对象中提供 `translations.zh_HANS`。技术 ID、标签、引用和模式值保持英文，不翻译。

当用户尚未明确内容类型时，只显示菜单并等待编号：

```text
请选择要创建的内容：
1. 角色：定义职责、行为倾向、能力和团队岗位
2. 指令集：定义底部指令栏可复用的快捷动作
3. 工作流：定义可挂载、可恢复、可自动执行的阶段计划
4. 团队：组合多个角色并设置阶段分工
0. 取消
```

用户已经明确类型时直接路由，不重复询问：

- `1` 或角色请求：加载 `create-role`。
- `2` 或指令集请求：加载 `create-command-set`。
- `3` 或工作流请求：加载 `create-workflow`。
- `4` 或团队请求：加载 `create-team`。
- `0`：取消，不预览、不写文件。

保留用户已经提供的名称、职责、阶段、角色和限制。只通过 `preview_agent_content` 与 `install_agent_content` 写入用户内容；预览不等于授权安装，同 ID 内容不默认覆盖。
