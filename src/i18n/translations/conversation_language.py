"""Fixed UI language differs from the Agent's generated reply language."""
MESSAGES: tuple[tuple[str, str], ...] = (
    ("Reply language", "回复语言"),
    ("Automatic", "自动"),
    ("Automatic follows the conversation. An explicit language request takes priority.",
     "自动模式跟随会话语言；用户明确指定语言时优先遵循。"),
    ("Message delivery failed: {error}", "消息投递失败：{error}"),
)
