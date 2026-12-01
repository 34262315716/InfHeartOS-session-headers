"""Session-only card spending policies and their explicit charge boundaries."""

MESSAGES = (
    ("This session's authorization is exhausted. Confirm this charge separately.", "本次授权额度不足，请单独确认这次扣费。"),
    ("This usage-based request has no enforceable price ceiling. Confirm this request separately.", "此请求按实际用量计费，无法保证费用上限，请单独确认。"),
    ("Confirm this charge before continuing", "请确认这次扣费后继续"),
    ("The card price exceeds its reserved authorization", "卡牌费用超过了本次预留授权"),
    ("Unknown card spending mode", "无法识别此卡牌费用模式"),
    ("An authorization needs a finite session limit", "授权模式需要有效的本次额度"),
    ("Card spending limits must be finite and non-negative", "卡牌费用额度必须为有效的非负数值"),
    ("A running card keeps its original spending policy", "已开始的卡牌会保留原来的费用策略"),
)
