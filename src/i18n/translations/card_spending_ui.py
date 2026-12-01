"""Card execution settings use shared controls and an explicit authorization."""

MESSAGES = (
    ("Safe", "安全"),
    ("Authorized", "授权"),
    ("Unlimited", "无限"),
    ("Shared authorization limit", "本次共享授权额度"),
    ("Apply limit", "应用额度"),
    ("New authorization", "重新授权"),
    ("Spent", "已用"),
    ("Reserved", "占用"),
    ("Remaining", "剩余"),
    ("Paid cards ask for confirmation. Free local actions run immediately.", "付费卡牌先确认报价，免费本地操作直接执行。"),
    ("Cards share this authorization's cumulative credit limit. Existing tasks keep their original policy.", "卡牌共同使用本次累计授权额度；已创建任务保留原执行策略。"),
    ("Paid cards run automatically without a spending limit, including usage-based AI requests. Account balance and service requirements still apply.", "不设消费限额，付费卡直接执行，包含按用量计费的 AI 请求；仍受账户余额和服务条件约束。"),
    ("Shared across cards in this authorization, including all generation stages. Editing does not reset spent or reserved credits.", "本次授权下的所有卡牌与生成阶段共用额度，修改额度不会清空已用和占用。"),
    ("Starts a new authorization total. Existing tasks retain their earlier authorization and reservations.", "开始新一轮额度授权；已有任务仍保留之前的授权和占用。"),
    ("Used credits include submitted requests; reserved credits are for waiting tasks. Canceling a submitted request does not guarantee a credit refund.", "已用包含已提交请求，占用用于等待中的任务；取消已提交的请求不代表退还积分。"),
    ("Account changed; authorize again before automatic execution.", "账户已变化，自动执行前请重新授权。"),
    ("Keep card transitions still while preserving execution feedback.", "减少卡牌过渡动画，保留执行状态反馈。"),
    ("Next charge: {credits} credits", "本次扣费：{credits} 积分"),
    ("Estimated workflow total: {credits} credits", "预计流程总消耗：{credits} 积分"),
)
