"""Chinese feedback for bounded AI course planning and its shared selectors."""

MESSAGES = (
    ('Planning model', '教学模型'),
    ('The model is planning…', '模型正在规划…'),
    ('Received {count} characters', '已收到 {count} 字符'),
    ('The model spent too long planning. Try a faster model or a smaller exercise.', '模型思考过长，请换用更快的模型或缩小练习目标。'),
    ('The model exhausted its response budget before finishing the course. Try a smaller exercise or another model.', '模型输出额度已用尽，课程未完成。请缩小目标或更换模型。'),
    ('The service stopped before completing the course. Check its response or choose another model.', '服务提前结束，课程未完成。请检查服务响应或更换模型。'),
    ('The model returned no course text. Choose another model and try again.', '模型未返回课程内容，请更换模型后重试。'),
    ('The model returned invalid course JSON. Try a smaller exercise or another model.', '课程格式无法读取，请缩小目标或更换模型。'),
    ('The model returned an invalid course structure. Try a smaller exercise or another model.', '课程步骤不符合要求，请缩小目标或更换模型。'),
    ('The revised course changed completed or submitted steps. Keep those steps unchanged and try again.', '新课程改动了已完成或已提交的步骤，请保留这些步骤后重试。'),
)
