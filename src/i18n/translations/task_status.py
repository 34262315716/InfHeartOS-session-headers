"""Task state words, one per state, the same on every surface that shows a task.

The speaker row, the activity island, hero cards and squads, plans, tool steps,
queued messages, cards and generation lists all name a state with these words
(``src/studio/task_status.py`` holds the message ids). Rows: (English,
Simplified Chinese, Japanese, Korean), registered only in ``CONTEXT``: generic
words such as "Planning" or "In progress" mean something else in the Studio
context (a behavior slider, a training course), so the states keep their own.
"""

CONTEXT = "InfHeartOSTaskStatus"

MESSAGES = (
    # Working, waiting and queued states.
    ("Working", "执行中", "実行中", "실행 중"),
    ("Thinking", "思考中", "思考中", "생각 중"),
    ("Planning", "规划中", "計画中", "계획 중"),
    ("Generating", "生成中", "生成中", "생성 중"),
    ("Reviewing", "检查中", "確認中", "검토 중"),
    ("Correcting", "修正中", "修正中", "수정 중"),
    ("Speaking", "发言中", "発言中", "말하는 중"),
    ("Guiding you", "正在引导", "ガイド中", "안내 중"),
    ("Preparing", "准备中", "準備中", "준비 중"),
    ("Checking task status", "正在检查任务状态", "タスクの状態を確認中", "작업 상태 확인 중"),
    ("Checking previous request", "核对上次请求", "前回のリクエストを確認中", "이전 요청 확인 중"),
    ("Waiting for your input", "等你确认", "確認待ち", "확인 대기"),
    ("Needs input", "等待补充输入", "入力待ち", "입력 필요"),
    ("Waiting for a teammate", "等队友", "仲間待ち", "팀원 대기"),
    ("Queued", "排队中", "順番待ち", "순서 대기"),
    ("Retrying", "重试中", "再試行中", "다시 시도 중"),
    ("Service busy", "服务繁忙", "サービス混雑中", "서비스 혼잡"),
    ("Paused", "已暂停", "一時停止中", "일시 중지됨"),
    ("Ready", "已就绪", "準備完了", "준비됨"),
    ("Standing by", "待命", "待機中", "대기 중"),
    # Finished states.
    ("Completed", "已完成", "完了", "완료됨"),
    ("Partially complete", "部分完成", "一部完了", "일부 완료"),
    ("Incomplete", "未完成", "未完了", "미완료"),
    ("Failed", "失败", "失敗", "실패"),
    ("Needs attention", "需要处理", "対応が必要", "확인 필요"),
    ("Interrupted", "已中断", "中断済み", "중단됨"),
    ("Canceled", "已取消", "キャンセル済み", "취소됨"),
    # A squad's result, after its heroes finish.
    ("Plan delivered", "方案已交接", "計画を引き継ぎ済み", "계획 전달됨"),
    ("Submitted for review", "已提交，待检查", "確認待ちで提出済み", "검토 대기로 제출됨"),
    ("Verified result", "结果已验证", "結果を検証済み", "결과 검증됨"),
    ("Done, appearance not checked", "已完成（外观未核对）", "完了（見た目は未確認）", "완료(외관 미확인)"),
    ("Result not yet confirmed", "结果尚未确认", "結果は未確認", "결과 미확인"),
    ("Issues found", "已发现问题", "問題あり", "문제 발견"),
    ("Checks passed", "检查通过", "チェック合格", "검사 통과"),
    ("Reply delivered", "已回复", "返信済み", "답변 완료"),
    ("No teammate response", "伙伴未返回结论", "仲間からの回答なし", "팀원 응답 없음"),
)
