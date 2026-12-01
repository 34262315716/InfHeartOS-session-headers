"""Shared recognition, voice feedback and usage approval messages."""

ROWS: tuple[tuple[str, str, str], ...] = (
    ("Output", "出力", "출력"),
    ("Completion feedback", "完了時のフィードバック", "완료 피드백"),
    ("Configure the engine used by asset focuses and discovery.", "アセットの注目点と検出に使うエンジンを設定します。", "에셋 관심 지점과 탐색에 사용할 엔진을 설정합니다."),
    ("Default assistant", "デフォルトのアシスタント", "기본 어시스턴트"),
    ("Effective model: {model}", "使用中のモデル：{model}", "사용 중인 모델: {model}"),
    ("Give the result time to be seen after the character finishes", "キャラクターの動作が終わった後、結果を確認する時間を設けます", "캐릭터 동작이 끝난 뒤 결과를 확인할 시간을 둡니다"),
    ("This AI run is billed by actual usage. Its total cannot be fixed in advance.", "このAI実行は実際の使用量に応じて課金されます。合計額は事前に確定できません。", "이 AI 실행은 실제 사용량에 따라 요금이 부과됩니다. 총액을 미리 확정할 수 없습니다."),
    ("This separately confirmed run is outside the fixed-price authorization budget.", "個別に確認されたこの実行は、固定料金の承認予算に含まれません。", "별도로 확인된 이 실행은 고정 요금 승인 예산에 포함되지 않습니다."),
)
