"""Validation messages and Agent hints shared by DCC video models."""

MESSAGES = (
    ("With both start and end frames, {model_name} supports at most {limit}s. Shorten the duration or remove the end frame.",
     "同时使用首帧和尾帧时，{model_name} 最长支持 {limit} 秒。请缩短时长或移除尾帧。",
     "開始フレームと終了フレームを両方使う場合、{model_name} の長さは最大 {limit} 秒です。長さを短くするか、終了フレームを外してください。",
     "시작 프레임과 끝 프레임을 함께 사용하면 {model_name}의 길이는 최대 {limit}초입니다. 길이를 줄이거나 끝 프레임을 제거하세요."),
    ("Output aspect ratio. Allowed values depend on the selected model (see list_generation_models); omit it to use the model's default.",
     "输出宽高比。可选值取决于所选模型（见 list_generation_models）；省略时使用模型默认值。",
     "出力アスペクト比。指定可能な値は選択したモデルによって異なります（list_generation_modelsを参照）。省略するとモデルの既定値を使用します。",
     "출력 화면 비율입니다. 허용되는 값은 선택한 모델에 따라 달라집니다(list_generation_models 참조). 생략하면 모델 기본값을 사용합니다."),
)
