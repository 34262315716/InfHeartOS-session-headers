"""Labels and validation messages for DCC image-to-video generation."""

MESSAGES = (
    ("Motion Strength", "运动幅度", "動きの強さ", "움직임 강도"),
    ("High Motion", "大幅运动", "大きな動き", "큰 움직임"),
    ("Low Motion", "小幅运动", "小さな動き", "작은 움직임"),
    ("A start frame is required for this video model.", "此视频模型需要一张首帧图片。", "この動画モデルには開始フレームの画像が必要です。", "이 동영상 모델에는 시작 프레임 이미지가 필요합니다."),
    ("Video frame preparation changed the frame count.", "视频帧预处理后的图片数量不一致。", "動画フレームの前処理で画像数が変わりました。", "동영상 프레임 전처리 후 이미지 수가 달라졌습니다."),
    ("Prepared video frames exceed the upload size limit.", "预处理后的视频帧超过上传大小限制。", "前処理済みの動画フレームがアップロード容量の上限を超えています。", "전처리된 동영상 프레임이 업로드 크기 제한을 초과합니다."),
    ("motion must be a non-empty string", "运动幅度必须是非空字符串", "動きの強さには空でない文字列を指定してください", "움직임 강도는 비어 있지 않은 문자열이어야 합니다"),
    ("Motion strength is not supported by this model.", "此模型不支持调整运动幅度。", "このモデルは動きの強さの指定に対応していません。", "이 모델은 움직임 강도 설정을 지원하지 않습니다."),
    ("Motion strength, when supported by the selected model.", "运动幅度，仅在所选模型支持时使用。", "選択したモデルが対応している場合の動きの強さ。", "선택한 모델이 지원하는 경우 사용할 움직임 강도입니다."),
)
