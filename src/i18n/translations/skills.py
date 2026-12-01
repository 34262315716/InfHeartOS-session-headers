"""Display names and one-line summaries for skills, in the four-language catalogs.

A skill's ``name`` (``scene-health-check``) is its identifier: what ``/name``
activates and what the model loads. People pick skills by these names
instead. Bundled skills set ``metadata.display_name`` and
``metadata.short_description`` in English; the composer's ``/`` menu, skill
chips and the transcript translate them here, with the menu's own copy.
Rows: (English, Simplified Chinese, Japanese, Korean), registered only in
``CONTEXT``.
"""

CONTEXT = "InfHeartOSSkills"

MESSAGES = (
    # Display names.
    ("Add-on development", "插件开发", "アドオン開発", "애드온 개발"),
    ("Load asset by number", "按编号载入资产", "番号でアセットを読み込む", "번호로 에셋 불러오기"),
    ("Keyframe animation", "关键帧动画", "キーフレームアニメーション", "키프레임 애니메이션"),
    ("Scripting ground rules", "脚本安全规范", "スクリプトの基本ルール", "스크립트 기본 규칙"),
    ("Computer use", "操作电脑", "コンピューター操作", "컴퓨터 조작"),
    ("Create Agent content", "创建 Agent 内容", "Agent コンテンツ作成", "Agent 콘텐츠 만들기"),
    ("Create command set", "创建指令组", "コマンドセット作成", "명령 세트 만들기"),
    ("Create role", "创建角色", "ロール作成", "역할 만들기"),
    ("Create team", "创建小队", "チーム作成", "팀 만들기"),
    ("Create workflow", "创建工作流", "ワークフロー作成", "워크플로 만들기"),
    ("Material authoring", "材质制作", "マテリアル作成", "머티리얼 제작"),
    ("Mesh editing", "网格编辑", "メッシュ編集", "메시 편집"),
    ("Node editing", "节点编辑", "ノード編集", "노드 편집"),
    ("Product rendering", "产品渲染", "製品レンダリング", "제품 렌더링"),
    ("Render troubleshooting", "渲染排错", "レンダリングのトラブル対応", "렌더 문제 해결"),
    ("Scene health check", "场景体检", "シーン診断", "장면 점검"),
    ("Scene replication", "场景复刻", "シーン再現", "장면 재현"),
    ("UV and texture baking", "UV 与烘焙", "UV とテクスチャベイク", "UV와 텍스처 베이크"),
    # One-line summaries.
    ("Build and debug Blender add-ons in the running Blender",
     "在运行中的 Blender 里开发、调试插件", "起動中の Blender でアドオンを開発・デバッグ", "실행 중인 Blender에서 애드온 개발·디버그"),
    ("Load studio assets by their task number, such as #013",
     "按资产建造台的任务编号（如 #013）载入资产", "タスク番号（#013 など）でアセットを読み込む", "작업 번호(#013 등)로 에셋 불러오기"),
    ("Read and edit keyframes, F-Curves and interpolation",
     "读取和修改关键帧、曲线与插值", "キーフレーム・Fカーブ・補間を読み書き", "키프레임·F커브·보간 읽기와 편집"),
    ("Change a live scene safely with the scene tools",
     "用场景工具安全地修改当前场景", "シーンツールで安全にシーンを変更", "장면 도구로 안전하게 장면 변경"),
    ("Operate desktop apps with screenshots, clicks and typing",
     "截图、点击、输入，操作桌面应用", "スクリーンショット・クリック・入力でデスクトップを操作", "스크린샷·클릭·입력으로 데스크톱 조작"),
    ("Pick the right skill to create roles, command sets or workflows",
     "选择合适的技能来创建角色、指令组或工作流", "ロール・コマンドセット・ワークフロー作成の入口", "역할·명령 세트·워크플로 만들기 안내"),
    ("Make a reusable command set for the viewport role bar",
     "为视口角色栏做一组可复用的指令", "ビューポートのロールバー用コマンドセットを作る", "뷰포트 역할 바용 명령 세트 만들기"),
    ("Make a reusable role with its mission and commands",
     "做一个带使命和指令的可复用角色", "使命とコマンドを持つロールを作る", "임무와 명령이 있는 역할 만들기"),
    ("Make a team from registered roles", "用已有角色组成小队", "登録済みロールでチームを作る", "등록된 역할로 팀 만들기"),
    ("Make an executable workflow with ordered goals", "做一个按顺序执行目标的工作流",
     "順序付きゴールのワークフローを作る", "순서 있는 목표의 워크플로 만들기"),
    ("Create, match or diagnose PBR materials", "创建、匹配或诊断 PBR 材质", "PBR マテリアルを作成・一致・診断", "PBR 머티리얼 만들기·맞추기·진단"),
    ("Apply modifiers, join, separate and clean meshes", "应用修改器、合并、分离和清理网格",
     "モディファイア適用・結合・分離・メッシュ整理", "모디파이어 적용·결합·분리·메시 정리"),
    ("Inspect and edit shader, world and compositor nodes", "查看和修改材质、世界与合成节点",
     "シェーダー・ワールド・コンポジットのノードを編集", "셰이더·월드·컴포지터 노드 편집"),
    ("Stage, light and render polished product stills", "布景、打光，渲染精致的产品图",
     "ステージ・ライティング・製品静止画のレンダリング", "제품 스틸 컷 무대·조명·렌더"),
    ("Find why a render fails or shows artifacts", "排查渲染失败或画面瑕疵",
     "レンダリングの失敗やアーティファクトの原因を探す", "렌더 실패·아티팩트 원인 찾기"),
    ("Check structure, transforms, geometry, materials and performance",
     "检查结构、变换、几何、材质与性能问题", "構造・トランスフォーム・ジオメトリ・マテリアル・性能を点検",
     "구조·변환·지오메트리·머티리얼·성능 점검"),
    ("Recreate a memorable shot when asked to", "按要求复刻一个经典画面", "依頼に応じて印象的なシーンを再現", "요청 시 인상적인 장면 재현"),
    ("Unwrap UVs and bake texture sets", "展开 UV 并烘焙贴图", "UV 展開とテクスチャベイク", "UV 펼치기와 텍스처 베이크"),
    # The composer's "/" menu and skill chip, and this chat's skill row. "Skills"
    # stays English in the Studio context (the Agent settings tab); here it is the menu's title.
    ("Skills", "技能", "スキル", "스킬"),
    ("Enter to choose, Esc to close", "按 Enter 选择，按 Esc 关闭", "Enterで選択、Escで閉じる", "Enter로 선택, Esc로 닫기"),
    ("No matching skill", "没有匹配的技能", "一致するスキルがありません", "일치하는 스킬 없음"),
    ("Loaded", "已加载", "読み込み済み", "불러옴"),
    ("Use a skill", "使用技能", "スキルを使用", "스킬 사용"),
    ("Remove skill", "移除技能", "スキルを削除", "스킬 제거"),
    ("Skills in this chat", "本次对话中的技能", "このチャットのスキル", "이 채팅의 스킬"),
    ("Stop using this skill", "停止使用此技能", "このスキルの使用を停止", "이 스킬 사용 중지"),
    ("Available when the task finishes", "任务结束后可用", "タスク完了後に使用可能", "작업 완료 후 사용 가능"),
    ("Skill stopped for this chat", "已在本次对话中停用此技能", "このチャットでスキルを停止しました", "이 채팅에서 스킬 사용이 중지됨"),
)
