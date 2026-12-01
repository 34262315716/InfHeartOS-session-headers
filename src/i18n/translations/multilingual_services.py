"""Japanese and Korean copy for shared model services and online updates."""

MESSAGES: tuple[tuple[str, str, str], ...] = (
    # model_services
    (
        'Agent Mode reasoning defaults',
        'エージェントモードの既定の推論レベル',
        '에이전트 모드기본 추론 수준',
    ),
    (
        'Remember a default level for each model. Conversations can override it.',
        'モデルごとに既定のレベルを保存します。会話ごとに変更できます。',
        '모델별 기본 수준을 저장합니다. 대화에서 개별적으로 변경할 수 있습니다.',
    ),
    (
        'Conversation model',
        '会話モデル',
        '대화 모델',
    ),
    (
        'Choose the model whose Agent Mode reasoning default you want to edit.',
        'エージェントモードの既定の推論レベルを設定するモデルを選択します。',
        '에이전트 모드기본 추론 수준을 설정할 모델을 선택하세요.',
    ),
    (
        'Default reasoning level',
        '既定の推論レベル',
        '기본 추론 수준',
    ),
    (
        'Only levels supported by the selected model are available.',
        '選択したモデルが対応するレベルのみ使用できます。',
        '선택한 모델이 지원하는 수준만 사용할 수 있습니다.',
    ),
    (
        'Used when a conversation has no override. Running turns keep their current level.',
        '会話で指定がない場合に使用します。実行中のターンのレベルは変わりません。',
        '대화에서 별도로 지정하지 않으면 사용합니다. 실행 중인 턴의 수준은 유지됩니다.',
    ),
    (
        'Select an available conversation model.',
        '利用可能な会話モデルを選択してください。',
        '사용 가능한 대화 모델을 선택하세요.',
    ),
    (
        'This model has no adjustable reasoning level.',
        'このモデルの推論レベルは変更できません。',
        '이 모델의 추론 수준은 조정할 수 없습니다.',
    ),
    (
        'Could not save the default reasoning level. Please try again.',
        '既定の推論レベルを保存できませんでした。もう一度お試しください。',
        '기본 추론 수준을 저장하지 못했습니다. 다시 시도하세요.',
    ),
    (
        'Models & Services',
        'モデルとサービス',
        '모델 및 서비스',
    ),
    (
        'Text, vision, generation models and connectivity',
        'テキスト・画像理解・生成モデルと接続設定',
        '텍스트·비전·생성 모델 및 연결 설정',
    ),
    (
        'Conversation behavior, tools and web access',
        '会話の動作、ツール、Web アクセス',
        '대화 동작, 도구 및 웹 액세스',
    ),
    (
        'One provider directory for Agent Mode and creative assistance.',
        'エージェントモードと制作支援で共通のプロバイダー一覧を使用します。',
        '에이전트 모드와 창작 지원에서 공통 제공업체 목록을 사용합니다.',
    ),
    (
        'Service providers',
        'サービスプロバイダー',
        '서비스 제공업체',
    ),
    (
        'Configure URLs, API keys and model capabilities once for all text and vision tools.',
        'URL、API キー、モデルの対応機能を一度設定すると、すべてのテキスト・画像理解ツールで共有されます。',
        'URL, API 키, 모델 기능을 한 번 설정하면 모든 텍스트·비전 도구에서 공유합니다.',
    ),
    (
        'Manage providers',
        'プロバイダーを管理',
        '제공업체 관리',
    ),
    (
        'Configure shared text and vision services.',
        '共通のテキスト・画像理解サービスを設定します。',
        '공통 텍스트·비전 서비스를 설정합니다.',
    ),
    (
        'No custom providers configured. Add one to use your API key.',
        'カスタムプロバイダーが未設定です。追加すると、ご自身の API キーを使用できます。',
        '사용자 지정 제공업체가 없습니다. 추가하면 자신의 API 키를 사용할 수 있습니다.',
    ),
    (
        'Default text model',
        '既定のテキストモデル',
        '기본 텍스트 모델',
    ),
    (
        'Default vision model',
        '既定の画像理解モデル',
        '기본 비전 모델',
    ),
    (
        'Used by new conversations, prompt optimization and training assistance.',
        '新しい会話、プロンプトの最適化、トレーニング支援に使用します。',
        '새 대화, 프롬프트 최적화 및 훈련 지원에 사용합니다.',
    ),
    (
        'Follow default text model',
        '既定のテキストモデルに従う',
        '기본 텍스트 모델 따르기',
    ),
    (
        'Follow default vision model',
        '既定の画像理解モデルに従う',
        '기본 비전 모델 따르기',
    ),
    (
        'Follow the default for each input type',
        '入力の種類に応じた既定のモデルに従う',
        '입력 유형별 기본 모델 따르기',
    ),
    (
        'Follow current conversation (legacy)',
        '現在の会話に従う（従来の設定）',
        '현재 대화 따르기(기존 설정)',
    ),
    (
        'Official credits',
        '公式クレジット',
        '공식 크레딧',
    ),
    (
        'Your API provider',
        'ご自身の API プロバイダー',
        '내 API 제공업체',
    ),
    (
        'Official service',
        '公式サービス',
        '공식 서비스',
    ),
    (
        'Uses your logged-in account and bills Genesis CP.',
        'ログイン中のアカウントを使用し、Genesis CP で課金されます。',
        '로그인한 계정을 사용하며 Genesis CP로 과금됩니다.',
    ),
    (
        'Sign in to use official models',
        'ログインすると公式モデルを使用できます',
        '로그인하면 공식 모델을 사용할 수 있습니다',
    ),
    (
        'No official models in the catalog',
        'カタログに公式モデルがありません',
        '카탈로그에 공식 모델이 없습니다',
    ),
    (
        'All official models are disabled',
        'すべての公式モデルが無効になっています',
        '모든 공식 모델이 비활성화되어 있습니다',
    ),
    (
        '{enabled} of {total} official models enabled',
        '公式モデル {total} 件中 {enabled} 件が有効',
        '공식 모델 {total}개 중 {enabled}개 활성화됨',
    ),
    (
        'Official models',
        '公式モデル',
        '공식 모델',
    ),
    (
        'Choose which official models appear in model pickers. Disabling a model keeps saved defaults.',
        'モデル選択欄に表示する公式モデルを選びます。無効にしても保存済みの既定モデルは変わりません。',
        '모델 선택 목록에 표시할 공식 모델을 고릅니다. 비활성화해도 저장된 기본 모델은 유지됩니다.',
    ),
    (
        'Manage models',
        'モデルを管理',
        '모델 관리',
    ),
    (
        'Hide models',
        'モデルを折りたたむ',
        '모델 접기',
    ),
    (
        'Could not save the official model setting: {error}',
        '公式モデルの設定を保存できませんでした：{error}',
        '공식 모델 설정을 저장하지 못했습니다: {error}',
    ),
    (
        'Official protocol',
        '公式サービスのプロトコル',
        '공식 서비스 프로토콜',
    ),
    (
        'Responses is recommended for the official service.',
        '公式サービスには Responses を推奨します。',
        '공식 서비스에는 Responses를 권장합니다.',
    ),
    (
        'Official model catalog',
        '公式モデルカタログ',
        '공식 모델 카탈로그',
    ),
    (
        'Refresh available models after logging in.',
        'ログイン後に利用可能なモデルを更新します。',
        '로그인한 후 사용 가능한 모델 목록을 새로 고칩니다.',
    ),
    (
        'Refresh models',
        'モデルを更新',
        '모델 새로 고침',
    ),
    (
        'Advanced model choices',
        'モデルの詳細設定',
        '모델 고급 선택',
    ),
    (
        'Leave each tool on its default, or explicitly choose a different model.',
        '各ツールで既定のモデルを使用するか、別のモデルを指定します。',
        '각 도구에서 기본 모델을 사용하거나 다른 모델을 지정합니다.',
    ),
    (
        'Recognition and discovery',
        '認識と探索',
        '인식 및 탐색',
    ),
    (
        'Refine a prompt without starting a conversation.',
        '会話を開始せずにプロンプトを最適化します。',
        '대화를 시작하지 않고 프롬프트를 최적화합니다.',
    ),
    (
        'Uses the same visual model for asset focuses and bounded discovery.',
        'アセットの注目箇所の認識と、上限付きの探索に同じ画像理解モデルを使用します。',
        '에셋 관심 영역 인식과 제한된 탐색에 같은 비전 모델을 사용합니다.',
    ),
    (
        'Scene analysis',
        'シーン分析',
        '장면 분석',
    ),
    (
        'Text uses the text default; image input requires a visual model.',
        'テキストには既定のテキストモデルを使用します。画像入力には画像理解モデルが必要です。',
        '텍스트에는 기본 텍스트 모델을 사용합니다. 이미지 입력에는 비전 모델이 필요합니다.',
    ),
    (
        'Training assistance',
        'トレーニング支援',
        '훈련 지원',
    ),
    (
        'Plans and explanations remain subject to training permissions.',
        '計画と説明にもトレーニングの権限が適用されます。',
        '계획과 설명에도 훈련 권한이 적용됩니다.',
    ),
    (
        'Text in images (OCR)',
        '画像内の文字（OCR）',
        '이미지 속 텍스트(OCR)',
    ),
    (
        'Reads text from an image using the default vision model.',
        '既定の画像理解モデルで画像内の文字を読み取ります。',
        '기본 비전 모델로 이미지 속 텍스트를 읽습니다.',
    ),
    (
        'Image to Prompt',
        '画像からプロンプトを作成',
        '이미지로 프롬프트 추출',
    ),
    (
        'Uses the shared vision model and its provider billing.',
        '共通の画像理解モデルを使用し、そのプロバイダーから課金されます。',
        '공통 비전 모델을 사용하며 해당 제공업체에서 과금합니다.',
    ),
    (
        'Background removal',
        '背景を削除',
        '배경 제거',
    ),
    (
        'Requires explicit image output support and the Responses protocol.',
        'モデルが画像出力と Responses プロトコルに明示的に対応している必要があります。',
        '모델이 이미지 출력과 Responses 프로토콜을 명시적으로 지원해야 합니다.',
    ),
    (
        'Uses Sunburst image generation and a local grayscale matte. Legacy Responses choices are preserved but unused.',
        'Sunburst の画像生成とローカルのグレースケールマットを使用します。従来の Responses 設定は保持されますが、使用しません。',
        'Sunburst 이미지 생성과 로컬 그레이스케일 매트를 사용합니다. 기존 Responses 설정은 보존되지만 사용하지 않습니다.',
    ),
    (
        'Effective model',
        '実際に使用するモデル',
        '실제 사용 모델',
    ),
    (
        'The selected service handles this request; no automatic provider fallback.',
        '選択したサービスがこのリクエストを処理します。別のプロバイダーへ自動では切り替えません。',
        '선택한 서비스가 이 요청을 처리합니다. 다른 제공업체로 자동 전환하지 않습니다.',
    ),
    (
        'Legacy image-to-prompt service',
        '従来のプロンプト抽出サービス',
        '기존 프롬프트 추출 서비스',
    ),
    (
        'The legacy image-to-prompt service with fixed credit pricing will not switch services automatically. Before using image-to-prompt, confirm that billing will use the shared vision model.',
        '従来の固定クレジット制サービスから、別のプロバイダーへ自動では切り替えません。画像からプロンプトを作成する前に、共通の画像理解モデルの料金をご確認ください。',
        '기존 고정 크레딧 서비스에서 다른 제공업체로 자동 전환하지 않습니다. 이미지로 프롬프트를 추출하기 전에 공통 비전 모델의 요금을 확인하세요.',
    ),
    (
        'Use shared vision model',
        '共通の画像理解モデルを使用',
        '공통 비전 모델 사용',
    ),
    (
        'Image-to-prompt now uses the shared vision model',
        '画像からのプロンプト作成は共通の画像理解モデルを使用するようになりました',
        '이미지 프롬프트 추출에 공통 비전 모델을 사용합니다',
    ),
    (
        'Vision model',
        '画像理解モデル',
        '비전 모델',
    ),
    (
        'No vision models are available. Configure a model provider first.',
        '利用可能な画像理解モデルがありません。先にモデルプロバイダーを設定してください。',
        '사용 가능한 비전 모델이 없습니다. 먼저 모델 제공업체를 설정하세요.',
    ),
    (
        'The selected model does not support image input',
        '選択したモデルは画像入力に対応していません',
        '선택한 모델이 이미지 입력을 지원하지 않습니다',
    ),
    (
        'Choose vision model',
        '画像理解モデルを選択',
        '비전 모델 선택',
    ),
    (
        'Choose the visual model used for prompt reverse.',
        '画像からのプロンプト作成に使用する画像理解モデルを選択します。',
        '이미지 프롬프트 추출에 사용할 비전 모델을 선택합니다.',
    ),
    (
        'Choose the visual model used for text recognition.',
        '文字認識に使用する画像理解モデルを選択します。',
        '텍스트 인식에 사용할 비전 모델을 선택합니다.',
    ),
    (
        'Right-click to choose vision model',
        '右クリックで画像理解モデルを選択',
        '마우스 오른쪽 버튼으로 비전 모델 선택',
    ),
    (
        'Reverse billing',
        'プロンプト抽出の料金',
        '프롬프트 추출 요금',
    ),
    (
        'Billed by the selected model service; a fixed credit price is not available.',
        '選択したモデルサービスから課金されます。固定のクレジット料金はありません。',
        '선택한 모델 서비스에서 과금합니다. 고정 크레딧 요금은 없습니다.',
    ),
    (
        'Recent model requests',
        '最近のモデルリクエスト',
        '최근 모델 요청',
    ),
    (
        'Local session records show reported usage; missing usage or price stays unknown.',
        '今回の実行中のローカル記録に、報告された使用量を表示します。使用量や料金が提供されなかった場合は不明のまま表示します。',
        '현재 실행의 로컬 기록에 보고된 사용량을 표시합니다. 사용량이나 요금이 제공되지 않으면 알 수 없음으로 표시합니다.',
    ),
    (
        'No requests in this session',
        '今回の実行中のリクエストはありません',
        '현재 실행에서 요청한 내역이 없습니다',
    ),
    (
        'Image, video and 3D services',
        '画像・動画・3D サービス',
        '이미지·동영상·3D 서비스',
    ),
    (
        'Generation retains its own parameters, prices and task history.',
        '生成サービス固有のパラメーター、料金、タスク履歴を保持します。',
        '생성 서비스 고유의 매개변수, 요금 및 작업 기록을 유지합니다.',
    ),
    (
        'Configure conversation behavior, tools and web access for Agent Mode.',
        'エージェントモードの会話の動作、ツール、Web アクセスを設定します。',
        '에이전트 모드의 대화 동작, 도구 및 웹 액세스를 설정합니다.',
    ),
    (
        'Configure tools, permissions and conversation behavior.',
        'ツール、権限、会話の動作を設定します。',
        '도구, 권한 및 대화 동작을 설정합니다.',
    ),
    (
        'Choose a shared visual model in Models & Services. Missing selections never switch providers automatically.',
        '「モデルとサービス」で共通の画像理解モデルを選択してください。指定したモデルが利用できなくても、別のプロバイダーへ自動では切り替えません。',
        '모델 및 서비스에서 공통 비전 모델을 선택하세요. 지정한 모델을 사용할 수 없어도 다른 제공업체로 자동 전환하지 않습니다.',
    ),
    (
        'optimizer',
        'プロンプト最適化',
        '프롬프트 최적화',
    ),
    (
        'recognition',
        '認識と探索',
        '인식 및 탐색',
    ),
    (
        'scene_analysis',
        'シーン分析',
        '장면 분석',
    ),
    (
        'training',
        'トレーニング支援',
        '훈련 지원',
    ),
    (
        'suggestions',
        '会話の提案',
        '대화 제안',
    ),
    (
        'prompt_reverse',
        '画像からプロンプトを作成',
        '이미지로 프롬프트 추출',
    ),
    (
        'genesis',
        'エージェントモードの会話',
        '에이전트 모드 대화',
    ),
    (
        'completed',
        '完了',
        '완료됨',
    ),
    (
        'cancelled',
        'キャンセル済み',
        '취소됨',
    ),
    (
        'timed_out',
        'タイムアウト',
        '시간 초과',
    ),
    (
        'failed',
        '失敗',
        '실패',
    ),
    (
        'The model request reached its time limit. No retry was sent.',
        'モデルリクエストがタイムアウトしました。再試行は送信していません。',
        '모델 요청 시간이 초과되었습니다. 재시도 요청은 보내지 않았습니다.',
    ),
    (
        'The model request failed. Check the connection in Models & Services and retry explicitly.',
        'モデルリクエストに失敗しました。「モデルとサービス」で接続を確認し、手動で再試行してください。',
        '모델 요청에 실패했습니다. 모델 및 서비스에서 연결을 확인한 후 직접 다시 시도하세요.',
    ),
    (
        'The model service is busy. Try again in a moment.',
        'モデルサービスが混み合っています。しばらくしてから再試行してください。',
        '모델 서비스가 혼잡합니다. 잠시 후 다시 시도하세요.',
    ),
    (
        'Not enough Genesis CP for the official model. Exchange Tripo credits for Genesis CP in the Account Center, then retry.',
        '公式モデルを使用するための Genesis CP が不足しています。アカウントセンターで Tripo クレジットを Genesis CP に交換し、再試行してください。',
        '공식 모델을 사용할 Genesis CP가 부족합니다. 계정 센터에서 Tripo 크레딧을 Genesis CP로 교환한 후 다시 시도하세요.',
    ),
    (
        'The model response was incomplete. Shorten the request or retry explicitly.',
        'モデルの応答が不完全でした。リクエストを短くするか、手動で再試行してください。',
        '모델 응답이 불완전합니다. 요청을 줄이거나 직접 다시 시도하세요.',
    ),
    (
        'The model provider returned no usable text.',
        'モデルプロバイダーから利用可能なテキストが返されませんでした。',
        '모델 제공업체가 사용 가능한 텍스트를 반환하지 않았습니다.',
    ),
    (
        'An auxiliary request cannot contain executable actions or continuations.',
        '補助リクエストに実行可能な操作や継続指示を含めることはできません。',
        '보조 요청에는 실행 가능한 작업이나 계속 실행 지시를 포함할 수 없습니다.',
    ),
    (
        'Model request cancelled',
        'モデルリクエストをキャンセルしました',
        '모델 요청이 취소되었습니다',
    ),
    (
        'The auxiliary request contains an unsupported input.',
        '補助リクエストに未対応の入力が含まれています。',
        '보조 요청에 지원하지 않는 입력이 포함되어 있습니다.',
    ),
    (
        'The model input file is unavailable. Select the attachment again.',
        'モデルの入力ファイルを利用できません。添付ファイルを選び直してください。',
        '모델 입력 파일을 사용할 수 없습니다. 첨부 파일을 다시 선택하세요.',
    ),
    (
        'The model input limit was exceeded. Remove an attachment or choose another model.',
        'モデルの入力数の上限を超えました。添付ファイルを減らすか、別のモデルを選択してください。',
        '모델의 입력 개수 제한을 초과했습니다. 첨부 파일을 줄이거나 다른 모델을 선택하세요.',
    ),
    (
        'The model input size limit was exceeded. Use a smaller attachment or another model.',
        'モデルの入力サイズの上限を超えました。添付ファイルを小さくするか、別のモデルを選択してください。',
        '모델의 입력 크기 제한을 초과했습니다. 첨부 파일 크기를 줄이거나 다른 모델을 선택하세요.',
    ),
    (
        'The model needs a connection and credentials. Review Models & Services.',
        'モデルの接続先と認証情報が必要です。「モデルとサービス」を確認してください。',
        '모델의 연결 주소와 인증 정보가 필요합니다. 모델 및 서비스를 확인하세요.',
    ),
    (
        'The model provider reported an error. Review Models & Services and retry explicitly.',
        'モデルプロバイダーからエラーが返されました。「モデルとサービス」を確認し、手動で再試行してください。',
        '모델 제공업체가 오류를 반환했습니다. 모델 및 서비스를 확인한 후 직접 다시 시도하세요.',
    ),
    (
        'The model request could not finish cleanly. Retry explicitly.',
        'モデルリクエストを正常に完了できませんでした。手動で再試行してください。',
        '모델 요청을 정상적으로 완료하지 못했습니다. 직접 다시 시도하세요.',
    ),
    (
        'The model response exceeded the output limit.',
        'モデルの応答が出力の上限を超えました。',
        '모델 응답이 출력 제한을 초과했습니다.',
    ),
    (
        'The model returned an unsupported executable action.',
        'モデルから未対応の実行可能な操作が返されました。',
        '모델이 지원하지 않는 실행 작업을 반환했습니다.',
    ),
    (
        'The selected model does not support file input. Choose another model in Models & Services.',
        '選択したモデルはファイル入力に対応していません。「モデルとサービス」で別のモデルを選択してください。',
        '선택한 모델이 파일 입력을 지원하지 않습니다. 모델 및 서비스에서 다른 모델을 선택하세요.',
    ),
    (
        'The selected model does not support image input. Choose a vision model in Models & Services.',
        '選択したモデルは画像入力に対応していません。「モデルとサービス」で画像理解モデルを選択してください。',
        '선택한 모델이 이미지 입력을 지원하지 않습니다. 모델 및 서비스에서 비전 모델을 선택하세요.',
    ),
    (
        'This model protocol is unavailable. Choose a model in Models & Services.',
        'このモデルのプロトコルは利用できません。「モデルとサービス」でモデルを選び直してください。',
        '이 모델의 프로토콜을 사용할 수 없습니다. 모델 및 서비스에서 모델을 다시 선택하세요.',
    ),
    (
        'Vision model · Configure in Model Services',
        '画像理解モデル · 「モデルとサービス」で設定',
        '비전 모델 · 모델 및 서비스에서 설정',
    ),
    (
        'Official service · Billed by usage',
        '公式サービス · 使用量に応じて課金',
        '공식 서비스 · 사용량에 따라 과금',
    ),
    (
        'Your provider · Billed by usage',
        'ご自身のプロバイダー · 使用量に応じて課金',
        '내 제공업체 · 사용량에 따라 과금',
    ),
    (
        'Usage',
        '使用量制',
        '사용량 기준',
    ),
    (
        'Reverse-engineer the current viewport image',
        '現在のビューポート画像からプロンプトを作成',
        '현재 뷰포트 이미지로 프롬프트 추출',
    ),
    (
        'Append to the original prompt when finished. If the prompt has been edited, it will not be overwritten.',
        '未編集のプロンプトの末尾に追加します',
        '수정하지 않은 프롬프트 끝에 추가합니다',
    ),
    (
        'Click again to cancel pending insertion',
        'もう一度クリックすると追加待ちをキャンセルします',
        '다시 클릭하면 대기 중인 삽입을 취소합니다',
    ),
    (
        'Unable to prepare the reverse-prompt image',
        'プロンプト抽出用の画像を準備できません',
        '프롬프트 추출용 이미지를 준비할 수 없습니다',
    ),
    (
        'Unable to prepare the reverse-prompt image: No Camera in Scene',
        'プロンプト抽出用の画像を準備できません：シーンにカメラがありません',
        '프롬프트 추출용 이미지를 준비할 수 없습니다: 장면에 카메라가 없습니다',
    ),
    (
        'Image-to-prompt returned no usable text',
        'プロンプト抽出で利用可能なテキストが返されませんでした',
        '프롬프트 추출에서 사용 가능한 텍스트를 반환하지 않았습니다',
    ),
    (
        'Image-to-prompt timed out. Please retry manually.',
        'プロンプト抽出がタイムアウトしました。手動で再試行してください。',
        '프롬프트 추출 시간이 초과되었습니다. 직접 다시 시도하세요.',
    ),
    (
        'Prompt reverse failed. Check the selected service and retry.',
        'プロンプト抽出に失敗しました。選択したサービスを確認し、再試行してください。',
        '프롬프트 추출에 실패했습니다. 선택한 서비스를 확인한 후 다시 시도하세요.',
    ),
    (
        'Image-to-prompt canceled. Model requests already sent may still incur charges.',
        'プロンプト抽出をキャンセルしました。送信済みのリクエストには料金が発生する場合があります',
        '프롬프트 추출이 취소되었습니다. 이미 보낸 요청에는 요금이 발생할 수 있습니다',
    ),
    (
        'The reverse-prompt image is unavailable or larger than 32 MB',
        'プロンプト抽出用の画像を利用できないか、サイズが 32 MB を超えています',
        '프롬프트 추출용 이미지를 사용할 수 없거나 크기가 32 MB를 초과합니다',
    ),
    (
        'OCR uses the selected vision model and is billed by that service',
        'OCR は選択した画像理解モデルを使用し、そのサービスから課金されます',
        'OCR은 선택한 비전 모델을 사용하며 해당 서비스에서 과금합니다',
    ),
    (
        'OCR image is unavailable or too large',
        'OCR 用の画像を利用できないか、サイズが大きすぎます',
        'OCR 이미지를 사용할 수 없거나 크기가 너무 큽니다',
    ),
    (
        'Failed to prepare OCR image',
        'OCR 用の画像を準備できませんでした',
        'OCR 이미지를 준비하지 못했습니다',
    ),
    (
        'OCR failed. Check the selected vision model and retry.',
        'OCR に失敗しました。選択した画像理解モデルを確認し、再試行してください。',
        'OCR에 실패했습니다. 선택한 비전 모델을 확인한 후 다시 시도하세요.',
    ),
    (
        'OCR timed out. Retry explicitly.',
        'OCR がタイムアウトしました。手動で再試行してください。',
        'OCR 시간이 초과되었습니다. 직접 다시 시도하세요.',
    ),
    (
        'OCR returned no text',
        'OCR で文字が検出されませんでした',
        'OCR이 텍스트를 반환하지 않았습니다',
    ),
    (
        'Sign in to upload images for this vision service',
        'この画像理解サービスに画像をアップロードするには、ログインしてください',
        '이 비전 서비스에 이미지를 업로드하려면 로그인하세요',
    ),
    (
        'The target changed. Use Current Target to continue here.',
        '対象が変更されました。「現在の対象を使用」で続行できます。',
        '대상이 변경되었습니다. 현재 대상 사용을 눌러 계속할 수 있습니다.',
    ),
    (
        'Use Current Target',
        '現在の対象を使用',
        '현재 대상 사용',
    ),
    (
        'Open an image or video prompt to use the current target.',
        '現在の対象を使用するには、画像または動画のプロンプトを開いてください。',
        '현재 대상을 사용하려면 이미지 또는 동영상 프롬프트를 여세요.',
    ),
    (
        'Based on previous inputs. You can optimize again or replace the current prompt.',
        '以前の入力に基づく結果です。再度最適化するか、現在のプロンプトを置き換えられます。',
        '이전 입력을 바탕으로 생성한 결과입니다. 다시 최적화하거나 현재 프롬프트를 바꿀 수 있습니다.',
    ),
    (
        'Replace Current Prompt',
        '現在のプロンプトを置換',
        '현재 프롬프트 바꾸기',
    ),
    (
        'Choose Replace Current Prompt to apply this result.',
        'この結果を適用するには「現在のプロンプトを置換」を選択してください。',
        '이 결과를 적용하려면 현재 프롬프트 바꾸기를 선택하세요.',
    ),
    (
        'A new result is ready. Your preview edits have been kept.',
        '新しい結果ができました。プレビューでの編集内容は保持されています。',
        '새 결과가 준비되었습니다. 미리보기에서 편집한 내용은 유지되었습니다.',
    ),
    (
        'Replace Preview with New Result',
        '新しい結果でプレビューを置換',
        '새 결과로 미리보기 바꾸기',
    ),
    (
        'Keep My Edits',
        '編集内容を保持',
        '내 편집 내용 유지',
    ),
    (
        'Review the new result or keep your edits before optimizing again.',
        '再度最適化する前に、新しい結果を使うか、編集内容を保持するか選択してください。',
        '다시 최적화하기 전에 새 결과를 사용하거나 편집 내용 유지를 선택하세요.',
    ),
    (
        'Used by recognition, OCR, image analysis and visual image tools.',
        '認識、OCR、画像分析、画像理解ツールで使用します。',
        '인식, OCR, 이미지 분석 및 비전 이미지 도구에서 사용합니다.',
    ),
    (
        'Supports Image Output',
        '画像出力に対応',
        '이미지 출력 지원',
    ),
    (
        'Allow image generation through the Responses protocol; enable only when confirmed by the provider',
        'Responses プロトコルでの画像生成を許可します。プロバイダーが対応を明示している場合のみ有効にしてください',
        'Responses 프로토콜을 통한 이미지 생성을 허용합니다. 제공업체가 지원을 확인한 경우에만 활성화하세요',
    ),
    (
        'ocr',
        '画像の文字認識',
        '이미지 텍스트 인식',
    ),
    (
        'background_removal',
        '背景を削除',
        '배경 제거',
    ),
    (
        'Image editor target changed; background removal was not submitted',
        '画像エディターの対象が変更されたため、背景削除リクエストを送信しませんでした',
        '이미지 편집 대상이 변경되어 배경 제거 요청을 보내지 않았습니다',
    ),
    (
        'Retry settings migration',
        '設定の移行を再試行',
        '설정 이전 다시 시도',
    ),
    (
        'Retry after repairing the saved configuration. Original settings remain preserved.',
        '保存済みの設定を修復してから再試行してください。元の設定は保持されます。',
        '저장된 설정을 복구한 후 다시 시도하세요. 원래 설정은 보존됩니다.',
    ),
    (
        'Retry migration',
        '移行を再試行',
        '이전 다시 시도',
    ),
    (
        'Use shared defaults instead',
        '共通の既定設定を使用する',
        '공통 기본 설정 사용하기',
    ),
    (
        'Explicitly stop importing failed legacy selections and use the defaults chosen above. Original settings remain preserved.',
        '移行に失敗した従来の選択内容の取り込みを停止し、上で選んだ既定のモデルを使用します。元の設定は保持されます。',
        '이전에 실패한 기존 선택 항목 가져오기를 중단하고 위에서 고른 기본 모델을 사용합니다. 원래 설정은 보존됩니다.',
    ),
    (
        'Use shared defaults',
        '共通の既定設定を使用',
        '공통 기본 설정 사용',
    ),
    # online_update
    (
        'New release',
        '新しいバージョン',
        '새 버전',
    ),
    (
        'NEW RELEASE',
        '新バージョン公開',
        '새 버전 출시',
    ),
    (
        'Updating',
        '更新しています',
        '업데이트 중',
    ),
    (
        'UPDATING',
        '更新中',
        '업데이트 중',
    ),
    (
        'Update complete',
        '更新完了',
        '업데이트 완료',
    ),
    (
        'COMPLETED',
        '完了',
        '완료됨',
    ),
    (
        'Update failed',
        '更新失敗',
        '업데이트 실패',
    ),
    (
        'UPDATE FAILED',
        '更新失敗',
        '업데이트 실패',
    ),
    (
        'Download',
        'ダウンロード',
        '다운로드',
    ),
    (
        'Verify',
        '検証',
        '검증',
    ),
    (
        'Install',
        'インストール',
        '설치',
    ),
    (
        'Downloading InfHeartOS {version}',
        'InfHeartOS {version} をダウンロードしています',
        'InfHeartOS {version} 다운로드 중',
    ),
    (
        'Verifying InfHeartOS {version}',
        'InfHeartOS {version} を検証しています',
        'InfHeartOS {version} 검증 중',
    ),
    (
        'Installing InfHeartOS {version}',
        'InfHeartOS {version} をインストールしています',
        'InfHeartOS {version} 설치 중',
    ),
    (
        'Latest',
        '最新',
        '최신',
    ),
    (
        'Current version',
        '現在のバージョン',
        '현재 버전',
    ),
    (
        'Current',
        '現在',
        '현재',
    ),
    (
        'Released {date}',
        '{date} 公開',
        '{date} 출시',
    ),
    (
        'Includes {count} releases',
        '{count} バージョン分を表示',
        '{count}개 버전 포함',
    ),
    (
        'Package {size} MB',
        'パッケージ {size} MB',
        '패키지 {size} MB',
    ),
    (
        'SHA-256 verified',
        'SHA-256 検証済み',
        'SHA-256 검증 완료',
    ),
    (
        'New version ready',
        '新しいバージョンを利用できます',
        '새 버전이 준비되었습니다',
    ),
    (
        "What's new",
        '更新内容',
        '업데이트 내용',
    ),
    (
        'Collapse',
        '折りたたむ',
        '접기',
    ),
    (
        'Show all',
        'すべて表示',
        '모두 보기',
    ),
    (
        'This release has no changelog.',
        'このバージョンの更新履歴はありません。',
        '이 버전에는 변경 내역이 없습니다.',
    ),
    (
        'Downloads in the background; restart Blender to apply',
        'バックグラウンドでダウンロードします。Blender を再起動すると適用されます',
        '백그라운드에서 다운로드합니다. Blender를 재시작하면 적용됩니다',
    ),
    (
        'Remind me later',
        '後で通知',
        '나중에 알림',
    ),
    (
        'Update now',
        '今すぐ更新',
        '지금 업데이트',
    ),
    (
        'Skip this version',
        'このバージョンをスキップ',
        '이 버전 건너뛰기',
    ),
    (
        'Verifying the package…',
        'パッケージを検証しています…',
        '패키지를 검증하는 중…',
    ),
    (
        'Installing…',
        'インストールしています…',
        '설치 중…',
    ),
    (
        'The package size and SHA-256 are verified before installing; a failure at any step leaves the installed version unchanged.',
        'インストール前にパッケージのサイズと SHA-256 を検証します。どの手順で失敗しても、インストール済みのバージョンは変更されません。',
        '설치 전에 패키지 크기와 SHA-256을 검증합니다. 어느 단계에서 실패해도 설치된 버전은 변경되지 않습니다.',
    ),
    (
        'Keep using Blender; the update runs in the background',
        'Blender をそのまま使用できます。更新はバックグラウンドで実行されます',
        'Blender를 계속 사용해도 됩니다. 업데이트는 백그라운드에서 진행됩니다',
    ),
    (
        'Run in background',
        'バックグラウンドで実行',
        '백그라운드에서 실행',
    ),
    (
        'Cancel update',
        '更新をキャンセル',
        '업데이트 취소',
    ),
    (
        'Finished in {seconds} s · Restart Blender to use the new version',
        '{seconds} 秒で完了 · 新しいバージョンを使うには Blender を再起動してください',
        '{seconds}초 만에 완료 · 새 버전을 사용하려면 Blender를 재시작하세요',
    ),
    (
        'The current file has unsaved changes.',
        '現在のファイルに未保存の変更があります。',
        '현재 파일에 저장하지 않은 변경 사항이 있습니다.',
    ),
    (
        'Updated to {version}',
        '{version} に更新しました',
        '{version}(으)로 업데이트되었습니다',
    ),
    (
        'Unknown error',
        '不明なエラー',
        '알 수 없는 오류',
    ),
    (
        'The update was not installed',
        '更新はインストールされませんでした',
        '업데이트가 설치되지 않았습니다',
    ),
    (
        'The installed version was not modified.',
        'インストール済みのバージョンは変更されていません。',
        '설치된 버전은 변경되지 않았습니다.',
    ),
    (
        'Save and restart',
        '保存して再起動',
        '저장 후 재시작',
    ),
    (
        'Restart now',
        '今すぐ再起動',
        '지금 재시작',
    ),
    (
        'Restart later',
        '後で再起動',
        '나중에 재시작',
    ),
    (
        'Or restart later; the new version applies the next time Blender starts',
        '後で再起動することもできます。新しいバージョンは次回の Blender 起動時に適用されます',
        '나중에 재시작해도 됩니다. 새 버전은 다음에 Blender를 시작할 때 적용됩니다',
    ),
    (
        'Close',
        '閉じる',
        '닫기',
    ),
    (
        'Retry',
        '再試行',
        '다시 시도',
    ),
    (
        'If this keeps happening, check the network settings',
        '繰り返し発生する場合は、ネットワーク設定を確認してください',
        '계속 발생하면 네트워크 설정을 확인하세요',
    ),
    (
        'Copy diagnostics',
        '診断情報をコピー',
        '진단 정보 복사',
    ),
    (
        'Updating InfHeartOS',
        'InfHeartOS を更新しています',
        'InfHeartOS 업데이트 중',
    ),
    (
        'Click to show progress',
        'クリックして進行状況を表示',
        '클릭하여 진행 상황 보기',
    ),
    (
        'A new version is available',
        '新しいバージョンがあります',
        '새 버전을 사용할 수 있습니다',
    ),
    (
        'Refresh updates before installing the latest newer version',
        '最新バージョンをインストールする前に、更新情報を再取得してください',
        '최신 버전을 설치하기 전에 업데이트 정보를 새로 고치세요',
    ),
    (
        'An update is already in progress',
        'すでに更新が実行中です',
        '이미 업데이트가 진행 중입니다',
    ),
    (
        'This add-on runs from a source checkout; online updates never overwrite it',
        'このアドオンはソースのチェックアウトから実行されているため、オンライン更新で上書きしません',
        '이 애드온은 소스 체크아웃에서 실행 중이므로 온라인 업데이트로 덮어쓰지 않습니다',
    ),
    (
        'The release has no valid download address',
        'このリリースには有効なダウンロード URL がありません',
        '이 릴리스에는 유효한 다운로드 주소가 없습니다',
    ),
    (
        'The downloaded file size does not match the release',
        'ダウンロードしたファイルのサイズがリリース情報と一致しません',
        '다운로드한 파일 크기가 릴리스 정보와 일치하지 않습니다',
    ),
    (
        'SHA-256 verification of the downloaded file failed',
        'ダウンロードしたファイルの SHA-256 検証に失敗しました',
        '다운로드한 파일의 SHA-256 검증에 실패했습니다',
    ),
    (
        'Download failed',
        'ダウンロード失敗',
        '다운로드 실패',
    ),
    (
        'Installing the update failed',
        '更新のインストールに失敗しました',
        '업데이트 설치에 실패했습니다',
    ),
    (
        'About & Updates',
        'このアプリについて・更新',
        '정보 및 업데이트',
    ),
    (
        'Version, release notes and online updates',
        'バージョン、リリースノート、オンライン更新',
        '버전, 릴리스 노트 및 온라인 업데이트',
    ),
    (
        'Check the installed version and install new releases.',
        'インストール済みのバージョンの確認と、新しいバージョンのインストールを行います。',
        '설치된 버전을 확인하고 새 버전을 설치합니다.',
    ),
    (
        'Checking…',
        '確認しています…',
        '확인 중…',
    ),
    (
        'Not checked',
        '未確認',
        '확인하지 않음',
    ),
    (
        'Up to date',
        '最新です',
        '최신 상태',
    ),
    (
        'Installed version',
        'インストール済みのバージョン',
        '설치된 버전',
    ),
    (
        'The InfHeartOS version running now.',
        '現在実行中の InfHeartOS のバージョンです。',
        '현재 실행 중인 InfHeartOS 버전입니다.',
    ),
    (
        'Latest version',
        '最新バージョン',
        '최신 버전',
    ),
    (
        'The newest published release.',
        '最新の公開済みバージョンです。',
        '가장 최근에 출시된 버전입니다.',
    ),
    (
        'Check for updates',
        '更新を確認',
        '업데이트 확인',
    ),
    (
        'Request version information now.',
        'バージョン情報を今すぐ取得します。',
        '지금 버전 정보를 가져옵니다.',
    ),
    (
        'Check now',
        '今すぐ確認',
        '지금 확인',
    ),
    (
        'View update',
        '更新を表示',
        '업데이트 보기',
    ),
    (
        'Open release notes and install progress.',
        'リリースノートとインストールの進行状況を開きます。',
        '릴리스 노트와 설치 진행 상황을 엽니다.',
    ),
    (
        'Open',
        '開く',
        '열기',
    ),
    (
        'Update behavior',
        '更新の動作',
        '업데이트 동작',
    ),
    (
        'Check for updates on startup',
        '起動時に更新を確認',
        '시작 시 업데이트 확인',
    ),
    (
        'Request version information in the background; nothing is downloaded automatically.',
        'バージョン情報をバックグラウンドで取得します。自動ダウンロードは行いません。',
        '백그라운드에서 버전 정보를 가져옵니다. 자동으로 다운로드하지 않습니다.',
    ),
    (
        'Show the new release presentation',
        '新バージョンの案内を表示',
        '새 버전 안내 표시',
    ),
    (
        'Present a newly published version when Studio opens; otherwise only a dot appears.',
        'Studio を開いたときに新バージョンの案内を表示します。オフにすると通知ドットのみ表示します。',
        'Studio를 열 때 새 버전 안내를 표시합니다. 끄면 알림 점만 표시합니다.',
    ),
    (
        'Skipped version',
        'スキップしたバージョン',
        '건너뛴 버전',
    ),
    (
        'Version {version} will not be presented again.',
        'バージョン {version} の案内を再表示しません。',
        '{version} 버전 안내를 다시 표시하지 않습니다.',
    ),
    (
        'Show again',
        '再表示',
        '다시 표시',
    ),
    (
        'Check the current version, then check for and install new InfHeartOS releases.',
        '現在のバージョンを確認し、InfHeartOS の新しいバージョンを確認・インストールします。',
        '현재 버전을 확인하고 InfHeartOS 새 버전을 확인·설치합니다.',
    ),
    (
        'Update available: {version}',
        '更新可能：{version}',
        '업데이트 가능: {version}',
    ),
    (
        'Required update: {version}',
        '必須アップデート：{version}',
        '필수 업데이트: {version}',
    ),
    (
        'Required update',
        '必須アップデート',
        '필수 업데이트',
    ),
    (
        'This update is required',
        'このアップデートは必須です',
        '이 업데이트는 필수입니다',
    ),
    (
        'This update is required; install it, then restart Blender',
        'このアップデートは必須です。インストール後に Blender を再起動してください',
        '이 업데이트는 필수입니다. 설치한 뒤 Blender를 다시 시작하세요',
    ),
    (
        'Update to {version}',
        '{version} に更新',
        '{version}(으)로 업데이트',
    ),
    (
        'Last checked',
        '前回の確認',
        '마지막 확인',
    ),
    (
        'just now',
        'たった今',
        '방금',
    ),
    (
        '{count} min ago',
        '{count} 分前',
        '{count}분 전',
    ),
    (
        '{count} h ago',
        '{count} 時間前',
        '{count}시간 전',
    ),
    (
        'Never',
        '未実施',
        '없음',
    ),
    (
        'Update preferences',
        '更新の設定',
        '업데이트 설정',
    ),
    (
        'Release notes (from the release channel)',
        'リリースノート（リリースチャンネルから取得）',
        '릴리스 노트(출시 채널에서 제공)',
    ),
    (
        'Restore reminders',
        '通知を再開',
        '알림 복원',
    ),
    (
        '{version} — the reveal for this version will not pop up again.',
        '{version} — このバージョンの案内は再度ポップアップしません。',
        '{version} — 이 버전 안내를 다시 팝업으로 표시하지 않습니다.',
    ),
    (
        'Test update: skipped replacing the add-on files',
        '更新テスト：アドオンファイルの置き換えをスキップしました',
        '테스트 업데이트: 애드온 파일 교체를 건너뛰었습니다',
    ),
    (
        'Fetching version information, try again in a moment',
        'バージョン情報を取得中です。しばらくしてから再試行してください',
        '버전 정보를 가져오는 중입니다. 잠시 후 다시 시도하세요',
    ),
    (
        'Open InfHeartOS Studio first',
        '先に InfHeartOS Studio を開いてください',
        '먼저 InfHeartOS Studio를 여세요',
    ),
    (
        'Open the Studio update window and run the update without replacing the add-on files',
        'Studio の更新ウィンドウを開き、アドオンファイルを置き換えずに更新手順を実行します',
        'Studio 업데이트 창을 열어 애드온 파일을 교체하지 않고 업데이트 절차를 실행합니다',
    ),
)
