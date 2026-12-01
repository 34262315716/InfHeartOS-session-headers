from .midjourney_video import MESSAGES as midjourney_video_messages
from .video_generation import MESSAGES as video_generation_messages
from .agent_guide import CONTEXT as AGENT_GUIDE_TCTX, MESSAGES as agent_guide_messages
from .task_status import CONTEXT as TASK_STATUS_TCTX, MESSAGES as task_status_messages
from .squad_modes import CONTEXT as SQUAD_MODE_TCTX, MESSAGES as squad_mode_messages
from .skills import CONTEXT as SKILLS_TCTX, MESSAGES as skill_messages
from .training import STATUS_CONTEXT as TRAINING_STATUS_TCTX, STATUS_MESSAGES as training_status_messages
from .service_regions import MESSAGES as service_region_messages
from .novice_declutter import MESSAGES as novice_declutter_messages
from .agent_visibility import COMMENTARY as agent_commentary_messages, MESSAGES as agent_visibility_messages
from .local_recognition_ux import MESSAGES as local_recognition_ux_messages
from .focus_discovery import MESSAGES as focus_discovery_messages
from .scene_placement import DEFAULT_CONTEXT_MESSAGES as scene_placement_default_context
from .scene_placement import MESSAGES as scene_placement_messages
from .master_move import MESSAGES as master_move_messages
from .account_wallet import MESSAGES as account_wallet_messages
from .ui_polish import MESSAGES as ui_polish_messages
from .blender_contexts import PROPERTY_LABELS as property_context_messages, TOOLTIPS as tooltip_messages
from .proofread_block import apply_updates as apply_proofread_updates
from .studio_modes import MESSAGES as studio_modes_messages
from .environment_generation import MESSAGES as environment_generation_messages
from .window_data import MESSAGES as window_data_messages
from .asset_naming import MESSAGES as asset_naming_messages
from .preview_performance import MESSAGES as preview_performance_messages, QUALITY_MESSAGES as preview_quality_messages
from .asset_lifecycle import MESSAGES as asset_lifecycle_messages
"""Korean product catalog. English source text is the explicit fallback."""
from .asset_labels import KO as asset_label_messages
from .zh_hans.contexts import OPS_TCTX, STUDIO_TCTX
from .multilingual import entries
from .theme_collections import MESSAGES as theme_collection_messages
from .proofreading import MESSAGES as proofreading_messages
translations = entries(2)
translations += tuple((row[0], row[3], context) for row in proofreading_messages
                      for context in (None, STUDIO_TCTX, "BlenderAIStudioPropTCTX"))


translations = (*translations, *((source, target, context) for source, target in asset_label_messages
    for context in (None, "", STUDIO_TCTX, "AssetLibraryTags")))

translations += (("Assets", "에셋", "AssetLibrary"),)

translations += (('Layout', '레이아웃', 'AssetLibrary'),)

translations += (('Change', '변경', 'AssetLibrary'), ('Clear', '지우기', 'AssetLibrary'), ('Refresh', '새로고침', 'AssetLibrary'))

translations += tuple((row[0], row[3], "ThemeCollection") for row in theme_collection_messages)
translations += tuple((row[0], row[3], context) for row in theme_collection_messages
                      if row[0] in {"Theme generation", "Collections"}
                      for context in (None, STUDIO_TCTX, "AssetLibrary"))

translations += tuple((row[0], row[3], context) for row in asset_lifecycle_messages
                      for context in (None, "", STUDIO_TCTX, "AssetLibrary"))

_preview_existing = {(row[2] if len(row) > 2 else None, row[0]) for row in translations}
translations += tuple((row[0], row[3], context) for row in preview_performance_messages
                      for context in (None, "", STUDIO_TCTX, "AssetLibrary", "BlenderAIStudioPropTCTX")
                      if (context, row[0]) not in _preview_existing)
translations += tuple((row[0], row[3], "AssetPreview") for row in preview_quality_messages)

translations += tuple((row[0], row[3], context) for row in asset_naming_messages
                      for context in (None, "", STUDIO_TCTX, "BlenderAIStudioPropTCTX"))

translations += tuple((row[0], row[3], context) for row in service_region_messages
                      for context in (None, "", STUDIO_TCTX, "BlenderAIStudioPropTCTX"))

# Studio and preference contexts only: short labels such as "Simple" must not
# replace Blender's own translations in the default context.
translations += tuple((row[0], row[3], context) for row in novice_declutter_messages
                      for context in (STUDIO_TCTX, "BlenderAIStudioPropTCTX"))

# The Agent's action vocabulary and viewport marks, Studio and preference
# contexts only, like the declutter labels above.
translations += tuple((row[0], row[3], context) for row in agent_visibility_messages
                      for context in (STUDIO_TCTX, "BlenderAIStudioPropTCTX"))
# Commentary lines use the same contexts as the Chinese character commentary.
translations += tuple((row[0], row[2], context) for row in agent_commentary_messages
                      for context in (None, "BlenderAIStudioPropTCTX", STUDIO_TCTX))

# Guide cards, footprints and guide chips keep their own context: "Next" reads
# "next page" in the Studio context.
translations += tuple((row[0], row[3], AGENT_GUIDE_TCTX) for row in agent_guide_messages)

# Task states keep their own context too: "Planning" is a behavior slider and
# "In progress" a training course in the Studio context.
translations += tuple((row[0], row[3], TASK_STATUS_TCTX) for row in task_status_messages)
translations += tuple((row[0], row[3], SQUAD_MODE_TCTX) for row in squad_mode_messages)
translations += tuple((row[0], row[3], SKILLS_TCTX) for row in skill_messages)
translations += tuple((row[0], row[3], TRAINING_STATUS_TCTX) for row in training_status_messages)

# Object rail, sampling and action-result copy, Studio and preference contexts
# only, like the declutter labels above.
translations += tuple((row[0], row[3], context) for row in local_recognition_ux_messages
                      for context in (STUDIO_TCTX, "BlenderAIStudioPropTCTX"))
# The discovery panel, its AI viewer and marker copy, in the same contexts.
translations += tuple((row[0], row[3], context) for row in focus_discovery_messages
                      for context in (STUDIO_TCTX, "BlenderAIStudioPropTCTX"))
# Placement, drops, arrangement and scatter guidance; the scatter help switch's
# description also reads in the default context its property uses.
translations += tuple((row[0], row[3], context) for row in scene_placement_messages
                      for context in (STUDIO_TCTX, "BlenderAIStudioPropTCTX", "BlenderAIStudioOperatorTCTX"))
translations += tuple((row[0], row[3], None) for row in scene_placement_messages
                      if row[0] in scene_placement_default_context)
# Master Move, its moves and AI suggestions, in the same contexts.
translations += tuple((row[0], row[3], context) for row in master_move_messages
                      for context in (STUDIO_TCTX, "BlenderAIStudioPropTCTX"))
# The wallet, usage plan, servers, HUD battery and Aurora; her preferences read in the property context.
translations += tuple((row[0], row[3], context) for row in account_wallet_messages
                      for context in (STUDIO_TCTX, "BlenderAIStudioPropTCTX"))
# Rail and toolbar menus, the Agent toolbar and Agent configuration; property text reads in the default context.
translations += tuple((row[0], row[3], context) for row in ui_polish_messages
                      for context in (None, STUDIO_TCTX, "BlenderAIStudioPropTCTX"))
# Studio modes, the Common page's Agent rows, custom instructions and settings search; preferences read in the property context.
translations += tuple((row[0], row[3], context) for row in studio_modes_messages
                      for context in (None, STUDIO_TCTX, "BlenderAIStudioPropTCTX"))
translations += tuple((row[0], row[3], context) for row in environment_generation_messages
                      for context in (None, STUDIO_TCTX))

translations += tuple((row[0], row[3], context) for row in window_data_messages
                      for context in (None, STUDIO_TCTX, OPS_TCTX))

# Property labels name their context; keep the wording they showed in the default context. Rows only
# fill a property-context gap, so an existing property-context translation stays.
_property_existing = {(row[2] if len(row) > 2 else None, row[0]) for row in translations}
translations += tuple((row[0], row[3], "BlenderAIStudioPropTCTX") for row in property_context_messages
                      if row[3] and ("BlenderAIStudioPropTCTX", row[0]) not in _property_existing)
# Blender reads descriptions in its default context only; copy the add-on's wording there where it is missing.
_default_existing = {row[0] for row in translations if (row[2] if len(row) > 2 else None) in (None, "", "*")}
translations += tuple((row[0], row[3], None) for row in tooltip_messages
                      if row[3] and row[0] not in _default_existing)

# BEGIN PROOFREAD TRANSLATIONS
_proofread_updates = {('BlenderAIStudioPropTCTX', 'Stop When Intersecting'): '교차 시 중지',
 (None, 'Distribute'): '분산 배치',
 ('BlenderAIStudioPropTCTX', 'Document ID'): '문서 ID',
 (None, 'Each role keeps its own stable voice'): '각 역할의 고유한 목소리를 일관되게 유지',
 (None, 'Show state changes without decorative movement'): '장식적인 움직임 없이 상태 변경 표시',
 ('BlenderAIStudioPropTCTX', 'Electronic sprite'): '전자 요정',
 ('BlenderAIStudioPropTCTX', 'Snap Angle (Alt)'): '스냅 각도(Alt)',
 ('BlenderAIStudioPropTCTX', 'Soft plucked strings'): '현을 부드럽게 튕기는 소리',
 ('BlenderAIStudioSTUDIOTCTX', "Required when the selected model's prompt_required is true. Omit for prompt-free models such as TRIPO Multiview, which requires exactly one reference image."): '선택한 '
                                                                                                                                                                                                '모델의 '
                                                                                                                                                                                                'prompt_required가 '
                                                                                                                                                                                                'true이면 '
                                                                                                                                                                                                '필수입니다. '
                                                                                                                                                                                                '참조 '
                                                                                                                                                                                                '이미지가 '
                                                                                                                                                                                                '정확히 '
                                                                                                                                                                                                '한 '
                                                                                                                                                                                                '장 '
                                                                                                                                                                                                '필요한 '
                                                                                                                                                                                                'TRIPO '
                                                                                                                                                                                                'Multiview처럼 '
                                                                                                                                                                                                '프롬프트가 '
                                                                                                                                                                                                '필요 '
                                                                                                                                                                                                '없는 '
                                                                                                                                                                                                '모델에서는 '
                                                                                                                                                                                                '생략하세요.',
 (None, 'Source path for a custom welcome page image'): '사용자 지정 환영 페이지 이미지의 원본 파일 경로',
 ('BlenderAIStudioPropTCTX', 'Authorization'): '권한 부여',
 ('BlenderAIStudioSTUDIOTCTX', 'The local preview is ready.'): '로컬 미리보기가 준비되었습니다.',
 (None, 'Present a newly published version when Studio opens; otherwise only a header dot appears'): 'Studio를 '
                                                                                                     '열 때 새 '
                                                                                                     '버전 안내를 '
                                                                                                     '표시합니다. '
                                                                                                     '그 외에는 '
                                                                                                     '헤더에 알림 '
                                                                                                     '점만 '
                                                                                                     '표시합니다',
 ('BlenderAIStudioPropTCTX', 'Visual creation'): '시각적 창작',
 (None, 'Warm lower resonance'): '따뜻한 저음의 울림',
 (None, 'Request version information in the background after Blender starts; nothing is downloaded automatically'): 'Blender '
                                                                                                                    '시작 '
                                                                                                                    '후 '
                                                                                                                    '백그라운드에서 '
                                                                                                                    '버전 '
                                                                                                                    '정보를 '
                                                                                                                    '요청합니다. '
                                                                                                                    '자동으로 '
                                                                                                                    '다운로드하지 '
                                                                                                                    '않습니다',
 ('BlenderAIStudioPropTCTX', 'Show World Environment Panel'): '월드 환경 패널 표시',
 ('BlenderAIStudioPropTCTX', 'Update Add-on'): '애드온 업데이트',
 ('BlenderAIStudioSTUDIOTCTX', 'TRIPO H-series models only. Generate segmented editable parts; requires texture_type Disable and cannot be combined with quad or smart_low_poly.'): 'TRIPO '
                                                                                                                                                                                    'H '
                                                                                                                                                                                    '시리즈 '
                                                                                                                                                                                    '모델 '
                                                                                                                                                                                    '전용입니다. '
                                                                                                                                                                                    '분할된 '
                                                                                                                                                                                    '편집 '
                                                                                                                                                                                    '가능 '
                                                                                                                                                                                    '파트를 '
                                                                                                                                                                                    '생성합니다. '
                                                                                                                                                                                    'texture_type을 '
                                                                                                                                                                                    'Disable로 '
                                                                                                                                                                                    '설정해야 '
                                                                                                                                                                                    '하며 '
                                                                                                                                                                                    'quad '
                                                                                                                                                                                    '또는 '
                                                                                                                                                                                    'smart_low_poly와 '
                                                                                                                                                                                    '함께 '
                                                                                                                                                                                    '사용할 '
                                                                                                                                                                                    '수 '
                                                                                                                                                                                    '없습니다.',
 ('BlenderAIStudioPropTCTX', 'Welcome page image'): '환영 페이지 이미지',
 (None, 'Hear an ordinary line'): '일반 대사 듣기',
 (None, 'Choose the package sources used by Agent runtime downloads'): '에이전트 런타임 다운로드에 사용할 패키지 소스 선택',
 ('BlenderAIStudioSTUDIOTCTX', 'H'): 'H',
 (None, 'Use tablet pen pressure to drive density: pressure is mapped between Min and Max Density (the current pressure is shown at the brush)'): '태블릿 '
                                                                                                                                                  '펜의 '
                                                                                                                                                  '필압으로 '
                                                                                                                                                  '밀도를 '
                                                                                                                                                  '조절합니다. '
                                                                                                                                                  '필압은 '
                                                                                                                                                  '최소 '
                                                                                                                                                  '밀도와 '
                                                                                                                                                  '최대 '
                                                                                                                                                  '밀도 '
                                                                                                                                                  '사이의 '
                                                                                                                                                  '값에 '
                                                                                                                                                  '대응합니다(현재 '
                                                                                                                                                  '필압은 '
                                                                                                                                                  '브러시에 '
                                                                                                                                                  '표시)',
 (None, 'Show a success toast'): '성공 토스트 알림 표시',
 (None, 'Create linked instances (share mesh data)'): '연결된 인스턴스 생성(메시 데이터 공유)',
 ('BlenderAIStudioPropTCTX', 'Development / technical'): '개발 / 기술',
 ('BlenderAIStudioPropTCTX', 'Max Tool Rounds Per Turn'): '턴당 최대 도구 호출 라운드 수',
 ('BlenderAIStudioPropTCTX', 'Fantasy voices'): '판타지 목소리',
 ('BlenderAIStudioSTUDIOTCTX', 'Completed · Official chat usage 42 CP · 12 materials'): '완료 · 공식 대화 사용량 42 '
                                                                                        'CP · 재질 12개',
 (None, 'Optional display name for Agent loadout presets; leave blank to use the localized default Role'): '에이전트 '
                                                                                                           '구성 '
                                                                                                           '프리셋의 '
                                                                                                           '표시 '
                                                                                                           '이름(선택 '
                                                                                                           '사항). '
                                                                                                           '비워 '
                                                                                                           '두면 '
                                                                                                           '현재 '
                                                                                                           '언어로 '
                                                                                                           '번역된 '
                                                                                                           '기본 '
                                                                                                           '이름인 '
                                                                                                           "'역할'을 "
                                                                                                           '사용합니다',
 (None, 'Only place objects where the brush actually overlaps a surface. Samples that fall outside the surface are skipped, so a brush larger than the surface will not scatter objects beyond its edge'): '브러시가 '
                                                                                                                                                                                                           '실제로 '
                                                                                                                                                                                                           '표면과 '
                                                                                                                                                                                                           '겹치는 '
                                                                                                                                                                                                           '위치에만 '
                                                                                                                                                                                                           '오브젝트를 '
                                                                                                                                                                                                           '배치합니다. '
                                                                                                                                                                                                           '표면 '
                                                                                                                                                                                                           '밖에 '
                                                                                                                                                                                                           '있는 '
                                                                                                                                                                                                           '샘플은 '
                                                                                                                                                                                                           '건너뛰므로 '
                                                                                                                                                                                                           '브러시가 '
                                                                                                                                                                                                           '표면보다 '
                                                                                                                                                                                                           '커도 '
                                                                                                                                                                                                           '가장자리 '
                                                                                                                                                                                                           '밖에는 '
                                                                                                                                                                                                           '오브젝트가 '
                                                                                                                                                                                                           '배치되지 '
                                                                                                                                                                                                           '않습니다',
 ('BlenderAIStudioSTUDIOTCTX', 'Hide preview'): '미리보기 숨기기',
 (None, 'Adopt the generated model and retain the original'): '생성된 모델을 적용하고 원본 유지',
 ('BlenderAIStudioPropTCTX', 'Question'): '질문',
 (None, 'At least five seconds and a reading pause'): '최소 5초에 읽을 시간을 추가로 제공',
 ('BlenderAIStudioPropTCTX', 'Default Append Behavior'): '추가 메시지 기본 동작',
 ('BlenderAIStudioSTUDIOTCTX', 'Bounding-box offset'): '바운딩 박스 오프셋',
 (None, 'Hear a questioning line'): '질문하는 대사 듣기',
 (None, 'Use the basic mesh bounding box (faster)'): '기본 메시 바운딩 박스 사용(더 빠름)',
 ('BlenderAIStudioPropTCTX', 'All API Modes'): '모든 API 모드',
 ('BlenderAIStudioPropTCTX', 'Mask Image Index'): '마스크 이미지 인덱스',
 (None, 'Flip image horizontally on local X axis'): '로컬 X축을 기준으로 이미지 가로로 뒤집기',
 ('BlenderAIStudioOperatorTCTX', 'Display Name'): '표시 이름',
 ('BlenderAIStudioPropTCTX', 'Maximum Request Retries per Turn'): '라운드당 최대 요청 재시도 횟수',
 ('BlenderAIStudioSTUDIOTCTX', 'Current translation'): '현재 번역',
 ('BlenderAIStudioSTUDIOTCTX', '{count} affected assets'): '영향을 받는 에셋 {count}개',
 (None, 'Flip vertically'): '세로로 뒤집기',
 ('BlenderAIStudioPropTCTX', 'Sound Theme'): '사운드 테마',
 (None, 'Show the live theme editor panel in the InfHeartOS viewport'): 'InfHeartOS 뷰포트에 실시간 테마 편집기 패널 표시',
 ('BlenderAIStudioPropTCTX', 'Enable Message Webhook'): '메시지 웹훅 활성화',
 ('BlenderAIStudioPropTCTX', 'Overlap Spacing'): '겹침 방지 간격',
 (None, 'Show VFX Gallery panel in the 3D viewport'): '3D 뷰포트에 VFX 갤러리 패널 표시',
 ('BlenderAIStudioPropTCTX', 'Last arrangement'): '마지막 배치',
 ('BlenderAIStudioPropTCTX', 'Placement Gizmo: Handle All Events'): '배치 도구 기즈모로 모든 이벤트 처리',
 (None, 'Default built-in 3D generation model'): '기본 내장 3D 생성 모델',
 (None, 'Show navigation minimap gizmo in board mode'): '보드 모드에서 탐색용 미니맵 기즈모 표시',
 (None, 'Illustrated action cards'): '일러스트가 있는 액션 카드',
 (None, 'Zero uses the recommended panel width'): '0이면 권장 패널 너비 사용',
 (None, 'Local recommendations only; does not change roles, tools or permissions'): '로컬 추천만 제공하며 역할, 도구 또는 '
                                                                                    '권한은 변경하지 않음',
 ('BlenderAIStudioSTUDIOTCTX', 'Mossy Stone Wall · Material Variations'): '이끼 낀 돌벽 · 재질 변형',
 (None, 'HTTP or HTTPS proxy URL, for example http://127.0.0.1:7890'): 'HTTP 또는 HTTPS 프록시 URL(예: '
                                                                       'http://127.0.0.1:7890)',
 ('BlenderAIStudioSTUDIOTCTX', 'Preview'): '미리보기',
 (None, 'Choose the default Agent permission policy'): '에이전트의 기본 권한 정책 선택',
 (None, 'Approve matching requests in the current Agent session'): '현재 에이전트 세션에서 조건에 맞는 요청 승인',
 (None, 'Remove content after the playhead'): '재생 헤드 뒤의 콘텐츠 제거',
 ('BlenderAIStudioSTUDIOTCTX', 'Auto-approval may upload reference images'): '자동 승인 시 참조 이미지가 업로드될 수 있음',
 (None, 'Source path for a custom welcome page video'): '사용자 지정 환영 페이지 동영상의 원본 파일 경로',
 ('BlenderAIStudioPropTCTX', 'Status bar'): '상태 표시줄',
 ('BlenderAIStudioPropTCTX', 'Supports Vision'): '비전 입력 지원',
 (None, 'Some users may have trouble generating images with system prompts enabled.\nDisabling system prompts may improve the success rate.\nReRender and Smart Fix will be unavailable in image editing when system prompts are disabled.\n\nYou will also need to specify reference images manually.\nFor example: Move the person from image 1 into image 2.\nIn edit mode, images are ordered as follows: the main image (current image), the mask image (if any), then the reference images.'): '시스템 '
                                                                                                                                                                                                                                                                                                '프롬프트가 '
                                                                                                                                                                                                                                                                                                '활성화되어 '
                                                                                                                                                                                                                                                                                                '있으면 '
                                                                                                                                                                                                                                                                                                '일부 '
                                                                                                                                                                                                                                                                                                '사용자는 '
                                                                                                                                                                                                                                                                                                '이미지 '
                                                                                                                                                                                                                                                                                                '생성에 '
                                                                                                                                                                                                                                                                                                '실패할 '
                                                                                                                                                                                                                                                                                                '수 '
                                                                                                                                                                                                                                                                                                '있습니다\n'
                                                                                                                                                                                                                                                                                                '시스템 '
                                                                                                                                                                                                                                                                                                '프롬프트를 '
                                                                                                                                                                                                                                                                                                '비활성화하면 '
                                                                                                                                                                                                                                                                                                '생성 '
                                                                                                                                                                                                                                                                                                '성공률을 '
                                                                                                                                                                                                                                                                                                '높일 '
                                                                                                                                                                                                                                                                                                '수 '
                                                                                                                                                                                                                                                                                                '있습니다\n'
                                                                                                                                                                                                                                                                                                '시스템 '
                                                                                                                                                                                                                                                                                                '프롬프트를 '
                                                                                                                                                                                                                                                                                                '비활성화하면 '
                                                                                                                                                                                                                                                                                                '이미지 '
                                                                                                                                                                                                                                                                                                '편집의 '
                                                                                                                                                                                                                                                                                                '다시 '
                                                                                                                                                                                                                                                                                                '렌더링 '
                                                                                                                                                                                                                                                                                                '및 '
                                                                                                                                                                                                                                                                                                '스마트 '
                                                                                                                                                                                                                                                                                                '수정을 '
                                                                                                                                                                                                                                                                                                '사용할 '
                                                                                                                                                                                                                                                                                                '수 '
                                                                                                                                                                                                                                                                                                '없습니다\n'
                                                                                                                                                                                                                                                                                                '\n'
                                                                                                                                                                                                                                                                                                '참조 '
                                                                                                                                                                                                                                                                                                '이미지도 '
                                                                                                                                                                                                                                                                                                '사용자가 '
                                                                                                                                                                                                                                                                                                '직접 '
                                                                                                                                                                                                                                                                                                '지정해야 '
                                                                                                                                                                                                                                                                                                '합니다\n'
                                                                                                                                                                                                                                                                                                '예: '
                                                                                                                                                                                                                                                                                                '이미지 '
                                                                                                                                                                                                                                                                                                '1의 '
                                                                                                                                                                                                                                                                                                '인물을 '
                                                                                                                                                                                                                                                                                                '이미지 '
                                                                                                                                                                                                                                                                                                '2로 '
                                                                                                                                                                                                                                                                                                '옮기기\n'
                                                                                                                                                                                                                                                                                                '편집 '
                                                                                                                                                                                                                                                                                                '모드에서 '
                                                                                                                                                                                                                                                                                                '이미지 '
                                                                                                                                                                                                                                                                                                '순서는 '
                                                                                                                                                                                                                                                                                                '메인 '
                                                                                                                                                                                                                                                                                                '이미지(현재 '
                                                                                                                                                                                                                                                                                                '이미지), '
                                                                                                                                                                                                                                                                                                '마스크 '
                                                                                                                                                                                                                                                                                                '이미지(있는 '
                                                                                                                                                                                                                                                                                                '경우), '
                                                                                                                                                                                                                                                                                                '참조 '
                                                                                                                                                                                                                                                                                                '이미지 '
                                                                                                                                                                                                                                                                                                '순입니다',
 (None, 'Bypass the model list loading screen and show the generation interface for UI debugging'): 'UI 디버깅을 '
                                                                                                    '위해 모델 '
                                                                                                    '목록 로딩 '
                                                                                                    '화면을 '
                                                                                                    '건너뛰고 생성 '
                                                                                                    '인터페이스 '
                                                                                                    '표시',
 ('BlenderAIStudioSTUDIOTCTX', "List models exposed by InfHeartOS's built-in image, video, and 3D model modules, including supported parameters, input modes, and prompt_required. This is a catalog query; use get_infheartos_capabilities for login, service, and quota availability before claiming a module is unavailable."): 'InfHeartOS의 '
                                                                                                                                                                                                                                                                                                                                   '내장 '
                                                                                                                                                                                                                                                                                                                                   '이미지, '
                                                                                                                                                                                                                                                                                                                                   '동영상 '
                                                                                                                                                                                                                                                                                                                                   '및 '
                                                                                                                                                                                                                                                                                                                                   '3D '
                                                                                                                                                                                                                                                                                                                                   '모델 '
                                                                                                                                                                                                                                                                                                                                   '모듈에서 '
                                                                                                                                                                                                                                                                                                                                   '제공하는 '
                                                                                                                                                                                                                                                                                                                                   '모델 '
                                                                                                                                                                                                                                                                                                                                   '목록을 '
                                                                                                                                                                                                                                                                                                                                   '지원 '
                                                                                                                                                                                                                                                                                                                                   '매개변수, '
                                                                                                                                                                                                                                                                                                                                   '입력 '
                                                                                                                                                                                                                                                                                                                                   '모드 '
                                                                                                                                                                                                                                                                                                                                   '및 '
                                                                                                                                                                                                                                                                                                                                   'prompt_required와 '
                                                                                                                                                                                                                                                                                                                                   '함께 '
                                                                                                                                                                                                                                                                                                                                   '조회합니다. '
                                                                                                                                                                                                                                                                                                                                   '이 '
                                                                                                                                                                                                                                                                                                                                   '기능은 '
                                                                                                                                                                                                                                                                                                                                   '카탈로그 '
                                                                                                                                                                                                                                                                                                                                   '조회용입니다. '
                                                                                                                                                                                                                                                                                                                                   '모듈을 '
                                                                                                                                                                                                                                                                                                                                   '사용할 '
                                                                                                                                                                                                                                                                                                                                   '수 '
                                                                                                                                                                                                                                                                                                                                   '없다고 '
                                                                                                                                                                                                                                                                                                                                   '판단하기 '
                                                                                                                                                                                                                                                                                                                                   '전에 '
                                                                                                                                                                                                                                                                                                                                   'get_infheartos_capabilities로 '
                                                                                                                                                                                                                                                                                                                                   '로그인 '
                                                                                                                                                                                                                                                                                                                                   '상태, '
                                                                                                                                                                                                                                                                                                                                   '서비스 '
                                                                                                                                                                                                                                                                                                                                   '및 '
                                                                                                                                                                                                                                                                                                                                   '사용 '
                                                                                                                                                                                                                                                                                                                                   '할당량을 '
                                                                                                                                                                                                                                                                                                                                   '확인하세요.',
 (None, 'HTTPS endpoint of the messaging service webhook'): '메시징 서비스 웹훅의 HTTPS 엔드포인트',
 ('BlenderAIStudioPropTCTX', 'Erase Color'): '지우기 색상',
 (None, 'Align to 3D cursor'): '3D 커서에 정렬',
 (None, 'Concise, factual live commentary'): '간결하고 사실에 기반한 실시간 해설',
 (None, 'Density at the firmest pressure'): '최대 필압에서의 밀도',
 ('BlenderAIStudioPropTCTX', 'Generate Virtual Asset Test Artifacts'): '가상 에셋 테스트 산출물 생성',
 ('BlenderAIStudioPropTCTX', 'Preview page'): '미리보기 페이지',
 ('BlenderAIStudioPropTCTX', 'Page Type'): '페이지 유형',
 (None, 'Move to next upper layer on world Y'): '월드 Y축을 따라 바로 위 레이어로 이동',
 (None, 'Choose when InfHeartOS offers actionable next-step suggestions'): 'InfHeartOS가 실행 가능한 다음 단계를 제안할 시점 '
                                                                           '선택',
 ('BlenderAIStudioPropTCTX', 'Pressure Radius'): '필압에 따른 반경',
 ('BlenderAIStudioSTUDIOTCTX', "Copy this task's prompt to the clipboard"): '이 작업의 프롬프트를 클립보드에 복사',
 ('BlenderAIStudioPropTCTX', 'Include prompts'): '프롬프트 포함',
 ('BlenderAIStudioPropTCTX', 'Document Workspace'): '문서 작업 공간',
 (None, 'Save a matching permission rule for future sessions'): '향후 세션에 사용할 일치 조건의 권한 규칙 저장',
 (None, 'The release presentation is not shown again for this version'): '이 버전의 새 버전 안내를 다시 표시하지 않습니다',
 (None, 'Use a local video and its generated static thumbnail'): '로컬 동영상과 해당 동영상에서 생성한 정적 썸네일 사용',
 ('BlenderAIStudioPropTCTX', '3D Model Source'): '3D 모델 소스',
 ('BlenderAIStudioSTUDIOTCTX', 'Placement snapping Z offset.'): '배치 스냅의 Z 오프셋입니다.',
 ('BlenderAIStudioPropTCTX', 'Ground'): '지면',
 ('BlenderAIStudioPropTCTX', 'Milestone'): '마일스톤',
 ('BlenderAIStudioSTUDIOTCTX', ' (of which {count} were converted to screenshots)'): ' (그중{count}개는 스크린샷으로 변환)',
 ('BlenderAIStudioPropTCTX', 'Z Offset Step (General)'): 'Z 오프셋 간격(일반)',
 ('BlenderAIStudioPropTCTX', 'none'): '없음',
 ('BlenderAIStudioSTUDIOTCTX', 'Erase color'): '지우기 색상',
 ('BlenderAIStudioPropTCTX', 'Use Raycast Rotation for Image Planes'): '이미지 평면에 레이캐스트 회전 사용',
 ('BlenderAIStudioPropTCTX', 'Toast Type'): '토스트 알림 유형',
 ('BlenderAIStudioPropTCTX', 'Vertical'): '세로',
 (None, 'Use tablet pen pressure to drive brush radius between Min and Max Radius (shown live at the brush)'): '태블릿 '
                                                                                                               '펜의 '
                                                                                                               '필압으로 '
                                                                                                               '브러시 '
                                                                                                               '반경을 '
                                                                                                               '최소 '
                                                                                                               '반경과 '
                                                                                                               '최대 '
                                                                                                               '반경 '
                                                                                                               '사이에서 '
                                                                                                               '조절(브러시에 '
                                                                                                               '실시간 '
                                                                                                               '표시)',
 ('BlenderAIStudioSTUDIOTCTX', 'Listen to this character voice'): '이 캐릭터 목소리 듣기',
 ('BlenderAIStudioPropTCTX', 'Pressure Density'): '필압에 따른 밀도',
 ('BlenderAIStudioSTUDIOTCTX', 'Reference to Agent'): '에이전트에 참조로 전달',
 ('BlenderAIStudioPropTCTX', 'Variable Gizmo Opacity'): '기즈모 투명도 변화',
 ('BlenderAIStudioPropTCTX', 'Experimental Features'): '실험적 기능',
 ('BlenderAIStudioPropTCTX', 'Scene Objects'): '장면 오브젝트',
 ('BlenderAIStudioPropTCTX', 'Include recent generation history'): '최근 생성 기록 포함',
 (None, 'Show activity changes immediately without movement or continuous effects'): '움직임이나 연속 효과 없이 활동 변경 '
                                                                                     '사항을 즉시 표시',
 ('BlenderAIStudioPropTCTX', 'Stacking'): '쌓기',
 (None, 'Video position in seconds used when generating the static thumbnail'): '정적 썸네일을 생성할 동영상 시점(초)',
 ('BlenderAIStudioPropTCTX', 'Generation History Source'): '생성 기록 소스',
 ('BlenderAIStudioPropTCTX', 'All Vision Modes'): '모든 비전 모드',
 (None, 'Randomize the density per stamp between Density and Max Density'): '스탬프마다 밀도를 밀도와 최대 밀도 사이에서 무작위 설정',
 (None, 'Randomize the brush radius per stamp between Radius and Max Radius'): '스탬프마다 브러시 반경을 반경과 최대 반경 사이에서 '
                                                                               '무작위 설정',
 ('BlenderAIStudioPropTCTX', 'Keep Prompt, References, and Parameters When Switching Models'): '모델 변경 시 '
                                                                                               '프롬프트, 참조 및 '
                                                                                               '매개변수 유지',
 ('BlenderAIStudioSTUDIOTCTX', 'Close Without Saving'): '저장하지 않고 닫기',
 ('BlenderAIStudioPropTCTX', 'Lively'): '생동감 있게',
 (None, 'Multiplier on the combined bounding radius'): '결합된 경계 반경에 적용할 배수',
 (None, 'Complete supported effects with bounded resources'): '리소스 사용량을 제한하면서 지원되는 효과를 모두 구현',
 ('BlenderAIStudioPropTCTX', 'Generation History State'): '생성 기록 상태',
 ('BlenderAIStudioPropTCTX', 'Brush Color'): '브러시 색상',
 (None, 'Keep the result until you close it'): '직접 닫을 때까지 결과 표시 유지',
 (None, 'Target number of instances per square unit of brush area. The tool keeps trying placements to reach this density, so a large Min Distance no longer starves the result'): '브러시 '
                                                                                                                                                                                   '영역의 '
                                                                                                                                                                                   '단위 '
                                                                                                                                                                                   '면적당 '
                                                                                                                                                                                   '목표 '
                                                                                                                                                                                   '인스턴스 '
                                                                                                                                                                                   '수입니다. '
                                                                                                                                                                                   '이 '
                                                                                                                                                                                   '밀도에 '
                                                                                                                                                                                   '도달하도록 '
                                                                                                                                                                                   '계속 '
                                                                                                                                                                                   '배치를 '
                                                                                                                                                                                   '시도하므로 '
                                                                                                                                                                                   '최소 '
                                                                                                                                                                                   '거리를 '
                                                                                                                                                                                   '크게 '
                                                                                                                                                                                   '설정해도 '
                                                                                                                                                                                   '배치 '
                                                                                                                                                                                   '결과가 '
                                                                                                                                                                                   '지나치게 '
                                                                                                                                                                                   '적어지지 '
                                                                                                                                                                                   '않습니다',
 ('BlenderAIStudioPropTCTX', 'Show Layer Tools'): '레이어 도구 표시',
 ('BlenderAIStudioSTUDIOTCTX', 'Open this image in the image editor'): '이미지 편집기에서 이 이미지 열기',
 (None, 'Voice at key moments and spaced action changes'): '주요 순간과 일정 간격을 둔 작업 변경 시 음성 재생',
 (None, 'Balanced character resonance'): '균형 잡힌 캐릭터 음성 울림',
 (None, 'Run the source-checkout Blender test suite and save prompts and references under tests/artifacts'): '소스 '
                                                                                                             '체크아웃의 '
                                                                                                             'Blender '
                                                                                                             '테스트 '
                                                                                                             '모음을 '
                                                                                                             '실행하고 '
                                                                                                             '프롬프트와 '
                                                                                                             '참조를 '
                                                                                                             'tests/artifacts에 '
                                                                                                             '저장',
 (None, 'Keep Object Rotation'): '오브젝트 회전 유지',
 (None, 'Use a highlight and a brief spark effect'): '강조 표시와 짧은 스파크 효과 사용',
 ('BlenderAIStudioPropTCTX', 'Generation History Window Layout'): '생성 기록 창 레이아웃',
 ('BlenderAIStudioSTUDIOTCTX', 'Debug Native Image Editor'): '네이티브 이미지 편집기 디버그',
 ('BlenderAIStudioSTUDIOTCTX', '· '): '· ',
 ('BlenderAIStudioPropTCTX', 'Preferred left panel width'): '선호하는 왼쪽 패널 너비',
 ('BlenderAIStudioPropTCTX', 'Short phrases'): '짧은 구절',
 (None, 'Default model for image-to-prompt, text editing in images, and other visual features'): '프롬프트 추출, 이미지 텍스트 편집 및 기타 비전 '
                                                                              '기능에 사용할 기본 모델',
 ('BlenderAIStudioPropTCTX', 'Base'): '기본',
 ('ThemeCollection', 'No scenes yet'): '아직 장면이 없습니다',
 (None, 'Extra-large text and controls'): '매우 큰 글자와 컨트롤',
 (None, 'Base width in pixels for video hover playback preview'): '마우스를 올렸을 때 표시되는 동영상 재생 미리보기의 기본 너비(픽셀)',
 ('BlenderAIStudioSTUDIOTCTX', 'Show linked preview'): '연동 미리보기 표시',
 ('BlenderAIStudioPropTCTX', 'Studio surfaces'): 'Studio UI 영역',
 ('BlenderAIStudioPropTCTX', 'Commentary position'): '해설 위치',
 (None, 'Show a character commentary bubble that collapses automatically when playback ends'): '캐릭터 해설 말풍선을 표시하고 재생이 끝나면 자동으로 접기',
 (None, 'We retain a copy of the generated image in the cloud to prevent file loss.'): '이미지 파일 유실을 '
                                                                                                 '방지하기 위해 '
                                                                                                 '생성된 이미지의 '
                                                                                                 '사본을 클라우드에 '
                                                                                                 '보관합니다',
 (None, 'Check this box and we will collect your plugin version, Blender version, and hardware information'): '이 '
                                                                                                              '확인란을 '
                                                                                                              '선택하면 '
                                                                                                              '플러그인 '
                                                                                                              '버전, '
                                                                                                              'Blender '
                                                                                                              '버전 '
                                                                                                              '및 '
                                                                                                              '하드웨어 '
                                                                                                              '정보가 '
                                                                                                              '수집됩니다',
 ('BlenderAIStudioPropTCTX', 'Sound Volume'): '음량',
 (None, 'Avoid moving during quick selections; increase if needed'): '빠르게 선택할 때 이동하지 않도록 합니다. 필요에 따라 값을 늘리세요',
 ('BlenderAIStudioSTUDIOTCTX', 'Edit Layer Pixels'): '레이어 픽셀 편집',
 (None, 'Randomize each axis independently for non-uniform (stretched) scaling. When off, scaling is uniform across all axes'): '각 '
                                                                                                                                '축의 '
                                                                                                                                '크기를 '
                                                                                                                                '독립적으로 '
                                                                                                                                '무작위 '
                                                                                                                                '조절하여 '
                                                                                                                                '비균등하게 '
                                                                                                                                '늘립니다. '
                                                                                                                                '끄면 '
                                                                                                                                '모든 '
                                                                                                                                '축에 '
                                                                                                                                '동일한 '
                                                                                                                                '배율이 '
                                                                                                                                '적용됩니다',
 ('BlenderAIStudioSTUDIOTCTX', 'Experience %.1f  Reliability %.0f%%  Status %s'): '경험치 %.1f  신뢰도 %.0f%%  상태 '
                                                                                  '%s',
 (None, 'Emphasize real turning points and completed work'): '실제 전환점과 완료된 작업 강조',
 ('BlenderAIStudioPropTCTX', 'Avoid Overlap'): '겹침 방지',
 ('BlenderAIStudioPropTCTX', 'Bottom'): '아래쪽',
 (None, 'Ultra'): '울트라',
 (None, 'Allow generation rules with usage limits to upload local reference images'): '사용 한도가 설정된 생성 규칙의 로컬 참조 이미지 '
                                                                             '업로드 허용',
 (None, 'Show a warning toast'): '경고 토스트 알림 표시',
 ('BlenderAIStudioSTUDIOTCTX', 'Use this video as a reference in video generation'): '이 동영상을 동영상 생성의 참조로 사용',
 ('BlenderAIStudioOperatorTCTX', 'Model ID'): '모델 ID',
 ('BlenderAIStudioPropTCTX', 'Icon Scale'): '아이콘 배율',
 ('BlenderAIStudioSTUDIOTCTX', 'Bounding-box color'): '바운딩 박스 색상',
 ('BlenderAIStudioPropTCTX', 'As resource group'): '리소스 그룹으로',
 ('BlenderAIStudioPropTCTX', 'Wooden xylophone'): '목제 실로폰',
 ('BlenderAIStudioPropTCTX', 'Random Height'): '무작위 높이',
 ('BlenderAIStudioSTUDIOTCTX', 'Corner smoothing'): '모서리 스무딩',
 ('BlenderAIStudioSTUDIOTCTX', 'Verified experience: %.1f'): '검증된 경험치: %.1f',
 ('BlenderAIStudioPropTCTX', 'Commentary'): '해설',
 ('BlenderAIStudioSTUDIOTCTX', 'Show the in-viewport theme and component gallery.'): '뷰포트 안에 테마 및 구성 요소 갤러리를 '
                                                                                     '표시합니다.',
 (None, 'Silent commentary'): '음성 없는 해설',
 ('BlenderAIStudioPropTCTX', 'Column'): '열',
 (None, 'Choose which Studio-drawn surfaces use continuous corners'): '연속 곡선 모서리를 적용할 Studio 렌더링 UI 영역 선택',
 (None, 'Move to top layer among draw-image layers'): '드로잉 이미지 레이어 중 맨 위 레이어로 이동',
 ('BlenderAIStudioPropTCTX', '3D / game creation'): '3D / 게임 제작',
 ('BlenderAIStudioPropTCTX', 'Corner Smoothing Scope'): '모서리 스무딩 적용 범위',
 (None, 'Model used to optimize prompts; editable even when the upstream has no /models endpoint'): '프롬프트 '
                                                                                                    '최적화에 '
                                                                                                    '사용할 모델. '
                                                                                                    '제공업체가 '
                                                                                                    '/models '
                                                                                                    '엔드포인트를 '
                                                                                                    '지원하지 '
                                                                                                    '않아도 편집 '
                                                                                                    '가능',
 ('BlenderAIStudioSTUDIOTCTX', 'Generate a 3D model from this image with the default model'): '기본 모델을 사용하여 이 '
                                                                                              '이미지로 3D 모델 생성',
 ('BlenderAIStudioSTUDIOTCTX', 'Open the folder that contains this output'): '이 출력 파일이 있는 폴더 열기',
 ('BlenderAIStudioPropTCTX', 'Random Density'): '무작위 밀도',
 (None, 'Randomize the normal height between Height and Max Height'): '노멀 방향의 높이를 높이와 최대 높이 사이에서 무작위 설정',
 ('BlenderAIStudioPropTCTX', 'Generation History Type'): '생성 기록 유형',
 ('BlenderAIStudioPropTCTX', 'Welcome page thumbnail time'): '환영 페이지 썸네일 시점',
 ('BlenderAIStudioPropTCTX', 'Lock Movement on This Axis'): '이 축을 따라 이동 잠금',
 ('BlenderAIStudioSTUDIOTCTX', 'Board entry points'): '보드 진입점',
 ('BlenderAIStudioSTUDIOTCTX', 'Attachment URI from the user message or a previous generation result, or an absolute/user-home-relative local image path.'): '사용자 '
                                                                                                                                                             '메시지나 '
                                                                                                                                                             '이전 '
                                                                                                                                                             '생성 '
                                                                                                                                                             '결과의 '
                                                                                                                                                             '첨부 '
                                                                                                                                                             '파일 '
                                                                                                                                                             'URI, '
                                                                                                                                                             '또는 '
                                                                                                                                                             '로컬 '
                                                                                                                                                             '이미지의 '
                                                                                                                                                             '절대 '
                                                                                                                                                             '경로나 '
                                                                                                                                                             '사용자 '
                                                                                                                                                             '홈 '
                                                                                                                                                             '디렉터리 '
                                                                                                                                                             '기준 '
                                                                                                                                                             '상대 '
                                                                                                                                                             '경로입니다.',
 ('BlenderAIStudioPropTCTX', 'Both Directions'): '양방향',
 ('BlenderAIStudioSTUDIOTCTX', 'Refresh reference'): '참조 새로고침',
 ('BlenderAIStudioPropTCTX', 'Random Scale'): '무작위 크기 조절',
 ('BlenderAIStudioSTUDIOTCTX', 'Copy the generated text to the clipboard'): '생성된 텍스트를 클립보드에 복사',
 ('BlenderAIStudioOperatorTCTX', 'Provider Name'): '제공업체 이름',
 ('BlenderAIStudioPropTCTX', 'Upgrade'): '업그레이드',
 ('BlenderAIStudioPropTCTX', '12 seconds'): '12초',
 ('BlenderAIStudioSTUDIOTCTX', 'Set the resolution together with the aspect ratio. Higher resolutions require more generation time and resources.'): '가로 '
                                                                                                                                                                                   '세로 '
                                                                                                                                                                                   '비율에 '
                                                                                                                                                                                   '맞춰 '
                                                                                                                                                                                   '해상도를 '
                                                                                                                                                                                   '설정합니다. '
                                                                                                                                                                                   '해상도가 '
                                                                                                                                                                                   '높을수록 '
                                                                                                                                                                                   '생성에 '
                                                                                                                                                                                   '더 '
                                                                                                                                                                                   '많은 '
                                                                                                                                                                                   '시간과 '
                                                                                                                                                                                   '리소스가 '
                                                                                                                                                                                   '필요합니다.',
 (None, 'Brush radius at the firmest pressure'): '최대 필압에서의 브러시 반경',
 ('BlenderAIStudioSTUDIOTCTX', 'Reduced motion is respected. This preview stays still.'): '움직임 줄이기 설정에 따라 이 '
                                                                                          '미리보기는 움직이지 않습니다.',
 ('BlenderAIStudioPropTCTX', 'Reduce interface motion'): '인터페이스 움직임 줄이기',
 (None, "Preserve the theme's original corner design"): '테마의 원래 모서리 디자인 유지',
 ('BlenderAIStudioPropTCTX', 'Check Details'): '검사 세부 정보',
 (None, 'Choose the artwork shown on the welcome page'): '환영 페이지에 표시할 아트워크 선택',
 (None, 'Show the InfHeartOS component style gallery in the viewport'): '뷰포트에 InfHeartOS 구성 요소 스타일 갤러리 표시',
 ('BlenderAIStudioSTUDIOTCTX', 'Component style gallery'): '구성 요소 스타일 갤러리',
 ('BlenderAIStudioSTUDIOTCTX', 'Keep a cloud copy of stable-mode images to prevent loss.'): '유실 방지를 위해 안정 모드 '
                                                                                            '이미지의 사본을 클라우드에 '
                                                                                            '보관합니다.',
 ('BlenderAIStudioPropTCTX', 'Custom'): '사용자 지정',
 ('BlenderAIStudioPropTCTX', 'Character voices'): '캐릭터 목소리',
 ('BlenderAIStudioSTUDIOTCTX', 'Gizmo scale'): '기즈모 배율',
 (None, 'Randomize rotation around the surface normal'): '표면 노멀을 중심으로 회전 각도 무작위 설정',
 ('BlenderAIStudioPropTCTX', 'Invert Axis'): '축 반전',
 ('BlenderAIStudioSTUDIOTCTX', 'The generation returned no image'): '생성 결과 이미지가 없습니다',
 ('BlenderAIStudioPropTCTX', 'Energetic'): '활기차게',
 ('BlenderAIStudioSTUDIOTCTX', 'Locate'): '위치 찾기',
 ('BlenderAIStudioSTUDIOTCTX', "Optional {view} view. Attachment URI or local image path. Supply only when this image's direction is established; do not infer direction from an output index."): '{view} '
                                                                                                                                                                                                  '뷰(선택 '
                                                                                                                                                                                                  '사항). '
                                                                                                                                                                                                  '첨부 '
                                                                                                                                                                                                  '파일 '
                                                                                                                                                                                                  'URI '
                                                                                                                                                                                                  '또는 '
                                                                                                                                                                                                  '로컬 '
                                                                                                                                                                                                  '이미지 '
                                                                                                                                                                                                  '경로입니다. '
                                                                                                                                                                                                  '이미지의 '
                                                                                                                                                                                                  '방향이 '
                                                                                                                                                                                                  '확인된 '
                                                                                                                                                                                                  '경우에만 '
                                                                                                                                                                                                  '제공하세요. '
                                                                                                                                                                                                  '출력 '
                                                                                                                                                                                                  '인덱스로 '
                                                                                                                                                                                                  '방향을 '
                                                                                                                                                                                                  '추정하지 '
                                                                                                                                                                                                  '마세요.',
 (None, 'Send this exact report to the displayed service'): '표시된 서비스에 이 보고서를 그대로 전송',
 ('BlenderAIStudioPropTCTX', 'Text Only'): '텍스트만',
 (None, 'Common controls plus connected Studio panels and slot surfaces'): '공통 컨트롤과 연결된 Studio 패널 및 슬롯 영역',
 (None, 'Create a Full Copy of the Active Object'): '활성 오브젝트의 완전한 사본 생성',
 ('BlenderAIStudioPropTCTX', 'Z'): 'Z',
 ('BlenderAIStudioPropTCTX', 'Enable Proxy'): '프록시 활성화',
 ('BlenderAIStudioPropTCTX', 'Random Radius'): '무작위 반경',
 ('BlenderAIStudioPropTCTX', 'High · Rich'): '높음 · 풍부한 효과',
 (None, 'Zero radius for rectangular controls and surfaces'): '직사각형 컨트롤 및 UI 영역의 모서리 반경을 0으로 설정',
 ('BlenderAIStudioPropTCTX', 'Settings Density'): '설정 표시 밀도',
 ('BlenderAIStudioSTUDIOTCTX', 'Save Parameters (Ctrl+S)'): '매개변수 저장 (Ctrl+S)',
 (None, 'Approve only this generation request'): '이 생성 요청만 승인',
 ('BlenderAIStudioPropTCTX', 'Action list'): '작업 목록',
 (None, 'Interval for adjustment mode'): '조정 모드의 간격',
 ('BlenderAIStudioSTUDIOTCTX', 'Aspect Ratio'): '종횡비',
 (None, 'Buttons, inputs, sliders, dropdowns, and shared cards'): '버튼, 입력 필드, 슬라이더, 드롭다운 및 공통 카드',
 ('BlenderAIStudioPropTCTX', 'Role Alias'): '역할 별칭',
 ('BlenderAIStudioSTUDIOTCTX', 'Proxy, privacy, and message delivery'): '프록시, 프라이버시 및 메시지 전달',
 ('BlenderAIStudioPropTCTX', 'Role voice bindings'): '캐릭터 음성 연결',
 ('BlenderAIStudioPropTCTX', 'Global Corner Radius'): '전체 모서리 반경',
 ('BlenderAIStudioPropTCTX', 'Generation History Preview Size'): '생성 기록 미리보기 크기',
 ('BlenderAIStudioSTUDIOTCTX', 'Edit Layer Mask'): '레이어 마스크 편집',
 ('BlenderAIStudioSTUDIOTCTX', 'Re-estimate the painted areas from image colors so their edges follow the subject.'): '가장자리가 '
                                                                                                                       '피사체를 '
                                                                                                                       '따르도록 '
                                                                                                                       '이미지 '
                                                                                                                       '색상을 '
                                                                                                                       '기준으로 '
                                                                                                                       '칠한 '
                                                                                                                       '영역을 '
                                                                                                                       '다시 '
                                                                                                                       '추정합니다.',
 ('BlenderAIStudioSTUDIOTCTX', 'Follow current Agent Mode model'): '현재 에이전트 모드 모델 사용',
 ('BlenderAIStudioSTUDIOTCTX', 'Delete focus'): '관심 지점 삭제',
 (None, 'Cursor'): '커서',
 ('BlenderAIStudioPropTCTX', 'Per-request credit cap (0 = unlimited)'): '요청당 크레딧 한도(0 = 무제한)',
 ('BlenderAIStudioPropTCTX', 'New'): '새로 만들기',
 ('BlenderAIStudioPropTCTX', 'Close manually'): '수동으로 닫기',
 ('BlenderAIStudioSTUDIOTCTX', 'Free, runs locally'): '무료, 로컬에서 실행',
 (None, 'Compact actions with the same capabilities'): '동일한 기능을 제공하는 간결한 작업 표시',
 ('BlenderAIStudioPropTCTX', 'Sort axis'): '정렬 축',
 (None, 'Friendly commentary with a sense of occasion'): '특별한 순간을 살리는 친근한 해설',
 ('BlenderAIStudioPropTCTX', 'xhigh'): '매우 높음',
 ('BlenderAIStudioSTUDIOTCTX', 'Choose whether continuous corners affect shared controls only or connected Studio-drawn surfaces too.'): '연속 '
                                                                                                                                         '곡선 '
                                                                                                                                         '모서리를 '
                                                                                                                                         '공통 '
                                                                                                                                         '컨트롤에만 '
                                                                                                                                         '적용할지, '
                                                                                                                                         '연결된 '
                                                                                                                                         'Studio '
                                                                                                                                         '렌더링 '
                                                                                                                                         'UI '
                                                                                                                                         '영역에도 '
                                                                                                                                         '적용할지 '
                                                                                                                                         '선택하세요.',
 (None, 'Voice only at the start, decisions, errors and completion'): '시작, 의사 결정, 오류 및 완료 시에만 음성 재생',
 ('BlenderAIStudioPropTCTX', 'Always show next step'): '항상 다음 단계 표시',
 (None, 'Decoration budget only; does not change generation quality or task timing'): '장식 효과의 리소스 한도만 조정하며, '
                                                                                      '생성 품질이나 작업 시간에는 영향을 '
                                                                                      '주지 않음',
 (None, 'At least twelve seconds and a reading pause'): '최소 12초에 읽을 시간을 추가로 제공',
 ('BlenderAIStudioSTUDIOTCTX', 'Brush width'): '브러시 너비',
 ('BlenderAIStudioPropTCTX', 'View Extraction Model'): '뷰 추출 모델',
 ('BlenderAIStudioSTUDIOTCTX', 'Open the output file with the system default app'): '시스템 기본 앱으로 출력 파일 열기',
 ('BlenderAIStudioSTUDIOTCTX', 'Non-manifold edges: {value}'): '비매니폴드 에지: {value}',
 ('BlenderAIStudioSTUDIOTCTX', 'Voice gain: {gain}%'): '음성 게인: {gain}%',
 ('BlenderAIStudioSTUDIOTCTX', 'Invert Layer Mask'): '레이어 마스크 반전',
 ('BlenderAIStudioPropTCTX', 'Limit to Surface'): '표면으로 제한',
 (None, 'Distance from the surface along its normal'): '표면의 노멀 방향으로 떨어진 거리',
 ('BlenderAIStudioSTUDIOTCTX', 'Auto-arrange'): '자동 정렬',
 ('BlenderAIStudioPropTCTX', '8 seconds'): '8초',
 ('BlenderAIStudioSTUDIOTCTX', 'Import undone'): '가져오기 실행을 취소했습니다',
 ('BlenderAIStudioPropTCTX', 'Reasoning Supported'): '추론 지원 여부',
 ('BlenderAIStudioSTUDIOTCTX', 'Open the image editor and split this image into tiles'): '이미지 편집기를 열고 이 이미지를 '
                                                                                         '타일로 분할',
 ('BlenderAIStudioSTUDIOTCTX', 'Gizmo color'): '기즈모 색상',
 (None, 'Revert'): '되돌리기',
 ('BlenderAIStudioSTUDIOTCTX', 'Duration in seconds. Valid bounds depend on the selected model; check the parameters returned by list_generation_models.'): '길이(초)입니다. '
                                                                                                                                                            '유효 '
                                                                                                                                                            '범위는 '
                                                                                                                                                            '선택한 '
                                                                                                                                                            '모델에 '
                                                                                                                                                            '따라 '
                                                                                                                                                            '달라집니다. '
                                                                                                                                                            'list_generation_models가 '
                                                                                                                                                            '반환하는 '
                                                                                                                                                            '매개변수를 '
                                                                                                                                                            '확인하세요.',
 ('BlenderAIStudioPropTCTX', 'Export locally'): '로컬로 내보내기',
 ('BlenderAIStudioSTUDIOTCTX', 'texture_type must be Disable, Default, or PBR'): 'texture_type은 Disable, '
                                                                                 'Default 또는 PBR이어야 합니다',
 ('BlenderAIStudioPropTCTX', 'Image Plane Rotation'): '이미지 평면 회전',
 ('BlenderAIStudioSTUDIOTCTX', 'Save smart collection'): '스마트 컬렉션 저장',
 ('BlenderAIStudioPropTCTX', 'Female voice'): '여성 목소리',
 ('BlenderAIStudioPropTCTX', 'X'): 'X',
 ('BlenderAIStudioSTUDIOTCTX', 'generate_parts requires texture_type to be Disable'): 'generate_parts를 사용하려면 '
                                                                                      'texture_type을 '
                                                                                      'Disable로 설정해야 합니다',
 ('BlenderAIStudioPropTCTX', 'Arrow Offset'): '화살표 오프셋',
 ('BlenderAIStudioPropTCTX', 'Show Scatter Tool Help'): '분산 배치 도구 도움말 표시',
 ('BlenderAIStudioSTUDIOTCTX', 'Default Agent permission policy.'): '에이전트의 기본 권한 정책입니다.',
 ('BlenderAIStudioPropTCTX', 'Object'): '오브젝트',
 ('BlenderAIStudioPropTCTX', 'Brush Width'): '브러시 너비',
 (None, 'A brief character voice at the start of each spoken line'): '각 대사 시작 부분에 짧게 나오는 캐릭터 음성',
 ('BlenderAIStudioSTUDIOTCTX', 'Optional signing secret, or bearer token for Generic JSON.'): '서명 비밀 키 또는 '
                                                                                              'Generic JSON용 '
                                                                                              'Bearer 토큰(선택 '
                                                                                              '사항)입니다.',
 ('BlenderAIStudioSTUDIOTCTX', 'Result opened as a new image'): '결과를 새 이미지로 열었습니다',
 ('BlenderAIStudioPropTCTX', 'Allow Once'): '이번만 허용',
 ('BlenderAIStudioSTUDIOTCTX', 'Preview: {subject}'): '미리보기: {subject}',
 (None, 'Optional signing secret, or bearer token for Generic JSON'): '서명 비밀 키 또는 Generic JSON용 Bearer 토큰(선택 '
                                                                      '사항)',
 ('BlenderAIStudioSTUDIOTCTX', 'Material Naming and Grouping'): '재질 이름 지정 및 그룹화',
 ('BlenderAIStudioPropTCTX', 'Built-in MCP Port'): '내장 MCP 포트',
 (None, 'Forward notifications to an external messaging service'): '알림을 외부 메시징 서비스로 전달',
 ('BlenderAIStudioSTUDIOTCTX', 'No requests in this session'): '현재 세션에서 요청한 내역이 없습니다',
 (None, 'Upper bound of the random brush radius'): '무작위 브러시 반경의 상한',
 ('BlenderAIStudioSTUDIOTCTX', 'TRIPO H-series models only. Generate a low-poly model with clean topology.'): 'TRIPO '
                                                                                                              'H '
                                                                                                              '시리즈 '
                                                                                                              '모델 '
                                                                                                              '전용입니다. '
                                                                                                              '깔끔한 '
                                                                                                              '토폴로지의 '
                                                                                                              '로우폴리 '
                                                                                                              '모델을 '
                                                                                                              '생성합니다.',
 ('BlenderAIStudioPropTCTX', 'Enable Sound Effects'): '효과음 활성화',
 ('BlenderAIStudioOperatorTCTX', 'Reasoning Support'): '추론 지원',
 ('BlenderAIStudioPropTCTX', 'I agree to send this report to the service above'): '이 보고서를 위 서비스로 전송하는 데 '
                                                                                  '동의합니다',
 ('BlenderAIStudioPropTCTX', 'Set Axis'): '축 설정',
 (None, 'Align scattered objects to the surface normal'): '분산 배치된 오브젝트를 표면 노멀에 정렬',
 ('BlenderAIStudioPropTCTX', 'Security Profile'): '보안 프로필',
 ('BlenderAIStudioPropTCTX', 'Snap Angle (General)'): '스냅 각도(일반)',
 ('BlenderAIStudioPropTCTX', 'Last layout'): '마지막 레이아웃',
 ('BlenderAIStudioPropTCTX', 'Preferred panel bottom margin'): '선호하는 패널 아래쪽 여백',
 (None, 'Separate illuminated modules for each level'): '개별적으로 빛나는 레벨 모듈',
 ('BlenderAIStudioSTUDIOTCTX', "Output resolution. Allowed values depend on the selected model (see list_generation_models); omit it to use the model's default."): '출력 '
                                                                                                                                                                    '해상도입니다. '
                                                                                                                                                                    '허용되는 '
                                                                                                                                                                    '값은 '
                                                                                                                                                                    '선택한 '
                                                                                                                                                                    '모델에 '
                                                                                                                                                                    '따라 '
                                                                                                                                                                    '달라집니다(list_generation_models '
                                                                                                                                                                    '참조). '
                                                                                                                                                                    '생략하면 '
                                                                                                                                                                    '모델의 '
                                                                                                                                                                    '기본값을 '
                                                                                                                                                                    '사용합니다.',
 ('BlenderAIStudioSTUDIOTCTX', 'Recognition engine, focuses, and discovery'): '인식 엔진, 관심 지점 및 탐색',
 (None, 'Maximum random tilt away from the normal (degrees)'): '노멀에서 무작위로 기울일 수 있는 최대 각도(도)',
 (None, 'Only provide suggestions after you explicitly request them'): '명시적으로 요청한 경우에만 제안 제공',
 ('BlenderAIStudioPropTCTX', 'Include detailed logs and console'): '상세 로그 및 콘솔 포함',
 ('BlenderAIStudioSTUDIOTCTX', 'Open a new video editor window with this video'): '이 동영상으로 새 동영상 편집기 창 열기',
 ('BlenderAIStudioSTUDIOTCTX', 'Resubmit this task with the same model and parameters'): '동일한 모델과 매개변수로 이 작업 '
                                                                                         '다시 제출',
 (None, 'Flip image vertically on local Z axis'): '로컬 Z축을 기준으로 이미지 세로로 뒤집기',
 (None, 'Mute interface, task and character feedback; intentional media playback has its own controls'): '인터페이스, '
                                                                                                         '작업 '
                                                                                                         '및 '
                                                                                                         '캐릭터 '
                                                                                                         '피드백을 '
                                                                                                         '음소거합니다. '
                                                                                                         '직접 '
                                                                                                         '재생하는 '
                                                                                                         '미디어는 '
                                                                                                         '별도로 '
                                                                                                         '제어합니다',
 (None, 'Minimum distance between scattered objects (0 = off)'): '분산 배치된 오브젝트 사이의 최소 거리(0 = 끄기)',
 ('BlenderAIStudioSTUDIOTCTX', 'Sound gain: {gain}%'): '사운드 게인: {gain}%',
 ('BlenderAIStudioSTUDIOTCTX', "TRIPO H-series models only. 'detailed' enables ultra geometry at extra cost."): 'TRIPO '
                                                                                                                'H '
                                                                                                                '시리즈 '
                                                                                                                '모델 '
                                                                                                                '전용입니다. '
                                                                                                                "'detailed'는 "
                                                                                                                '추가 '
                                                                                                                '비용으로 '
                                                                                                                '초고밀도 '
                                                                                                                '지오메트리를 '
                                                                                                                '활성화합니다.',
 ('BlenderAIStudioPropTCTX', 'Use Development UI'): '개발용 UI 사용',
 (None, 'Bottom Right'): '오른쪽 아래',
 ('BlenderAIStudioPropTCTX', 'Z Offset Step (Shift)'): 'Z 오프셋 간격(Shift)',
 ('BlenderAIStudioPropTCTX', 'Image Path'): '이미지 경로',
 ('BlenderAIStudioPropTCTX', 'Webhook Signing Secret / Token'): '웹훅 서명 비밀 키 / 토큰',
 ('BlenderAIStudioPropTCTX', 'Suggestion policy'): '제안 정책',
 (None, 'Relative probability of this object when scattering multiple sources'): '여러 원본을 분산 배치할 때 이 오브젝트가 '
                                                                                 '선택될 상대 확률',
 (None, 'Remove content before the playhead'): '재생 헤드 앞의 콘텐츠 제거',
 (None, 'Balanced spacing without reducing text size'): '글자 크기를 줄이지 않고 간격을 균형 있게 조정',
 (None, 'Choose the visual feedback shown after a real successful result'): '작업이 실제로 성공한 후 표시할 시각적 피드백 선택',
 (None, 'Readable text with a compact footprint'): '공간을 적게 차지하면서 읽기 쉬운 글자 표시',
 ('BlenderAIStudioPropTCTX', 'Document Revision'): '문서 리비전',
 ('BlenderAIStudioSTUDIOTCTX', "Model '{model_name}' does not generate {generation_type}"): "'{model_name}' "
                                                                                            '모델은 '
                                                                                            '{generation_type} '
                                                                                            '생성을 지원하지 않습니다',
 ('BlenderAIStudioPropTCTX', 'Y'): 'Y',
 (None, 'Always provide at least one safe next step after an assistant reply'): '어시스턴트가 답변한 후 항상 안전한 다음 단계를 '
                                                                                '하나 이상 제시',
 ('BlenderAIStudioSTUDIOTCTX', 'Control spacing'): '컨트롤 간격',
 (None, 'Maximum number of tool-calling rounds allowed in a single agent turn'): '에이전트의 단일 턴에서 허용할 최대 도구 호출 '
                                                                                 '라운드 수',
 ('BlenderAIStudioPropTCTX', 'Custom image'): '사용자 지정 이미지',
 ('BlenderAIStudioSTUDIOTCTX', "Restore this task's model and parameters to the generation panel for editing"): '편집할 '
                                                                                                                '수 '
                                                                                                                '있도록 '
                                                                                                                '이 '
                                                                                                                '작업의 '
                                                                                                                '모델과 '
                                                                                                                '매개변수를 '
                                                                                                                '생성 '
                                                                                                                '패널에 '
                                                                                                                '복원',
 ('BlenderAIStudioPropTCTX', 'No profession recommendation'): '직군 추천 없음',
 (None, 'Only scatter on surfaces flatter than the limit'): '경사각이 제한값보다 작은 표면에만 분산 배치',
 ('BlenderAIStudioSTUDIOTCTX', 'Local reference'): '로컬 참조',
 ('BlenderAIStudioPropTCTX', 'Quiet simplicity'): '차분하고 간결하게',
 ('BlenderAIStudioPropTCTX', 'Show Gizmo'): '기즈모 표시',
 ('BlenderAIStudioSTUDIOTCTX', 'Original name → New name'): '원래 이름 → 새 이름',
 (None, 'Sound effect volume'): '효과음 음량',
 ('BlenderAIStudioPropTCTX', 'Lively voice'): '생기 있는 목소리',
 ('BlenderAIStudioPropTCTX', 'Dev Environment'): '개발 환경',
 ('BlenderAIStudioSTUDIOTCTX', 'Disable Layer Mask'): '레이어 마스크 비활성화',
 ('BlenderAIStudioPropTCTX', 'Settings'): '설정',
 (None, 'Replace all models for this provider with the latest API models'): '이 제공업체의 모든 모델을 API에서 제공하는 최신 '
                                                                            '모델로 교체',
 (None, 'Gentle plucked phrases'): '현을 부드럽게 튕기는 선율',
 ('BlenderAIStudioPropTCTX', 'On request'): '요청 시',
 ('BlenderAIStudioPropTCTX', 'Asset Browser State'): '에셋 브라우저 상태',
 (None, 'Default built-in image generation model'): '기본 내장 이미지 생성 모델',
 ('BlenderAIStudioSTUDIOTCTX', 'Loading'): '불러오는 중',
 ('BlenderAIStudioSTUDIOTCTX', 'Creative transformation'): '크리에이티브 재구성',
 ('BlenderAIStudioSTUDIOTCTX', 'Save the path as an editable vector layer with fill and stroke'): '패스를 채우기와 '
                                                                                                  '선이 있는 편집 '
                                                                                                  '가능한 벡터 '
                                                                                                  '레이어로 '
                                                                                                  '저장합니다',
 (None, 'Continuous illuminated track'): '끊김 없이 빛나는 트랙',
 (None, 'Continuous rounded corners'): '연속 곡선 형태의 둥근 모서리',
 ('BlenderAIStudioPropTCTX', 'Horizontal Flip'): '가로로 뒤집기',
 (None, 'Align the object rotation to the surface normal at the hit point.'): '히트 지점의 노멀에 맞게 오브젝트 회전 설정',
 ('BlenderAIStudioSTUDIOTCTX', 'Recomputing edges…'): '가장자리 다시 계산 중…',
 ('BlenderAIStudioPropTCTX', 'Immersive'): '몰입형',
 (None, 'OpenAI-compatible upstream used by the prompt optimizer'): '프롬프트 최적화 도구에서 사용하는 OpenAI 호환 상위 서비스',
 ('BlenderAIStudioSTUDIOTCTX', 'Image not found and could not be copied. It may have been deleted or moved.'): '이미지를 찾을 수 없어 복사하지 못했습니다. 삭제되었거나 이동되었을 수 '
                                                                 '있습니다.',
 (None, 'No image texture found in materials'): '재질에서 이미지 텍스처를 찾을 수 없습니다',
 ('BlenderAIStudioSTUDIOTCTX', 'Send this image to video generation as the reference frame'): '이 이미지를 동영상 '
                                                                                              '생성용 참조 프레임으로 '
                                                                                              '전송',
 ('BlenderAIStudioPropTCTX', 'Follow theme'): '테마 설정 따르기',
 ('BlenderAIStudioSTUDIOTCTX', 'Save the original output file to a chosen location'): '선택한 위치에 원본 출력 파일 저장',
 ('BlenderAIStudioSTUDIOTCTX', 'Agent Mode execution · May incur fees'): '에이전트 모드 실행 · 요금이 발생할 수 있음',
 ('BlenderAIStudioSTUDIOTCTX', 'A local reference could not be prepared. Retry or remove it.'): '일부 로컬 참조를 준비하지 못했습니다. 다시 시도하거나 '
                                                                           '제거하세요',
 ('BlenderAIStudioPropTCTX', 'Pressure Min Radius'): '최소 필압 반경',
 ('BlenderAIStudioSTUDIOTCTX', 'Session grants: {count}'): '세션 권한 부여: {count}개',
 ('BlenderAIStudioPropTCTX', 'UI Theme'): 'UI 테마',
 ('BlenderAIStudioPropTCTX', 'Upload to service'): '서비스에 업로드',
 (None, 'Align to active object'): '활성 오브젝트에 정렬',
 (None, 'Synthetic syllables with a digital character'): '디지털 캐릭터 느낌의 합성 음절',
 (None, 'Minimal decoration'): '최소한의 장식 효과',
 ('BlenderAIStudioSTUDIOTCTX', 'Color grade this image with Colorista'): 'Colorista로 이 이미지의 색상 보정',
 ('BlenderAIStudioPropTCTX', 'All Reasoning Levels'): '모든 추론 수준',
 (None, 'Reveal the subtitle along with the character voice'): '캐릭터 음성에 맞춰 자막 표시',
 (None, "Use Blender's image loader to load images"): 'Blender의 이미지 로딩 기능으로 이미지 불러오기',
 ('BlenderAIStudioPropTCTX', 'Working preference'): '선호하는 작업 방식',
 ('BlenderAIStudioPropTCTX', 'Snap Angle (Shift)'): '스냅 각도(Shift)',
 (None, 'Prompt optimizer API key; it is never logged or stored in history'): '프롬프트 최적화 도구의 API 키. 로그나 기록에 '
                                                                              '저장되지 않습니다',
 ('BlenderAIStudioPropTCTX', 'Enable Built-in MCP Server'): '내장 MCP 서버 활성화',
 ('BlenderAIStudioPropTCTX', 'Instance'): '인스턴스',
 ('BlenderAIStudioPropTCTX', 'External Fallback'): '외부 대체 서비스',
 (None, 'Use tablet pen pressure to drive scale between Scale Min and Scale Max (the current pressure is shown at the brush)'): '태블릿 '
                                                                                                                                '펜의 '
                                                                                                                                '필압으로 '
                                                                                                                                '최소 '
                                                                                                                                '배율과 '
                                                                                                                                '최대 '
                                                                                                                                '배율 '
                                                                                                                                '사이에서 '
                                                                                                                                '크기를 '
                                                                                                                                '조절(현재 '
                                                                                                                                '필압은 '
                                                                                                                                '브러시에 '
                                                                                                                                '표시)',
 ('BlenderAIStudioPropTCTX', 'Key moments'): '주요 순간',
 (None, 'Agent permission defaults and audit history'): '에이전트 기본 권한 및 감사 기록',
 (None, 'Show an error toast'): '오류 토스트 알림 표시',
 (None, 'Open a conversation window whenever the agent dispatches a new subagent'): '에이전트가 새 하위 에이전트에 작업을 '
                                                                                    '위임할 때마다 대화 창 열기',
 (None, 'Maximum surface slope angle (degrees)'): '표면의 최대 경사각(도)',
 ('BlenderAIStudioPropTCTX', 'Show Theme Editor'): '테마 편집기 표시',
 ('BlenderAIStudioPropTCTX', 'Round'): '둥글게',
 ('BlenderAIStudioPropTCTX', 'Vision Model'): '비전 모델',
 ('BlenderAIStudioSTUDIOTCTX', 'Right-click to adjust control spacing'): '마우스 오른쪽 버튼으로 컨트롤 간격 조정',
 ('BlenderAIStudioPropTCTX', 'Open Subagent Windows Automatically'): '하위 에이전트 창 자동 열기',
 ('BlenderAIStudioPropTCTX', 'Image Plane HUD Font Size'): '이미지 평면 HUD 글자 크기',
 ('BlenderAIStudioSTUDIOTCTX', 'Maximum face count. Valid bounds depend on the selected model; check the parameters returned by list_generation_models.'): '최대 '
                                                                                                                                                           '면 '
                                                                                                                                                           '수입니다. '
                                                                                                                                                           '유효 '
                                                                                                                                                           '범위는 '
                                                                                                                                                           '선택한 '
                                                                                                                                                           '모델에 '
                                                                                                                                                           '따라 '
                                                                                                                                                           '달라집니다. '
                                                                                                                                                           'list_generation_models가 '
                                                                                                                                                           '반환하는 '
                                                                                                                                                           '매개변수를 '
                                                                                                                                                           '확인하세요.',
 ('BlenderAIStudioSTUDIOTCTX', 'Remove this task from the history list'): '기록 목록에서 이 작업 제거',
 ('BlenderAIStudioPropTCTX', 'Check Failed'): '검사 실패',
 ('BlenderAIStudioPropTCTX', 'View Extraction Channel'): '뷰 추출 채널',
 ('BlenderAIStudioSTUDIOTCTX', 'Place the model in the scene to sample its surface or material'): '모델을 장면에 '
                                                                                                  '배치하여 표면이나 '
                                                                                                  '재질을 '
                                                                                                  '샘플링하세요',
 ('BlenderAIStudioSTUDIOTCTX', 'Videos use three sampled frames; models use their cover image.'): '동영상에는 '
                                                                                                  '샘플링한 프레임 '
                                                                                                  '3개를 사용하고 '
                                                                                                  '모델에는 표지 '
                                                                                                  '이미지를 '
                                                                                                  '사용합니다.',
 ('BlenderAIStudioSTUDIOTCTX', 'This image has changes that are not saved to a project file.'): '이 이미지에 프로젝트 '
                                                                                                '파일로 저장하지 않은 '
                                                                                                '변경 사항이 '
                                                                                                '있습니다.',
 ('BlenderAIStudioSTUDIOTCTX', 'You can drag up to 256 usable assets at once. Select fewer assets to continue.'): '사용 가능한 에셋은 한 번에 최대 '
                                                                                     '256개까지 드래그할 수 있습니다. 선택 '
                                                                                     '범위를 줄이세요',
 (None, "Tripo site where your account is registered; sign-in, balance and generation use this region's servers"): '계정이 '
                                                                                                                 '등록된 '
                                                                                                                 'Tripo '
                                                                                                                 '사이트. '
                                                                                                                 '로그인, '
                                                                                                                 '잔액 '
                                                                                                                 '조회 '
                                                                                                                 '및 '
                                                                                                                 '생성에는 '
                                                                                                                 '해당 '
                                                                                                                 '지역의 '
                                                                                                                 '서버를 '
                                                                                                                 '사용합니다',
 ('BlenderAIStudioPropTCTX', 'Scatter Weight'): '분산 배치 가중치',
 ('BlenderAIStudioPropTCTX', 'Edit Mask Image'): '마스크 이미지 편집',
 ('BlenderAIStudioPropTCTX', 'Search Models'): '모델 검색',
 ('BlenderAIStudioSTUDIOTCTX', 'Image not found and could not be exported. It may have been deleted or moved.'): '이미지를 찾을 수 없어 내보내지 못했습니다. 삭제되었거나 이동되었을 수 '
                                                                   '있습니다.',
 ('BlenderAIStudioSTUDIOTCTX', 'Copy the image to the system clipboard'): '이미지를 시스템 클립보드에 복사',
 ('BlenderAIStudioOperatorTCTX', 'Pack Mode'): '밀집 배치 모드',
 (None, 'Show names on image, video, and model reference thumbnails'): '이미지, 동영상 및 모델 참조 썸네일에 이름 표시',
 ('BlenderAIStudioPropTCTX', 'Information efficiency'): '효율적인 정보 전달',
 (None, 'Allow automatic completion and waiting sounds'): '완료 및 대기 알림음 자동 재생 허용',
 ('BlenderAIStudioPropTCTX', 'Max Density'): '최대 밀도',
 ('BlenderAIStudioSTUDIOTCTX', "{parameter} is not supported by model '{model_name}'"): "'{model_name}' 모델은 "
                                                                                        '{parameter} 매개변수를 '
                                                                                        '지원하지 않습니다',
 ('BlenderAIStudioPropTCTX', 'Expand'): '펼치기',
 (None, 'Hear an excited completion line'): '신나는 완료 대사 듣기',
 ('BlenderAIStudioPropTCTX', 'Along the Up Axis'): '위쪽 축을 따라',
 ('BlenderAIStudioPropTCTX', 'Disable System Prompt'): '시스템 프롬프트 비활성화',
 (None, 'Show suggestions when the assistant identifies a meaningful next step'): '어시스턴트가 의미 있는 다음 단계를 파악하면 '
                                                                                  '제안 표시',
 ('BlenderAIStudioSTUDIOTCTX', 'Hero Center'): '히어로 센터',
 ('BlenderAIStudioSTUDIOTCTX', 'Only asset display names change; files and paths stay unchanged'): '에셋의 표시 '
                                                                                                   '이름만 변경하며 '
                                                                                                   '파일과 경로는 '
                                                                                                   '유지합니다',
 ('BlenderAIStudioSTUDIOTCTX', 'Plan mode: the agent researches and submits a plan for review before making changes'): '계획 '
                                                                                                                       '모드: '
                                                                                                                       '에이전트가 '
                                                                                                                       '변경 '
                                                                                                                       '전에 '
                                                                                                                       '조사하고 '
                                                                                                                       '검토할 '
                                                                                                                       '계획을 '
                                                                                                                       '제출합니다',
 (None, 'Align'): '정렬',
 ('BlenderAIStudioPropTCTX', 'Control spacing'): '컨트롤 간격',
 (None, 'At least eight seconds and a reading pause'): '최소 8초에 읽을 시간을 추가로 제공',
 (None, 'Show the floating layer and alignment tools in the 3D View'): '3D 뷰에 플로팅 레이어 도구 및 정렬 도구 표시',
 ('BlenderAIStudioPropTCTX', 'Welcome page video'): '환영 페이지 동영상',
 ('BlenderAIStudioSTUDIOTCTX', 'The Agent Mode attachment target changed'): '에이전트 모드 첨부 대상이 변경되었습니다',
 ('BlenderAIStudioPropTCTX', 'low'): '낮음',
 ('BlenderAIStudioPropTCTX', 'Visual design'): '시각 디자인',
 ('BlenderAIStudioPropTCTX', 'Transform Pro Gizmo: Handle All Events'): 'Transform Pro 기즈모로 모든 이벤트 처리',
 (None, 'Clear bright resonance'): '맑고 밝은 울림',
 ('BlenderAIStudioPropTCTX', 'Pressure Max Density'): '최대 필압 밀도',
 ('BlenderAIStudioSTUDIOTCTX', '{name} ({cost}/use)'): '{name} (회당 {cost})',
 ('BlenderAIStudioPropTCTX', 'Reasoning'): '추론',
 ('BlenderAIStudioPropTCTX', 'Line Art Prompt'): '선화 프롬프트',
 ('BlenderAIStudioSTUDIOTCTX', 'Refreshed: Tripo {credits} | Genesis {genesis_cp}'): '새로고침됨: Tripo {credits} '
                                                                                     '| Genesis {genesis_cp}',
 (None, 'Show real-time performance profiler overlay in the viewport'): '뷰포트에 실시간 성능 프로파일러 오버레이 표시',
 ('BlenderAIStudioSTUDIOTCTX', 'Recommended translation'): '권장 번역',
 ('BlenderAIStudioSTUDIOTCTX', 'Service busy'): '서비스가 혼잡합니다',
 ('BlenderAIStudioPropTCTX', 'Move Up'): '위로 이동',
 ('BlenderAIStudioPropTCTX', 'Maximum Scale'): '최대 배율',
 ('BlenderAIStudioPropTCTX', 'Move Event Count'): '이동 이벤트 수',
 (None, 'Brush radius at the lightest pressure'): '최소 필압에서의 브러시 반경',
 (None, "Use the object's visible bounding box (slower)"): '오브젝트의 시각적 바운딩 박스 사용(더 느림)',
 ('BlenderAIStudioSTUDIOTCTX', 'Delete Layer Mask'): '레이어 마스크 삭제',
 (None, 'Friendly name shown in the Agent model selector'): '에이전트 모델 선택기에 표시할 알아보기 쉬운 이름',
 ('BlenderAIStudioPropTCTX', 'Use Object Axis'): '오브젝트 축 사용',
 (None, 'Preview the aligned generated model'): '정렬된 생성 모델 미리보기',
 ('ThemeCollection', 'Brief'): '테마 요구 사항',
 ('BlenderAIStudioSTUDIOTCTX', 'Collision alert'): '충돌 경고',
 ('BlenderAIStudioPropTCTX', 'Instrument voices'): '악기 음색',
 ('BlenderAIStudioPropTCTX', '5 seconds'): '5초',
 (None, 'Select InfHeartOS panel theme'): 'InfHeartOS 패널 테마 선택',
 ('BlenderAIStudioPropTCTX', 'Show Component Style Gallery'): '구성 요소 스타일 갤러리 표시',
 ('BlenderAIStudioPropTCTX', 'Low · Light'): '낮음 · 가벼운 효과',
 (None, 'Show the retained original model'): '보존된 원본 모델 표시',
 ('BlenderAIStudioPropTCTX', 'Move Down'): '아래로 이동',
 (None, 'Use a short neon highlight'): '짧은 네온 강조 효과 사용',
 ('BlenderAIStudioPropTCTX', 'Preferred right panel width'): '선호하는 오른쪽 패널 너비',
 ('BlenderAIStudioSTUDIOTCTX', 'No heroes found'): '히어로를 찾을 수 없습니다',
 (None, 'Keep instances apart based on their bounding size'): '인스턴스의 경계 크기를 기준으로 간격 유지',
 ('BlenderAIStudioSTUDIOTCTX', 'Remove draft references and their mentions. Source assets and focuses are kept.'): '초안의 '
                                                                                                                   '참조와 '
                                                                                                                   '해당 '
                                                                                                                   '멘션을 '
                                                                                                                   '삭제합니다. '
                                                                                                                   '원본 '
                                                                                                                   '에셋과 '
                                                                                                                   '관심 '
                                                                                                                   '지점은 '
                                                                                                                   '유지됩니다.',
 (None, 'Messaging service that receives notifications'): '알림을 받는 메시징 서비스',
 ('BlenderAIStudioPropTCTX', 'Circle Size'): '원 크기',
 ('BlenderAIStudioPropTCTX', 'Align to Normal'): '노멀에 정렬',
 ('BlenderAIStudioPropTCTX', 'running    completed    failed TaskState'): 'running    completed    failed '
                                                                          'TaskState',
 ('BlenderAIStudioPropTCTX', 'Use Development Mode'): '개발 모드 사용',
 ('BlenderAIStudioPropTCTX', 'Allow automatic reference uploads'): '참조 자동 업로드 허용',
 (None, 'Scale factor for video hover playback preview width'): '마우스를 올렸을 때 표시되는 동영상 재생 미리보기 너비의 배율',
 (None, 'Base font size for image plane HUD labels in the 3D viewport'): '3D 뷰포트의 이미지 평면 HUD 레이블에 사용할 기본 글자 '
                                                                         '크기',
 (None, 'Top Right'): '오른쪽 위',
 (None, 'Flip both directions'): '가로 및 세로로 뒤집기',
 ('BlenderAIStudioSTUDIOTCTX', 'Choose the model whose Agent Mode reasoning default you want to edit.'): '에이전트 '
                                                                                                         '모드의 '
                                                                                                         '기본 '
                                                                                                         '추론 '
                                                                                                         '설정을 '
                                                                                                         '편집할 '
                                                                                                         '모델을 '
                                                                                                         '선택하세요.',
 ('BlenderAIStudioPropTCTX', 'high'): '높음',
 ('BlenderAIStudioPropTCTX', 'Debug Native Image Editor'): '네이티브 이미지 편집기 디버그',
 ('BlenderAIStudioPropTCTX', 'Horizontal'): '가로',
 ('BlenderAIStudioPropTCTX', 'Image Plane Z Offset'): '이미지 평면 Z 오프셋',
 ('BlenderAIStudioPropTCTX', 'Active Instance Bounding Box'): '활성 인스턴스 바운딩 박스',
 ('BlenderAIStudioOperatorTCTX', 'Supports Vision'): '비전 지원',
 ('BlenderAIStudioPropTCTX', 'Save images generated in stable mode to the cloud'): '안정 모드에서 생성한 이미지를 클라우드에 '
                                                                                   '저장',
 ('BlenderAIStudioPropTCTX', 'Large text'): '큰 글자',
 ('BlenderAIStudioSTUDIOTCTX', 'Image not found and could not be edited. It may have been deleted or moved.'): '이미지를 찾을 수 없어 편집하지 못했습니다. 삭제되었거나 이동되었을 수 '
                                                                 '있습니다.',
 ('BlenderAIStudioPropTCTX', 'Male voice'): '남성 목소리',
 (None, 'Bright and playful syllables'): '밝고 경쾌한 음절',
 ('BlenderAIStudioPropTCTX', 'Video Hover Preview Scale'): '동영상 호버 미리보기 배율',
 (None, 'Include important sub-step changes'): '중요한 하위 단계 변경 사항 포함',
 ('BlenderAIStudioPropTCTX', 'Image Source'): '이미지 소스',
 (None, 'Brush radius'): '브러시 반경',
 (None, 'Use the per-object up axis instead of the scene axis'): '장면 축 대신 각 오브젝트의 위쪽 축 사용',
 (None, 'Even spacing along an axis'): '축을 따라 균등한 간격으로 배치',
 (None, 'Density at the lightest pressure'): '최소 필압에서의 밀도',
 (None, 'Narrate start, waiting, completion and failure'): '시작, 대기, 완료 및 실패 시 내레이션 제공',
 ('BlenderAIStudioPropTCTX', 'Professional'): '전문적인 말투',
 (None, 'Save this exact report without logging in'): '로그인하지 않고 이 보고서를 그대로 저장',
 ('BlenderAIStudioSTUDIOTCTX', '{name} ({cost})'): '{name} ({cost})',
 ('BlenderAIStudioSTUDIOTCTX', 'Cost depends on the models the agent uses'): '비용은 에이전트가 사용하는 모델에 따라 달라집니다',
 ('BlenderAIStudioSTUDIOTCTX', 'Manual thumbnail preview'): '수동 썸네일 미리보기',
 (None, 'Align to world origin'): '월드 원점에 정렬',
 ('BlenderAIStudioSTUDIOTCTX', 'Import the successful model output for a generation task into the current Blender scene without entering modal placement. Returns the names of all newly imported objects.'): '모달 '
                                                                                                                                                                                                              '배치 '
                                                                                                                                                                                                              '모드로 '
                                                                                                                                                                                                              '전환하지 '
                                                                                                                                                                                                              '않고, '
                                                                                                                                                                                                              '생성 '
                                                                                                                                                                                                              '작업이 '
                                                                                                                                                                                                              '성공적으로 '
                                                                                                                                                                                                              '출력한 '
                                                                                                                                                                                                              '모델을 '
                                                                                                                                                                                                              '현재 '
                                                                                                                                                                                                              'Blender '
                                                                                                                                                                                                              '장면으로 '
                                                                                                                                                                                                              '가져옵니다. '
                                                                                                                                                                                                              '새로 '
                                                                                                                                                                                                              '가져온 '
                                                                                                                                                                                                              '모든 '
                                                                                                                                                                                                              '오브젝트의 '
                                                                                                                                                                                                              '이름을 '
                                                                                                                                                                                                              '반환합니다.',
 ('BlenderAIStudioSTUDIOTCTX', 'Review the new result or keep your edits before optimizing again.'): '다시 '
                                                                                                     '최적화하기 '
                                                                                                     '전에 새 '
                                                                                                     '결과를 '
                                                                                                     '검토하거나 '
                                                                                                     '편집 내용 '
                                                                                                     '유지를 '
                                                                                                     '선택하세요.',
 ('BlenderAIStudioSTUDIOTCTX', 'Image-to-prompt task submitted successfully. Please wait for the result.'): '프롬프트 추출 작업을 제출했습니다. 잠시 기다려 '
                                                                                 '주세요...',
 ('BlenderAIStudioPropTCTX', 'Orientation'): '방향',
 ('BlenderAIStudioSTUDIOTCTX', '{count} total (including archived)'): '총 {count}개(보관됨 포함)',
 ('BlenderAIStudioSTUDIOTCTX', "Output a quad mesh instead of triangles. Only for models whose parameters include 'quad' (TRIPO H series and P2)."): '삼각형 '
                                                                                                                                                     '메시 '
                                                                                                                                                     '대신 '
                                                                                                                                                     '쿼드 '
                                                                                                                                                     '메시를 '
                                                                                                                                                     '출력합니다. '
                                                                                                                                                     '매개변수에 '
                                                                                                                                                     "'quad'가 "
                                                                                                                                                     '포함된 '
                                                                                                                                                     '모델(TRIPO '
                                                                                                                                                     'H '
                                                                                                                                                     '시리즈 '
                                                                                                                                                     '및 '
                                                                                                                                                     'P2)에만 '
                                                                                                                                                     '사용할 '
                                                                                                                                                     '수 '
                                                                                                                                                     '있습니다.',
 (None, 'Do not show completion effects'): '완료 효과 표시 안 함',
 ('BlenderAIStudioPropTCTX', 'Soft voice'): '부드러운 목소리',
 ('BlenderAIStudioSTUDIOTCTX', 'Advanced behavior and records'): '고급 동작 및 기록',
 (None, 'Choose how long this generation permission remains valid'): '이 생성 권한의 유효 기간 선택',
 ('BlenderAIStudioSTUDIOTCTX', 'Pick a key color to remove a solid background'): '단색 배경을 제거할 키 색상 선택',
 (None, 'Larger text and more generous controls'): '더 큰 글자와 여유 있는 컨트롤',
 ('BlenderAIStudioPropTCTX', 'Whiteboard'): '화이트보드',
 ('BlenderAIStudioPropTCTX', 'Per-chat credit cap (0 = unlimited)'): '대화당 크레딧 한도(0 = 무제한)',
 ('BlenderAIStudioPropTCTX', 'Preferred panel top margin'): '선호하는 패널 위쪽 여백',
 ('BlenderAIStudioSTUDIOTCTX', 'Refresh models'): '모델 새로고침',
 ('BlenderAIStudioPropTCTX', 'Limit Slope'): '경사 제한',
 ('BlenderAIStudioSTUDIOTCTX', 'Copy the output file path to the clipboard'): '출력 파일 경로를 클립보드에 복사',
 (None, 'Choose how Agent progress is presented in the viewport'): '뷰포트에서 에이전트 진행 상황을 표시하는 방식 선택',
 ('BlenderAIStudioSTUDIOTCTX', 'Append to the original prompt when finished. If the prompt has been edited, it will not be overwritten.'): '완료되면 원래 프롬프트 끝에 추가합니다. 수정한 '
                                                                               '프롬프트는 덮어쓰지 않습니다',
 (None, 'Thumbnail size for image, video, and model references'): '이미지, 동영상 및 모델 참조의 썸네일 크기',
 ('BlenderAIStudioPropTCTX', 'Smooth'): '부드럽게',
 ('BlenderAIStudioPropTCTX', 'Mute automatic feedback'): '자동 피드백 음소거',
 ('BlenderAIStudioPropTCTX', 'Art / content'): '아트 / 콘텐츠',
 ('BlenderAIStudioSTUDIOTCTX', 'Profile, Tripo credits, and account access'): '프로필, Tripo 크레딧 및 계정 접근',
 (None, 'Select sound effect theme'): '효과음 테마 선택',
 (None, 'Default built-in video generation model'): '기본 내장 동영상 생성 모델',
 ('BlenderAIStudioSTUDIOTCTX', 'Bounding-box width'): '바운딩 박스 너비',
 ('BlenderAIStudioSTUDIOTCTX', 'Agent Mode conversation'): '에이전트 모드 대화',
 ('BlenderAIStudioPropTCTX', 'Placement Gizmo Opacity'): '배치 기즈모 투명도',
 (None, 'Musical phrases accompany subtitles'): '자막과 함께 음악 구절 재생',
 (None, 'Show the complete image while preserving its aspect ratio'): '종횡비를 유지하면서 이미지 전체 표시',
 ('BlenderAIStudioSTUDIOTCTX', 'Blender native skill'): 'Blender 네이티브 스킬',
 ('BlenderAIStudioSTUDIOTCTX', 'Copy the task ID for support or feedback'): '지원 요청이나 피드백에 사용할 작업 ID 복사',
 (None, 'Use the strongest non-blocking completion treatment'): '작업을 방해하지 않는 범위에서 가장 강한 완료 효과 사용',
 (None, 'Prevent objects from going below the ground plane (Z=0)'): '오브젝트가 지면(Z=0) 아래로 내려가지 않도록 제한',
 ('BlenderAIStudioSTUDIOTCTX', 'Activate hero'): '히어로 활성화',
 (None, 'Never narrate progress'): '진행 상황 내레이션 사용 안 함',
 ('BlenderAIStudioSTUDIOTCTX', 'Deleted {count} assets · freed {size}'): '에셋 {count}개 삭제 · {size} 확보',
 ('BlenderAIStudioSTUDIOTCTX', 'Corner smoothing scope'): '모서리 스무딩 적용 범위',
 (None, 'Align bounding boxes'): '바운딩 박스 정렬',
 (None, 'Use an image texture (via UV) to control density'): '이미지 텍스처(UV 사용)로 밀도 조절',
 ('BlenderAIStudioSTUDIOTCTX', 'Object Tolerance'): '오브젝트 허용 오차',
 (None, 'Static thumbnail generated from a custom welcome page video'): '사용자 지정 환영 페이지 동영상에서 생성한 정적 썸네일',
 (None, 'Playful synthetic character voices'): '장난기 있는 합성 캐릭터 목소리',
 ('BlenderAIStudioPropTCTX', 'Dialogue'): '대화',
 (None, 'Align objects on the perpendicular screen axis before packing in a row or column'): '행이나 열로 배치하기 전에 '
                                                                                             '배치 방향과 수직인 화면 '
                                                                                             '축을 기준으로 오브젝트 '
                                                                                             '정렬',
 ('BlenderAIStudioSTUDIOTCTX', 'Matting model: %s'): '매팅 모델: %s',
 ('BlenderAIStudioSTUDIOTCTX', 'Output file is missing or has been moved'): '출력 파일이 없거나 이동되었습니다',
 (None, 'Align Mode'): '정렬 모드',
 ('BlenderAIStudioSTUDIOTCTX', 'Esc'): 'Esc',
 ('BlenderAIStudioPropTCTX', 'Random Rotation'): '무작위 회전',
 ('BlenderAIStudioSTUDIOTCTX', "Only the selected object's material slot will change."): '선택한 오브젝트의 재질 슬롯만 '
                                                                                         '변경됩니다.',
 (None, 'Upper bound of the random spacing'): '무작위 간격의 상한',
 ('BlenderAIStudioPropTCTX', 'Square'): '직각',
 (None, 'Preferred localhost port; up to ten following ports are tried if busy'): '선호하는 localhost 포트. 사용 중이면 '
                                                                                  '그다음 포트부터 최대 10개를 시도합니다',
 (None, 'Show detailed explanations in the settings center'): '설정 센터에 상세 설명 표시',
 ('BlenderAIStudioPropTCTX', 'Expand UI Images'): 'UI 이미지 펼치기',
 ('BlenderAIStudioPropTCTX', 'Responses'): 'Responses',
 ('BlenderAIStudioPropTCTX', 'Mask Image'): '마스크 이미지',
 ('BlenderAIStudioSTUDIOTCTX', 'Agent Mode draft'): '에이전트 모드 초안',
 (None, 'Use the InfHeartOS welcome artwork'): 'InfHeartOS 환영 페이지 아트워크 사용',
 ('BlenderAIStudioPropTCTX', 'max'): '최대',
 ('BlenderAIStudioPropTCTX', 'Automatic / Inherit'): '자동 / 상위 설정 따르기',
 ('BlenderAIStudioSTUDIOTCTX', 'Recompute'): '다시 계산',
 ('BlenderAIStudioPropTCTX', 'Model ID'): '모델 ID',
 (None, 'Male, female and neutral character voices'): '남성, 여성 및 중성적인 캐릭터 목소리',
 ('BlenderAIStudioPropTCTX', 'Max Slope'): '최대 경사',
 (None, 'Stretch the image to fill the thumbnail'): '이미지를 늘려 썸네일 영역 채우기',
 (None, 'Automatically detect the model capability or choose a validated preset'): '모델 기능을 자동으로 감지하거나 검증된 '
                                                                                   '프리셋 선택',
 ('BlenderAIStudioSTUDIOTCTX', 'Removes the background with AI matting in the image editor'): '이미지 편집기에서 AI '
                                                                                              '매팅으로 배경 제거',
 (None, 'Limit how often Agent progress is narrated'): '에이전트 진행 상황의 내레이션 빈도 제한',
 ('BlenderAIStudioSTUDIOTCTX', 'S'): 'S',
 ('BlenderAIStudioOperatorTCTX', 'Unable to resolve the material image to a file'): '재질 이미지에 해당하는 파일 경로를 확인할 '
                                                                                    '수 없습니다',
 ('BlenderAIStudioPropTCTX', 'No Reasoning'): '추론 없음',
 ('BlenderAIStudioPropTCTX', 'Arrow Length'): '화살표 길이',
 (None, 'Get early access to new tool features (which may be unstable). Restart Blender after enabling.'): '불안정할 수 있는 실험적 기능을 활성화합니다. '
                                                                                  '활성화한 후에는 다시 시작하세요',
 ('BlenderAIStudioPropTCTX', 'Business / collaboration'): '비즈니스 / 협업',
 ('BlenderAIStudioSTUDIOTCTX', 'Heroes'): '히어로',
 (None, 'Create an Instance of the Active Object'): '활성 오브젝트의 인스턴스 생성',
 (None, 'World'): '월드',
 ('BlenderAIStudioSTUDIOTCTX', 'Apply Layer Mask'): '레이어 마스크 적용',
 (None, 'Use a local image as the welcome artwork'): '로컬 이미지를 환영 페이지 아트워크로 사용',
 ('BlenderAIStudioSTUDIOTCTX', 'Agent Mode reasoning defaults'): '에이전트 모드 기본 추론 설정',
 (None, 'Fill the thumbnail and crop overflow while preserving aspect ratio'): '종횡비를 유지하면서 썸네일 영역을 채우고 넘치는 '
                                                                               '부분은 자르기',
 (None, 'Preview'): '미리보기',
 ('BlenderAIStudioSTUDIOTCTX', 'Placement snapping angle in degrees.'): '배치 스냅 각도(도)입니다.',
 (None, 'Warm and gentle syllables'): '따뜻하고 부드러운 음절',
 (None, 'Enable UI button sound effects'): 'UI 버튼 효과음 활성화',
 (None, 'Move to next lower layer on world Y'): '월드 Y축을 따라 바로 아래 레이어로 이동',
 ('BlenderAIStudioSTUDIOTCTX', 'Add this video to the sequencer track'): '이 동영상을 시퀀서 트랙에 추가',
 (None, "When enabled, carry the current prompt, reference assets, and compatible parameters when switching models in image, video, or 3D generation; when disabled, keep the target model's own saved state"): '활성화하면 '
                                                                                                                                                                                                                '이미지, '
                                                                                                                                                                                                                '동영상 '
                                                                                                                                                                                                                '또는 '
                                                                                                                                                                                                                '3D '
                                                                                                                                                                                                                '생성에서 '
                                                                                                                                                                                                                '모델을 '
                                                                                                                                                                                                                '전환할 '
                                                                                                                                                                                                                '때 '
                                                                                                                                                                                                                '현재 '
                                                                                                                                                                                                                '프롬프트, '
                                                                                                                                                                                                                '참조 '
                                                                                                                                                                                                                '에셋 '
                                                                                                                                                                                                                '및 '
                                                                                                                                                                                                                '호환 '
                                                                                                                                                                                                                '매개변수를 '
                                                                                                                                                                                                                '가져갑니다. '
                                                                                                                                                                                                                '비활성화하면 '
                                                                                                                                                                                                                '대상 '
                                                                                                                                                                                                                '모델에 '
                                                                                                                                                                                                                '저장된 '
                                                                                                                                                                                                                '상태를 '
                                                                                                                                                                                                                '유지합니다',
 ('BlenderAIStudioSTUDIOTCTX', 'Uses the same visual model for asset focuses and bounded discovery.'): '에셋 '
                                                                                                       '관심 '
                                                                                                       '지점과 '
                                                                                                       '범위가 '
                                                                                                       '제한된 '
                                                                                                       '탐색에 '
                                                                                                       '같은 '
                                                                                                       '비전 '
                                                                                                       '모델을 '
                                                                                                       '사용합니다.',
 ('BlenderAIStudioPropTCTX', 'Limit Height'): '높이 제한',
 ('BlenderAIStudioSTUDIOTCTX', 'AI Upscale 2× (Local Model)'): 'AI 2배 업스케일링(로컬 모델)',
 ('BlenderAIStudioPropTCTX', 'UI'): 'UI',
 (None, 'Richer bounded visual feedback'): '리소스 사용량을 제한한 풍부한 시각적 피드백',
 ('BlenderAIStudioSTUDIOTCTX', 'Failed to submit the image-to-prompt task'): '프롬프트 추출 작업을 제출하지 못했습니다',
 ('BlenderAIStudioSTUDIOTCTX', 'This subtask inherits its interaction mode from the main chat'): '이 하위 작업은 '
                                                                                                 '기본 대화의 '
                                                                                                 '상호작용 모드를 '
                                                                                                 '따릅니다',
 ('BlenderAIStudioSTUDIOTCTX', 'V'): 'V',
 (None, 'Do not show Agent narration'): '에이전트 내레이션 표시 안 함',
 ('BlenderAIStudioSTUDIOTCTX', 'A'): 'A',
 ('BlenderAIStudioPropTCTX', 'Completion'): '완료',
 ('BlenderAIStudioSTUDIOTCTX', "{parameter} '{value}' is not supported by model '{model_name}'"): "'{model_name}' "
                                                                                                  '모델에서 지원하지 '
                                                                                                  '않는 '
                                                                                                  '{parameter} '
                                                                                                  '값: '
                                                                                                  "'{value}'",
 ('BlenderAIStudioPropTCTX', 'Random Spacing'): '무작위 간격',
 ('BlenderAIStudioPropTCTX', 'Custom video'): '사용자 지정 동영상',
 ('BlenderAIStudioSTUDIOTCTX', '0-100. 0 keeps circular corners; 45-75 is recommended; higher values increase the continuous-corner radius.'): '0~100. '
                                                                                                                                               '0은 '
                                                                                                                                               '원호 '
                                                                                                                                               '형태의 '
                                                                                                                                               '모서리를 '
                                                                                                                                               '유지합니다. '
                                                                                                                                               '45~75를 '
                                                                                                                                               '권장하며, '
                                                                                                                                               '값이 '
                                                                                                                                               '높을수록 '
                                                                                                                                               '연속 '
                                                                                                                                               '곡선 '
                                                                                                                                               '모서리의 '
                                                                                                                                               '반경이 '
                                                                                                                                               '커집니다.',
 ('BlenderAIStudioSTUDIOTCTX', 'Forward completed Agent notifications to a messaging service.'): '에이전트의 작업 '
                                                                                                 '완료 알림을 메시징 '
                                                                                                 '서비스로 '
                                                                                                 '전달합니다.',
 ('BlenderAIStudioSTUDIOTCTX', 'Copy the file to the system clipboard to paste it as an attachment'): '첨부 '
                                                                                                      '파일로 '
                                                                                                      '붙여넣을 '
                                                                                                      '수 있도록 '
                                                                                                      '파일을 '
                                                                                                      '시스템 '
                                                                                                      '클립보드에 '
                                                                                                      '복사',
 ('BlenderAIStudioPropTCTX', 'Use Development Environment'): '개발 환경 사용',
 ('BlenderAIStudioPropTCTX', 'Tripo Region'): 'Tripo 지역',
 ('BlenderAIStudioSTUDIOTCTX', 'Preview final combination'): '최종 조합 미리보기',
 (None, 'Randomize scale between Scale Min and Scale Max. When off, every instance uses the fixed Scale (Min) value'): '최소 '
                                                                                                                       '배율과 '
                                                                                                                       '최대 '
                                                                                                                       '배율 '
                                                                                                                       '사이에서 '
                                                                                                                       '크기를 '
                                                                                                                       '무작위로 '
                                                                                                                       '조절합니다. '
                                                                                                                       '끄면 '
                                                                                                                       '모든 '
                                                                                                                       '인스턴스에 '
                                                                                                                       '고정된 '
                                                                                                                       '최소 '
                                                                                                                       '배율이 '
                                                                                                                       '적용됩니다',
 (None, 'Show an info toast'): '정보 토스트 알림 표시',
 ('BlenderAIStudioPropTCTX', 'Pressure Scale'): '필압에 따른 크기 조절',
 (None, 'Stable name used in model keys, for example openai or local'): '모델 키에 사용하는 고정된 이름(예: openai 또는 '
                                                                        'local)',
 (None, 'Show only a compact current-stage indicator'): '현재 단계를 나타내는 간결한 표시기만 표시',
 ('BlenderAIStudioSTUDIOTCTX', 'Present commentary as short subtitles or a character speech bubble, then collapse it automatically when finished.'): '짧은 자막이나 캐릭터 '
                                                                                               '말풍선으로 알리고, '
                                                                                               '끝나면 자동으로 '
                                                                                               '접습니다.',
 ('BlenderAIStudioPropTCTX', 'Vertical Flip'): '세로로 뒤집기',
 ('BlenderAIStudioPropTCTX', 'Opacity'): '불투명도',
 (None, 'Scale Studio control, card, panel, and window corner radii'): 'Studio 컨트롤, 카드, 패널 및 창의 모서리 반경 조절',
 (None, 'Reference object for computing camera relative azimuth and elevation. Its position is origin, its forward direction is positive.'): '카메라의 '
                                                                                                                                             '상대 '
                                                                                                                                             '방위각과 '
                                                                                                                                             '고도각을 '
                                                                                                                                             '계산할 '
                                                                                                                                             '기준 '
                                                                                                                                             '오브젝트입니다. '
                                                                                                                                             '위치는 '
                                                                                                                                             '원점으로, '
                                                                                                                                             '전방은 '
                                                                                                                                             '양의 '
                                                                                                                                             '방향으로 '
                                                                                                                                             '사용합니다.',
 (None, 'Up'): '위로',
 ('BlenderAIStudioSTUDIOTCTX', 'Experience earned: +%.0f'): '획득한 경험치: +%.0f',
 ('BlenderAIStudioPropTCTX', 'Daily credit cap (0 = unlimited)'): '일일 크레딧 한도(0 = 무제한)',
 (None, 'Only scatter within a world Z range'): '월드 Z축 범위 안에만 분산 배치',
 ('BlenderAIStudioSTUDIOTCTX', 'Scale Studio control, card, panel, and window radii. Corner smoothing controls curve shape separately.'): 'Studio '
                                                                                                                                          '컨트롤, '
                                                                                                                                          '카드, '
                                                                                                                                          '패널 '
                                                                                                                                          '및 '
                                                                                                                                          '창의 '
                                                                                                                                          '모서리 '
                                                                                                                                          '반경을 '
                                                                                                                                          '조정합니다. '
                                                                                                                                          '곡선 '
                                                                                                                                          '모양은 '
                                                                                                                                          '모서리 '
                                                                                                                                          '스무딩에서 '
                                                                                                                                          '별도로 '
                                                                                                                                          '조정합니다.',
 ('BlenderAIStudioSTUDIOTCTX', 'Optional model name from list_generation_models. Omit it to follow the configured service default.'): 'list_generation_models에 '
                                                                                                                                      '있는 '
                                                                                                                                      '모델 '
                                                                                                                                      '이름(선택 '
                                                                                                                                      '사항). '
                                                                                                                                      '생략하면 '
                                                                                                                                      '설정된 '
                                                                                                                                      '서비스 '
                                                                                                                                      '기본값을 '
                                                                                                                                      '사용합니다.',
 ('BlenderAIStudioPropTCTX', 'Webhook Provider'): '웹훅 제공업체',
 (None, 'Narrate each major stage once'): '각 주요 단계에서 한 번씩 내레이션 제공',
 ('BlenderAIStudioPropTCTX', 'Immersive play'): '몰입형 플레이',
 ('BlenderAIStudioSTUDIOTCTX', 'Accepting this full-image result creates a flattened version; Undo restores the layers.'): '이 '
                                                                                                                           '전체 '
                                                                                                                           '이미지 '
                                                                                                                           '결과를 '
                                                                                                                           '수락하면 '
                                                                                                                           '레이어가 '
                                                                                                                           '하나로 '
                                                                                                                           '병합된 '
                                                                                                                           '버전이 '
                                                                                                                           '생성됩니다. '
                                                                                                                           '실행 '
                                                                                                                           '취소로 '
                                                                                                                           '레이어를 '
                                                                                                                           '복원할 '
                                                                                                                           '수 '
                                                                                                                           '있습니다.',
 ('BlenderAIStudioSTUDIOTCTX', 'Automatic thumbnail preview'): '자동 썸네일 미리보기',
 ('BlenderAIStudioPropTCTX', 'Image Plane'): '이미지 평면',
 (None, 'Upper bound of the random normal height'): '무작위 노멀 방향 높이의 상한',
 (None, 'Randomize the spacing between objects, picking a value between Min Distance and Max Distance for each placement'): '오브젝트를 '
                                                                                                                            '배치할 '
                                                                                                                            '때마다 '
                                                                                                                            '최소 '
                                                                                                                            '거리와 '
                                                                                                                            '최대 '
                                                                                                                            '거리 '
                                                                                                                            '사이의 '
                                                                                                                            '값을 '
                                                                                                                            '선택하여 '
                                                                                                                            '간격을 '
                                                                                                                            '무작위 '
                                                                                                                            '설정',
 ('BlenderAIStudioPropTCTX', 'Random Tilt'): '무작위 기울기',
 ('BlenderAIStudioPropTCTX', 'Collision Alert'): '충돌 경고',
 (None, 'How reference assets and history video thumbnails are fitted inside their cells'): '참조 에셋과 기록의 동영상 '
                                                                                            '썸네일을 셀 안에 맞추는 '
                                                                                            '방식',
 ('BlenderAIStudioSTUDIOTCTX', 'Click refresh to retry.'): '새로고침을 눌러 다시 시도하세요.',
 (None, 'Create full copies (independent mesh data)'): '완전한 사본 생성(독립된 메시 데이터)',
 ('BlenderAIStudioSTUDIOTCTX', 'The legacy image-to-prompt service with fixed credit pricing will not switch services automatically. Before using image-to-prompt, confirm that billing will use the shared vision model.'): '기존 '
                                                                                                                                                                                  '고정 '
                                                                                                                                                                                  '크레딧 '
                                                                                                                                                                                  '방식의 '
                                                                                                                                                                                  '프롬프트 '
                                                                                                                                                                                  '추출 '
                                                                                                                                                                                  '서비스는 '
                                                                                                                                                                                  '제공업체를 '
                                                                                                                                                                                  '자동으로 '
                                                                                                                                                                                  '전환하지 '
                                                                                                                                                                                  '않습니다. '
                                                                                                                                                                                  '프롬프트 '
                                                                                                                                                                                  '추출을 '
                                                                                                                                                                                  '사용하기 '
                                                                                                                                                                                  '전에 '
                                                                                                                                                                                  '공통 '
                                                                                                                                                                                  '비전 '
                                                                                                                                                                                  '모델의 '
                                                                                                                                                                                  '과금 '
                                                                                                                                                                                  '방식을 '
                                                                                                                                                                                  '확인하세요.',
 ('BlenderAIStudioPropTCTX', 'Reference Asset Size'): '참조 에셋 크기',
 ('BlenderAIStudioPropTCTX', 'Media Thumbnail Display Mode'): '미디어 썸네일 표시 모드',
 ('BlenderAIStudioPropTCTX', 'Built-in'): '내장',
 ('BlenderAIStudioPropTCTX', 'Pressure Min Density'): '최소 필압 밀도',
 ('BlenderAIStudioPropTCTX', 'Use Blender Image Load'): 'Blender 이미지 로딩 사용',
 ('BlenderAIStudioPropTCTX', 'Corner Smoothing'): '모서리 스무딩',
 ('BlenderAIStudioSTUDIOTCTX', 'Restores profile text and favorite cards. Experience, habits and memories are kept.'): '프로필 '
                                                                                                                       '문구와 '
                                                                                                                       '즐겨찾는 '
                                                                                                                       '카드를 '
                                                                                                                       '복원합니다. '
                                                                                                                       '경험치, '
                                                                                                                       '습관 '
                                                                                                                       '및 '
                                                                                                                       '메모리는 '
                                                                                                                       '유지됩니다.',
 (None, 'Use a stable voice for each role or choose a shared voice family'): '각 역할의 고정된 목소리를 사용하거나 공통 목소리 유형 '
                                                                             '선택',
 (None, 'Top Left'): '왼쪽 위',
 (None, 'Use proxy for InfHeartOS network requests'): 'InfHeartOS 네트워크 요청에 프록시 사용',
 (None, 'Moderate transitions'): '적당한 전환 효과',
 ('BlenderAIStudioPropTCTX', 'Minimum Scale'): '최소 배율',
 ('BlenderAIStudioPropTCTX', 'Output Resolution'): '출력 해상도',
 ('BlenderAIStudioSTUDIOTCTX', 'Shared works'): '공유한 작품',
 (None, 'Allow scattering on top of already scattered objects, stacking them up like a tower'): '이미 분산 배치된 '
                                                                                                '오브젝트 위에도 '
                                                                                                '배치하여 탑처럼 쌓기 '
                                                                                                '허용',
 (None, 'Bottom Left'): '왼쪽 아래',
 ('BlenderAIStudioPropTCTX', 'minimal'): '최소',
 ('BlenderAIStudioPropTCTX', 'Neutral voice'): '중성적인 목소리',
 ('BlenderAIStudioPropTCTX', 'Video Source'): '동영상 소스',
 (None, 'Down'): '아래로',
 ('BlenderAIStudioSTUDIOTCTX', 'Viewport surfaces'): '뷰포트 UI 영역',
 (None, 'Allow this model to receive image attachments'): '이 모델의 이미지 첨부 파일 수신 허용',
 ('BlenderAIStudioSTUDIOTCTX', 'Match physical dimensions: {auto_size}'): '실제 크기에 맞춤: {auto_size}',
 ('BlenderAIStudioPropTCTX', 'Task feedback sounds'): '작업 피드백 소리',
 ('BlenderAIStudioPropTCTX', 'Full phrases'): '완전한 구절',
 ('BlenderAIStudioPropTCTX', 'Welcome page thumbnail'): '환영 페이지 썸네일',
 ('BlenderAIStudioSTUDIOTCTX', ' → '): ' → ',
 ('BlenderAIStudioPropTCTX', 'Board'): '보드',
 ('BlenderAIStudioPropTCTX', 'Video Plane'): '동영상 평면',
 ('BlenderAIStudioSTUDIOTCTX', 'Collision color'): '충돌 색상',
 ('BlenderAIStudioSTUDIOTCTX', 'about {seconds}s remaining'): '약 {seconds}초 남음',
 ('BlenderAIStudioSTUDIOTCTX', 'Waiting for your input'): '사용자 조작 대기 중',
 ('BlenderAIStudioOperatorTCTX', 'Cross Axis Align'): '교차 축 정렬',
 ('BlenderAIStudioSTUDIOTCTX', '{parameter} must be a boolean'): '{parameter} 값은 불리언이어야 합니다',
 (None, 'Expose generation and Blender scene tools on authenticated localhost Streamable HTTP'): '인증된 '
                                                                                                 'localhost '
                                                                                                 'Streamable '
                                                                                                 'HTTP를 통해 '
                                                                                                 '생성 도구 및 '
                                                                                                 'Blender 장면 '
                                                                                                 '도구 제공',
 (None, 'Allow generation requests when all configured usage-limit conditions are met'): '설정된 모든 사용 한도 조건을 충족하면 생성 요청 허용',
 ('BlenderAIStudioPropTCTX', 'Version Data'): '버전 데이터',
 (None, 'Restore the original model'): '원본 모델 복원',
 ('BlenderAIStudioPropTCTX', 'medium'): '중간',
 ('BlenderAIStudioPropTCTX', 'Learning / exploration'): '학습 / 탐색',
 ('BlenderAIStudioSTUDIOTCTX', 'Location'): '위치',
 (None, 'When enabled, Transform Pro gizmo is visible; when disabled, it is hidden'): '활성화하면 Transform Pro '
                                                                                      '기즈모를 표시하고 비활성화하면 숨깁니다',
 ('BlenderAIStudioPropTCTX', 'Output Cache Directory'): '출력 캐시 폴더',
 ('BlenderAIStudioPropTCTX', 'Max Radius'): '최대 반경',
 (None, 'Short wooden notes in phrases'): '짧은 목제 악기 음으로 이루어진 구절',
 ('BlenderAIStudioPropTCTX', 'Chat Completions'): 'Chat Completions',
 ('BlenderAIStudioSTUDIOTCTX', '{count} selected assets'): '선택한 에셋 {count}개',
 (None, 'Show ImGui world environment node group properties panel in 3D View'): '3D 뷰에 ImGui 월드 환경 노드 그룹 속성 '
                                                                                '패널 표시',
 ('BlenderAIStudioSTUDIOTCTX', 'The image could not be opened.'): '이미지를 열지 못했습니다.',
 ('BlenderAIStudioOperatorTCTX', 'API Mode'): 'API 모드',
 ('BlenderAIStudioPropTCTX', 'Force Show Generation Interface'): '생성 인터페이스 강제 표시',
 (None, 'Circular corners without smoothing'): '스무딩을 적용하지 않은 원호 형태의 모서리',
 ('BlenderAIStudioPropTCTX', 'Action'): '작업',
 ('BlenderAIStudioSTUDIOTCTX', 'Hero activated: %s'): '히어로 활성화됨: %s',
 (None, 'Show all toast states'): '모든 토스트 알림 상태 표시',
 (None, 'API base including /v1 when required, for example https://api.openai.com/v1'): '필요한 경우 /v1을 포함한 API '
                                                                                        '기본 URL(예: '
                                                                                        'https://api.openai.com/v1)',
 ('BlenderAIStudioPropTCTX', 'UI Pre Scale Factor'): 'UI 사전 배율',
 ('BlenderAIStudioSTUDIOTCTX', 'Generation model: %s'): '생성 모델: %s',
 (None, "No history yet. Use Render first."): '기록이 없습니다. 먼저 렌더링을 사용하세요',
 ('BlenderAIStudioSTUDIOTCTX', 'Only fills the image and prompt; review and generate manually'): '이미지와 프롬프트만 '
                                                                                                 '채웁니다. 검토한 '
                                                                                                 '후 직접 생성하세요',
 (None, 'Active'): '활성 항목',
 ('BlenderAIStudioPropTCTX', 'Scale'): '배율',
 (None, 'Exact model identifier sent to the provider'): '제공업체에 전송할 정확한 모델 식별자',
 ('BlenderAIStudioSTUDIOTCTX', 'Let the agent plan and generate a video from this image'): '에이전트가 이 이미지로 '
                                                                                           '동영상을 기획하고 생성하도록 '
                                                                                           '하기',
 ('BlenderAIStudioPropTCTX', 'API Mode'): 'API 모드',
 ('BlenderAIStudioPropTCTX', 'Follow role'): '역할 설정 따르기',
 ('BlenderAIStudioPropTCTX', 'Show Reference Asset Names'): '참조 에셋 이름 표시',
 ('BlenderAIStudioPropTCTX', 'Transform Pro Gizmo Opacity'): 'Transform Pro 기즈모 투명도',
 ('BlenderAIStudioPropTCTX', 'Expand Update Log'): '업데이트 내역 펼치기',
 (None, '0-100. 0 keeps circular corners; 45-75 is recommended; higher values increase the continuous-corner radius.'): '0~100. '
                                                                                                                        '0은 '
                                                                                                                        '원호 '
                                                                                                                        '형태의 '
                                                                                                                        '모서리를 '
                                                                                                                        '유지합니다. '
                                                                                                                        '45~75를 '
                                                                                                                        '권장하며, '
                                                                                                                        '값이 '
                                                                                                                        '높을수록 '
                                                                                                                        '연속 '
                                                                                                                        '곡선 '
                                                                                                                        '모서리의 '
                                                                                                                        '반경이 '
                                                                                                                        '커집니다.',
 ('BlenderAIStudioPropTCTX', 'Ultra · Full effects'): '울트라 · 모든 효과',
 (None, 'Choose how new messages are delivered while Agent is running'): '에이전트 실행 중 새 메시지를 전달하는 방식 선택',
 (None, 'Flip horizontally'): '가로로 뒤집기',
 ('BlenderAIStudioPropTCTX', 'Generation History Page Size'): '생성 기록의 페이지당 항목 수',
 (None, 'Upper bound of the random density'): '무작위 밀도의 상한',
 (None, 'Preview quality'): '미리보기 품질',
 ('BlenderAIStudioPropTCTX', 'This Session'): '현재 세션',
 ('BlenderAIStudioSTUDIOTCTX', 'Brush color'): '브러시 색상',
 ('BlenderAIStudioPropTCTX', 'Include Geometry Nodes Instances in the Scene'): '장면의 지오메트리 노드 인스턴스 포함',
 ('BlenderAIStudioSTUDIOTCTX', 'Stop preview'): '미리보기 중지',
 ('BlenderAIStudioPropTCTX', 'Dev API Base URL'): '개발용 API 기본 URL',
 ('BlenderAIStudioPropTCTX', 'Interface effects and resource use'): '인터페이스 효과 및 리소스 사용량',
 ('BlenderAIStudioPropTCTX', 'Privacy settings have been initialized'): '개인정보 보호 설정이 초기화되었습니다',
 (None, 'Use the dialogue card with stronger stage emphasis'): '단계별 강조가 더 뚜렷한 대화 카드 사용',
 ('BlenderAIStudioPropTCTX', 'Every line'): '모든 대사',
 (None, 'Voice accompanies each new commentary line'): '새 해설 문구마다 음성 재생',
 ('BlenderAIStudioPropTCTX', 'Canvas Type'): '캔버스 유형',
 ('BlenderAIStudioPropTCTX', 'Pressure Max Radius'): '최대 필압 반경',
 ('BlenderAIStudioPropTCTX', 'Work or main use'): '직업 또는 주 사용 목적',
 ('BlenderAIStudioSTUDIOTCTX', 'Chroma key failed'): '크로마 키 처리에 실패했습니다',
 (None, 'Use your preferred interface size'): '선호하는 인터페이스 크기 사용',
 ('BlenderAIStudioPropTCTX', 'Maximum Height'): '최대 높이',
 (None, 'Ripple adjacent strips to close gap'): '인접한 스트립을 리플 방식으로 이동하여 빈 간격 없애기',
 ('BlenderAIStudioPropTCTX', 'Video Hover Preview Fixed Width'): '동영상 호버 미리보기 고정 너비',
 ('BlenderAIStudioSTUDIOTCTX', 'Briefly show reminders for new mail and feedback replies. Unread counts remain visible when this is off.'): '새 '
                                                                                                                '메일과 '
                                                                                                                '피드백 '
                                                                                                                '답변 '
                                                                                                                '알림을 '
                                                                                                                '잠시 '
                                                                                                                '표시합니다. '
                                                                                                                '이 '
                                                                                                                '기능을 '
                                                                                                                '꺼도 '
                                                                                                                '읽지 '
                                                                                                                '않은 '
                                                                                                                '항목 '
                                                                                                                '수는 '
                                                                                                                '계속 '
                                                                                                                '표시됩니다.',
 ('BlenderAIStudioSTUDIOTCTX', "Render a cover image for this model's history card"): '이 모델의 기록 카드에 사용할 표지 '
                                                                                      '이미지 렌더링',
 ('BlenderAIStudioSTUDIOTCTX', 'Restore the protected permission policy and the recommended generation budgets.'): '보호된 '
                                                                                                              '권한 '
                                                                                                              '정책과 '
                                                                                                              '권장 '
                                                                                                              '생성 '
                                                                                                              '한도로 '
                                                                                                              '복원합니다.',
 ('BlenderAIStudioPropTCTX', 'Random Per-Axis Scale'): '축별 무작위 크기 조절',
 (None, 'Move to bottom layer among draw-image layers'): '드로잉 이미지 레이어 중 맨 아래 레이어로 이동',
 ('BlenderAIStudioPropTCTX', 'Z Offset Step (Alt)'): 'Z 오프셋 간격(Alt)',
 ('BlenderAIStudioSTUDIOTCTX', 'Add to Asset Craft Bench'): '에셋 제작대에 추가',
 ('BlenderAIStudioSTUDIOTCTX', 'Added to Asset Craft Bench'): '에셋 제작대에 추가했습니다',
 ('BlenderAIStudioSTUDIOTCTX', 'Added to Asset Craft Bench history'): '에셋 제작대 기록에 추가했습니다',
 ('BlenderAIStudioSTUDIOTCTX', 'Already in Asset Craft Bench history'): '이미 에셋 제작대 기록에 있습니다',
 ('BlenderAIStudioSTUDIOTCTX', 'Asset Craft Bench'): '에셋 제작대',
 ('BlenderAIStudioSTUDIOTCTX', 'Drag it to the chat, the Asset Craft Bench or the scene'): '채팅, 에셋 제작대 또는 장면으로 드래그할 '
                                                                                   '수 있습니다',
 ('BlenderAIStudioSTUDIOTCTX', 'Release to dock right, over the Asset Craft Bench'): '놓으면 오른쪽에 고정(에셋 제작대 위)',
 (None, 'Temporarily hide the asset bench, navigation rail and account bar while the native sidebar is open'): '기본 '
                                                                                                               '사이드바가 '
                                                                                                               '열려 '
                                                                                                               '있는 '
                                                                                                               '동안 '
                                                                                                               '에셋 '
                                                                                                               '제작대, '
                                                                                                               '탐색 '
                                                                                                               '레일 '
                                                                                                               '및 '
                                                                                                               '계정 '
                                                                                                               '바를 '
                                                                                                               '일시적으로 '
                                                                                                               '숨김',
 ('BlenderAIStudioSTUDIOTCTX', 'Temporarily hide the asset bench, navigation rail and account bar while the native sidebar is open'): '기본 '
                                                                                                                                      '사이드바가 '
                                                                                                                                      '열려 '
                                                                                                                                      '있는 '
                                                                                                                                      '동안 '
                                                                                                                                      '에셋 '
                                                                                                                                      '제작대, '
                                                                                                                                      '탐색 '
                                                                                                                                      '레일 '
                                                                                                                                      '및 '
                                                                                                                                      '계정 '
                                                                                                                                      '바를 '
                                                                                                                                      '일시적으로 '
                                                                                                                                      '숨김'}
translations = apply_proofread_updates(translations, _proofread_updates)
# END PROOFREAD TRANSLATIONS

translations += tuple((row[0], row[3], context) for row in midjourney_video_messages
                      for context in (None, "", "BlenderAIStudioTCTX", "BlenderAIStudioPropTCTX"))
translations += tuple((row[0], row[3], context) for row in video_generation_messages
                      for context in (None, "", "BlenderAIStudioTCTX", "BlenderAIStudioPropTCTX"))
