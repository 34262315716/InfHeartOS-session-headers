from .midjourney_video import MESSAGES as midjourney_video_messages
from .video_generation import MESSAGES as video_generation_messages
from .agent_guide import CONTEXT as AGENT_GUIDE_TCTX, MESSAGES as agent_guide_messages
from .task_status import CONTEXT as TASK_STATUS_TCTX, MESSAGES as task_status_messages
from .squad_modes import CONTEXT as SQUAD_MODE_TCTX, MESSAGES as squad_mode_messages
from .skills import CONTEXT as SKILLS_TCTX, MESSAGES as skill_messages
from .training import STATUS_CONTEXT as TRAINING_STATUS_TCTX, STATUS_MESSAGES as training_status_messages
from .service_regions import MESSAGES as service_region_messages
from .novice_declutter import MESSAGES as novice_declutter_messages
from .agent_visibility import MESSAGES as agent_visibility_messages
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
from .source_labels import ZH as source_label_messages
from .theme_collections import MESSAGES as theme_collection_messages
from .proofreading import MESSAGES as proofreading_messages
from .asset_labels import ZH as asset_label_messages
from .model_services import MESSAGES as model_service_messages
from .conversation_language import MESSAGES as conversation_language_messages
from .tripo_multiview import MESSAGES as tripo_multiview_messages
from .model_reasoning import CONTEXT as MODEL_REASONING_TCTX
from .model_reasoning import MESSAGES as model_reasoning_messages
from .prompt_examples import prompt_example_translations
from .customization import MESSAGES as customization_messages
from .customization_settings import MESSAGES as customization_settings_messages
from .hero_card_ux import MESSAGES as hero_card_ux_messages
from .hero_companions import MESSAGES as hero_companion_messages
from .hero_profiles_complete import MESSAGES as hero_profile_complete_messages
from .companion_complete import MESSAGES as companion_complete_messages
from .hero_tasks import MESSAGES as hero_task_messages
from .squad_collaboration_ui import MESSAGES as squad_collaboration_messages
from .card_task_gateway import MESSAGES as card_task_gateway_messages
from .inbox import MESSAGES as inbox_messages
from .online_update import MESSAGES as online_update_messages
from .asset_bench import MESSAGES as asset_bench_messages
from .conversation_history import MESSAGES as conversation_history_messages
from .start_page import MESSAGES as start_page_messages
from .media_preview import MESSAGES as media_preview_messages
from .reference_workflow import MESSAGES as reference_workflow_messages
from .live_commentary import MESSAGES as live_commentary_messages
from .character_commentary import MESSAGES as character_commentary_messages
from .character_voice import MESSAGES as character_voice_messages
from .cards import MESSAGES as card_library_messages
from .card_runtime import MESSAGES as card_runtime_messages
from .card_context import MESSAGES as card_context_messages
from .card_context_ui import MESSAGES as card_context_ui_messages
from .card_presets import MESSAGES as card_presets_messages
from .card_pool import MESSAGES as card_pool_messages
from .card_drop_flow import MESSAGES as card_drop_flow_messages
from .card_continuity import MESSAGES as card_continuity_messages
from .card_spending import MESSAGES as card_spending_messages
from .card_spending_ui import MESSAGES as card_spending_ui_messages
from .card_delivery import MESSAGES as card_delivery_messages
from .card_asset_roles import MESSAGES as card_asset_roles_messages
from .card_activity import MESSAGES as card_activity_messages
from .history_assets import MESSAGES as history_asset_messages
from .asset_preparation import MESSAGES as asset_preparation_messages
from .history_card_actions import MESSAGES as history_card_action_messages
from .scene_drop import MESSAGES as scene_drop_messages
from .error_report import MESSAGES as error_report_messages
from .feedback import MESSAGES as feedback_messages
from .online_history_selection import MESSAGES as online_history_selection_messages
from .local_references import MESSAGES as local_reference_messages
from .image_workspace import MESSAGES as image_workspace_messages
from .training import MESSAGES as training_messages
from .training_v2 import MESSAGES as training_v2_messages
from .training_v5 import MESSAGES as training_v5_messages
from .training_v9 import MESSAGES as training_v9_messages
from .training_v10 import MESSAGES as training_v10_messages
from .training_v11 import MESSAGES as training_v11_messages
from .training_v12 import MESSAGES as training_v12_messages
from .training_native import MESSAGES as training_native_messages
from .training_native_ui import MESSAGES as training_native_ui_messages
from .asset_arrangement import (
    CONTEXT as ASSET_ARRANGEMENT_TCTX,
    CONTEXT_MESSAGES as asset_arrangement_context_messages,
    MESSAGES as asset_arrangement_messages,
)

from .zh_hans.contexts import OPS_TCTX, PANEL_TCTX, PROP_TCTX, SEQ_OPS_TCTX, STUDIO_TCTX
from .zh_hans.studio import (
    display_adaptation_translations,
    error_translations,
    refinement_translations,
    reference_thumbnail_display_translations,
    sequencer_translations,
    studio_panel_translations,
    task_translations,
)
from .zh_hans.generation import (
    board_translations,
    generation_translations,
    image_plane_translations,
    place_tool_translations,
    privacy_translations,
    scatter_tool_translations,
    studio_audio_translations,
    studio_context_menu_translations,
)
from .zh_hans.image_edit import edit_image_translations
from .zh_hans.preferences import (
    agent_provider_translations,
    debug_ui_translations,
    preferences_translations,
)
from .zh_hans.agent import (
    agent_translations,
    agent_workflow_auto_translations,
    coding_tool_translations,
    role_translations,
)
from .zh_hans.prompt_optimizer import prompt_optimizer_translations
from .zh_hans.settings import unified_settings_translations
from .zh_hans.studio_workflows import (
    action_card_translations,
    activity_island_translations,
    component_center_translations,
    creative_space_translations,
    genesis_conversation_translations,
    local_profile_translations,
    notification_translations,
    scene_action_phase2_translations,
    scene_action_translations,
    scene_workbench_translations,
    ui_completion_translations,
)





# AI Agent 面板(src/studio/agent/ui)



# 视口通知 (src/notification + studio/panels/notifications.py)

translations = (
    ("Adventurer", "冒险者"),
    *((msg, translated, context) for msg, translated in conversation_language_messages
      for context in (None, PROP_TCTX, STUDIO_TCTX)),
    *((msg, translated, context) for msg, translated in tripo_multiview_messages
      for context in (None, PROP_TCTX, STUDIO_TCTX)),
    *((msg, translated, MODEL_REASONING_TCTX)
      for msg, translated in model_reasoning_messages),
    *action_card_translations,
    *refinement_translations,
    *local_profile_translations,
    *component_center_translations,
    *ui_completion_translations,
    *genesis_conversation_translations,
    *activity_island_translations,
    *((msg, translated, context) for msg, translated in live_commentary_messages
      for context in (None, PROP_TCTX, STUDIO_TCTX)),
    *scene_action_translations,
    *scene_action_phase2_translations,
    *scene_workbench_translations,
    *creative_space_translations,
    ("Install Computer Use Driver", "安装 Computer Use 驱动", OPS_TCTX),
    (
        "Install cua-driver via pip (about 25-40 MB download) to enable "
        "agent computer use: screenshot, mouse and keyboard control",
        "通过 pip 安装 cua-driver(约需下载 25~40 MB)，"
        "为智能助手启用计算机操作能力：截图、鼠标与键盘控制",
        None,
    ),
    (
        "cua-driver installation already in progress",
        "cua-driver 正在安装中",
        OPS_TCTX,
    ),
    ("Agent runtime is unavailable", "智能助手运行时不可用", OPS_TCTX),
    (
        "Installing cua-driver (about 25-40 MB download)…",
        "正在安装 cua-driver(约需下载 25~40 MB)…",
        OPS_TCTX,
    ),
    (
        "Cancelling cua-driver installation…",
        "正在取消 cua-driver 安装…",
        OPS_TCTX,
    ),
    (
        "cua-driver installation cancelled",
        "cua-driver 安装已取消",
        OPS_TCTX,
    ),
    ("Cancel cua-driver Installation", "取消 cua-driver 安装", OPS_TCTX),
    (
        "Stop the active cua-driver download and installation",
        "停止正在进行的 cua-driver 下载与安装",
        OPS_TCTX,
    ),
    (
        "No cua-driver installation is running",
        "当前没有正在进行的 cua-driver 安装",
        OPS_TCTX,
    ),
    ("Computer Use", "计算机操作", None),
    ("cua-driver: %s", "cua-driver：%s", None),
    (
        "cua-driver: installed (unknown version)",
        "cua-driver：已安装(未知版本)",
        None,
    ),
    ("cua-driver: not installed", "cua-driver：未安装", None),
    (
        "Preparing cua-driver installation…",
        "正在准备 cua-driver 安装…",
        None,
    ),
    (
        "Resolving cua-driver dependencies…",
        "正在解析 cua-driver 依赖…",
        None,
    ),
    ("Downloading cua-driver…", "正在下载 cua-driver…", None),
    ("Installing cua-driver…", "正在安装 cua-driver…", None),
    (
        "Verifying cua-driver installation…",
        "正在验证 cua-driver 安装…",
        None,
    ),
    (
        "Cancelling cua-driver installation…",
        "正在取消 cua-driver 安装…",
        None,
    ),
    ("Installation log", "安装日志", None),
    ("InfHeartOS Entry", "InfHeartOS 入口", OPS_TCTX),
    ("Toggle Settings", "切换设置", OPS_TCTX),
    (
        "Open or close the InfHeartOS settings center",
        "打开或关闭 InfHeartOS 设置中心",
        OPS_TCTX,
    ),
    ("InfHeartOS is already opened", "InfHeartOS 已经打开", None),
    ("Input Image", "输入图", PROP_TCTX),
    ("Reference Images", "参考图(可选)", PROP_TCTX),
    ("Prompt", "提示词", PROP_TCTX),
    ("Prompt", "提示词", STUDIO_TCTX),
    ("Size Config", "尺寸设置", PROP_TCTX),
    ("Output Format", "输出格式", PROP_TCTX),
    # The output format dropdown shows only its value; its hover title reads in the Studio context.
    ("Output Format", "输出格式", STUDIO_TCTX),
    ("Auto background", "自动背景", PROP_TCTX),
    ("Opaque", "不透明", PROP_TCTX),
    ("Auto", "自适应", PROP_TCTX),
    ("Disable System Prompt", "禁用系统提示词", PROP_TCTX),
    ("""Some users may have trouble generating images with system prompts enabled.
Disabling system prompts may improve the success rate.
ReRender and Smart Fix will be unavailable in image editing when system prompts are disabled.

You will also need to specify reference images manually.
For example: Move the person from image 1 into image 2.
In edit mode, images are ordered as follows: the main image (current image), the mask image (if any), then the reference images.""",
     """部分用户在启用系统提示词时可能无法正常生成
禁用系统提示词可提高生成成功率
禁用系统提示词后将无法使用图像编辑中的重渲染与智能修复

参考图也需要用户手动指定
如:将图1中的人物移到图2中
需要注意的是在编辑模式的顺序为 主图(当前图片),遮罩图片(如果有的话),参考图片""", None),
    ("Resolution", "分辨率", PROP_TCTX),
    ("UI Pre Scale Factor", "UI 预缩放倍数", PROP_TCTX),
    ("Corner Smoothing", "角点平滑", PROP_TCTX),
    ("Global Corner Radius", "全局圆角", PROP_TCTX),
    ("Scale Studio control, card, panel, and window corner radii", "统一缩放 Studio 控件、卡片、面板和窗口的圆角半径", PROP_TCTX),
    (
        "0-100. 0 keeps circular corners; 45-75 is recommended; higher values increase the continuous-corner radius.",
        "0-100。0 保持圆形圆角；45-75 为推荐范围；更高值会增加连续圆角的视觉半径。",
        PROP_TCTX,
    ),
    ("Corner Smoothing Scope", "角点平滑作用范围", PROP_TCTX),
    (
        "Choose which Studio-drawn surfaces use continuous corners",
        "选择哪些 Studio 自绘界面使用连续圆角",
        PROP_TCTX,
    ),
    ("Common controls", "通用控件", PROP_TCTX),
    (
        "Buttons, inputs, sliders, dropdowns, and shared cards",
        "按钮、输入框、滑块、下拉框和共享卡片",
        PROP_TCTX,
    ),
    ("Studio surfaces", "Studio 自绘界面", PROP_TCTX),
    (
        "Common controls plus connected Studio panels and slot surfaces",
        "通用控件，以及已接入的 Studio 面板和槽位表面",
        PROP_TCTX,
    ),
    ("Settings Density", "设置密度", PROP_TCTX),
    (
        "Choose how much information is visible in the settings center",
        "选择设置中心同屏显示的信息量",
        PROP_TCTX,
    ),
    ("Compact", "紧凑", PROP_TCTX),
    (
        "Show more settings without reducing primary text size",
        "在不缩小主要文字的前提下显示更多设置",
        PROP_TCTX,
    ),
    ("Comfortable", "舒适", PROP_TCTX),
    (
        "Use larger cards and wider spacing",
        "使用更大的设置卡片和更宽的间距",
        PROP_TCTX,
    ),
    ("UI Offset", "UI 偏移", PROP_TCTX),
    ("UI Theme", "UI 主题", PROP_TCTX),
    ("Show Theme Editor", "显示主题编辑器", PROP_TCTX),
    (
        "Show the live theme editor panel in the InfHeartOS viewport",
        "在视口中显示 InfHeartOS 实时主题编辑器",
        PROP_TCTX,
    ),
    ("Show Component Style Gallery", "显示组件样式图库", PROP_TCTX),
    (
        "Show the InfHeartOS component style gallery in the viewport",
        "在视口中显示 InfHeartOS 组件样式图库",
        PROP_TCTX,
    ),
    ("Open Theme Editor", "打开主题编辑器", None),
    ("Open Component Style Gallery", "打开组件样式图库", None),
    ("Classic", "经典", PROP_TCTX),
    ("Forest", "森林", PROP_TCTX),
    ("Glass", "玻璃", PROP_TCTX),
    ("Graphite", "石墨", PROP_TCTX),
    ("Lavender", "薰衣草", PROP_TCTX),
    ("Metal", "金属", PROP_TCTX),
    ("Midnight", "午夜", PROP_TCTX),
    ("Ocean", "海洋", PROP_TCTX),
    ("Sunset", "日落", PROP_TCTX),
    ("Desert", "沙漠", PROP_TCTX),
    ("Sunrise", "日出", PROP_TCTX),
    ("Moonlight", "月光", PROP_TCTX),
    ("Output Cache Directory", "缓存目录", PROP_TCTX),
    ("Open InfHeartOS", "打开 InfHeartOS", None),
    ("Close InfHeartOS", "关闭 InfHeartOS", None),
    ("History", "历史", None),
    ("Output Resolution", "输出分辨率", None),
    ("Out Resolution:", "输出分辨率:", None),
    ("Out Resolution(px):", "输出分辨率(px):", None),
    ("Keep original resolution", "保持原分辨率", None),
    ("Reference Images", "参考图", None),
    ("Input Size", "输入大小", None),
    ("Image size", "图像尺寸", None),
    ("Icon Scale", "图标尺寸", None),
    ("%s Item is currently being generated", "%s 项正在生成中", None),
    ("Please enter the prompt", "请输入提示词", OPS_TCTX),
    ("The image is empty", "图像为空", None),
    ("Image is render result", "图像是渲染结果", None),
    ("Apply AI Edit Image", "应用AI编辑图像", None),
    ("Restore History", "还原历史记录", OPS_TCTX),
    ("Apply AI Edit", "应用AI编辑", OPS_TCTX),
    ("Apply AI Edit", "应用AI编辑", None),
    ("Remove Mask", "删除遮罩", OPS_TCTX),
    ("View Origin Image", "查看原图", OPS_TCTX),
    ("View Generated Image", "查看生成图片", OPS_TCTX),
    ("View Image", "查看图像", OPS_TCTX),
    ("View image", "在当前图像编辑器中显示该图像", None),
    ("Open Image In New Window", "在新窗口打开图像", OPS_TCTX),
    ("Open image in new window", "在新图像编辑器窗口中打开并显示图像", None),
    ("Remove History", "删除历史", OPS_TCTX),
    ("Remove mask image", "从列表中移除此遮罩图像", None),
    ("Mask History", "遮罩历史", None),
    ("Auto (Match Input)", "自动 (匹配输入)", None),
    ("adaptive", "自适应", None),
    ("adaptive", "自适应", PROP_TCTX),
    ("1k resolution", "1k 分辨率", None),
    ("2k resolution", "2k 分辨率", None),
    ("4k resolution", "4k 分辨率", None),
    ("Edit Prompt", "编辑提示词", None),
    ("No image", "无图像", None),
    ("NANO API key not set, Enter it in addon preferences", "NANO Api密钥未设置,请在偏好设置中输入", None),
    ("Enter ai edit prompt or select reference images", "输入AI编辑提示词 或 选择参考图", None),
    ("Start...", "开始...", None),
    ("Progress", "进度", None),
    ("Running completed", "运行完成", None),
    ("Unable to load generated image!", "无法加载生成图像!", None),
    # ("None", "空", None),
    ("Pending", "等待执行", None),
    ("Preparing", "等待中", None),
    ("Running", "生成中", None),
    ("Processing", "后处理中", None),
    ("Completed", "成功完成", None),
    ("Failed", "失败", None),
    ("Canceled", "用户取消", None),
    ("%s reference images", "%s张参考图像", None),
    ("%s mask images", "%s张遮罩图像", None),
    ("Restore AI Edit History", "还原AI编辑历史记录", None),
    ("Smart Fix", "智能修复", OPS_TCTX),
    ("Smart Fix", "智能修复", None),
    ("ReRender Image", "重渲染图像", OPS_TCTX),
    ("Clear All History", "清理所有历史", OPS_TCTX),
    ("Clear All History", "清理所有历史", None),
    ("Are you sure you want to clear all history?", "您确定要清除所有历史记录吗?", ""),
    ("ReRender Image", "重渲染图像", None),
    ("Render", "渲染", OPS_TCTX),
    ("Replace Image", "替换图像", OPS_TCTX),
    ("Replace image with the selected image", "使用所选图像替换物体贴图", None),
    ("Replace Model", "替换模型", OPS_TCTX),
    ("Replace selected objects with imported model", "使用导入的模型替换所选物体", None),
    ("Failed to import model", "导入模型失败", None),
    ("Import File", "导入文件", OPS_TCTX),
    ("Export File", "导出文件", OPS_TCTX),
    ("Copy Image To Clipboard By Path", "按路径复制图像到剪贴板", OPS_TCTX),
    ("Copy File To Clipboard", "复制文件到剪贴板", OPS_TCTX),
    ("Copy the file to the system clipboard, then paste it into chat apps or file managers",
     "将文件复制到系统剪贴板，可直接粘贴到聊天软件或文件管理器", None),
    ("Apply to World", "应用到世界环境", OPS_TCTX),
    ("Failed to load image", "加载图像失败", None),
    ("No valid Image Editor region", "无有效的图像编辑器区域", None),
    ("Copy to clipboard failed", "复制到剪贴板失败", None),
    ("Extract Mesh", "提取网格", OPS_TCTX),
    ("Split by PNG Loose Parts", "按 PNG 松散拆分网格", OPS_TCTX),
    ("Extract Mesh and Split", "提取网格并拆分", OPS_TCTX),
    ("Aspect Ratio", "宽高比", PROP_TCTX),
    ("Image Info", "图片信息", None),
    ("Continue drawing", "继续绘制", "Operator"),
    ("Generation History", "生成历史", None),
    ("No history available at the moment", "暂无历史", None),
    ("Smart Fix - unifying colors, contrast, lighting...", "智能修复 - 统一颜色,对比度,灯光...", None),
    ("During task execution, parameters cannot be modified", "在任务执行过程中，参数不能修改", None),
    ("Generate a new variation with the same prompt and settings", "使用相同的提示和设置生成新的变体", None),
    ("Edit mask", "编辑遮罩", OPS_TCTX),
    ("Copy image to clipboard", "复制图像到剪切板", "Operator"),
    ("Waiting for sign-in...", "等待登录...", ""),
    ("Account Auth Mode", "账户认证模式", ""),
    ("Account", "账户", ""),
    ("Signed in", "已登录", ""),
    ("Credits : %s", "冰糕 : %s", ""),
    ("Sign Out", "登出", "Operator"),
    ("Sign In", "登录", "Operator"),
    ("Service", "服务", ""),
    ("Operating Mode", "运行模式", ""),
    ("Nano Banana API Key", "Nano Banana API密钥", ""),
    ("Dream API Key", "Dream API密钥", ""),
    ("Start downloading updates", "开始下载更新", ""),
    ("Download updates", "下载更新", ""),
    ("Download finished", "下载完成", ""),
    ("Verifying the file", "校验文件中", ""),
    ("Start installing updates", "开始安装更新", ""),
    ("Update completed!", "更新完成!", ""),
    ("Update completed", "已更新完成", ""),
    ("Do you want to restart the program to apply the updates? (Remember to save your files)",
     "是否重启程序以应用更新?(注意保存文件)", ""),
    ("Changelog", "更新日志", ""),
    ("Current version", "当前版本", ""),
    ("Latest version", "最新版本", ""),
    ("Update to %s", "更新到 %s", ""),
    ("A new version is available!", "有新版本可用!", ""),
    ("Check for updates", "检查更新", "Operator"),
    ("Under inspection...", "检查中...", "Operator"),
    ("Error in obtaining updated data", "获取更新数据错误", ""),
    ("No compatible published version", "没有兼容的已发布版本", ""),
    ("Retrieve again", "重新获取", "Operator"),
    ("Fetching...", "获取中...", "Operator"),
    ("No history yet. Use Render first.", "无历史 - 请先进行'渲染'", ""),
    ("Re-rendering with previous settings...", "使用上一次的设置重新渲染...", ""),
    ("Token is empty. Please sign in first.", "Token是空的,请先登录", ""),
    ("Could not save the image", "无法保存图片", ""),
    ("Could not save the reference image", "无法保存参考图片", ""),
    ("Environment Settings", "开发环境设置", None),
    ("Use Development Environment", "使用开发环境", PROP_TCTX),
    ("Use Development Mode", "开启调试模式", PROP_TCTX),
    ("Use Development UI", "使用开发UI", PROP_TCTX),
    ("Debug Native Image Editor", "调试原生图像编辑", PROP_TCTX),
    ("Debug Native Image Editor", "调试原生图像编辑", STUDIO_TCTX),
    (
        "Show image, mask and task diagnostics in Blender's native Image Editor",
        "在 Blender 原生图像编辑器中显示图像、遮罩和任务的调试信息",
        PROP_TCTX,
    ),
    (
        "Show image, mask and task diagnostics in Blender's native Image Editor",
        "在 Blender 原生图像编辑器中显示图像、遮罩和任务的调试信息",
        STUDIO_TCTX,
    ),
    ("Force Show Generation Interface", "强制显示生成界面", PROP_TCTX),
    (
        "Bypass the model list loading screen and show the generation interface for UI debugging",
        "跳过模型列表加载界面，直接显示生成界面以便调试UI",
        PROP_TCTX,
    ),
    ("Dev API Base URL", "开发API", PROP_TCTX),
    ("Tripo staging", "Tripo 测试环境", PROP_TCTX),
    ("Use the selected region's Tripo staging servers and a separate sign-in.", "使用所选站点的 Tripo 测试服务器，并单独登录。", PROP_TCTX),
    ("Dev Login URL", "登录URL", PROP_TCTX),
    ("Dev Token", "Token", PROP_TCTX),
    ("Dev Tripo API Base URL", "Tripo API 地址", PROP_TCTX),
    ("Dev Tripo API Key", "Tripo API Key", PROP_TCTX),
    ("Tripo Region", "Tripo 站点", PROP_TCTX),
    (
        "Tripo site where your account is registered; sign-in, balance and generation use this region's servers",
        "Tripo 账号所在的站点; 登录、余额与生成都使用该站点的服务器",
        PROP_TCTX,
    ),
    ("China (tripo3d.com)", "国内站 (tripo3d.com)", PROP_TCTX),
    ("Accounts registered on developers.tripo3d.com", "在 developers.tripo3d.com 注册的账号", PROP_TCTX),
    ("Global (tripo3d.ai)", "国际站 (tripo3d.ai)", PROP_TCTX),
    ("Accounts registered on developers.tripo3d.ai", "在 developers.tripo3d.ai 注册的账号", PROP_TCTX),
    ("Experimental Features", "试验特性", PROP_TCTX),
    ("Get early access to new tool features (which may be unstable). Restart Blender after enabling.",
     "优先使用工具新特性(可能不稳定), 启用后请重启Blender", None),
    ("InfHeartOS Update Tips", "InfHeartOS 更新提示", ""),
    ("Upload Error Report", "上传错误报告", "Operator"),
    ("Upload Error Report", "上传错误报告", OPS_TCTX),
    ("Collect logs and upload to server", "收集日志并上传到服务器", OPS_TCTX),
    ("Collect logs and upload to server", "收集日志并上传到服务器", ""),
    ("Uploading logs...", "正在上传日志...", ""),
    ("Total image size exceeds the limit of 20MB.", "总图像大小超过20MB限制。", ""),
    ("Credits Refunded", "积分已退回", ""),
    ("Model", "模型", ""),
    ("Folder cannot be written to", "无法写入文件夹", ""),
    ("Retrieve image again completed", "重新拉取图片完成", ""),
    ("Inspection stage error, points not deducted", "检查阶段错误,未扣除积分", ""),
    ("Generation failed, points not deducted", "生成失败,未扣除积分", ""),
    ("Please check your prompt words&reference pictures", "请检查您的提示词&参考图", ""),
    ("Generating...", "生成中...", ""),
    ("Image Edit (AI)", "图像编辑(AI)", OPS_TCTX),
    ("Open the first image texture from the active object's materials in AI image editor.",
     "在AI图像编辑器中打开活动物体材质中的首个图像纹理。", None),
    ("Image Edit (Post)", "图像编辑(后期)", OPS_TCTX),
    (
        "Color grade and composite in the image editor (from object material or file)",
        "在图像编辑器中进行调色与后期合成(从物体材质或文件)",
        None,
    ),
    ("Manual Remove BG", "手动删除背景", OPS_TCTX),
    (
        "Chroma key in a dedicated compositor window; render transparent PNG on apply",
        "在独立合成窗口中色键抠像；应用时输出透明 PNG",
        OPS_TCTX,
    ),
    ("Image Edit (Chroma Key)", "图像编辑(色键抠像)", OPS_TCTX),
    ("Apply Chroma Key", "应用色键", OPS_TCTX),
    ("Pick Key Color", "吸取抠像颜色", OPS_TCTX),
    ("Sample a color from the screen into key color", "从屏幕取样到抠像颜色", OPS_TCTX),
    ("Color Grade (Colorista)", "调色(Colorista)", OPS_TCTX),
    ("Color Grade (Colorista)", "调色(Colorista)", None),
    ("Material -> Clipboard", "材质->剪切板", OPS_TCTX),
    (
        "Copy material image to clipboard",
        "复制材质图像到剪贴板",
        None,
    ),
    ("No active object", "没有活动物体", None),
    ("No image texture found in materials", "无法在材质中找到图像纹理", None),
    ("Could not resolve image file path", "无法解析图像文件路径", None),
    ('Copied "%s" to clipboard', "已将「%s」复制到剪贴板", None),
    ("Apply & Render", "应用并渲染", OPS_TCTX),
    ("Cancel", "取消", OPS_TCTX),
    ("Color Grade", "调色", PANEL_TCTX),
    ("Chroma Key", "色键抠像", PANEL_TCTX),
    ("InfHeartOS Chroma", "InfHeartOS 色键", PANEL_TCTX),
    ("Chroma key properties unavailable", "色键参数不可用", PANEL_TCTX),
    ("Key Color", "抠像颜色", PROP_TCTX),
    ("Color Key", "色度抠像 (Color Key)", PANEL_TCTX),
    ("Distance Matte", "色距抠像 (Distance)", PANEL_TCTX),
    ("Hue Tolerance", "色相容差", PROP_TCTX),
    ("Saturation Tolerance", "饱和度容差", PROP_TCTX),
    ("Value Tolerance", "明度容差", PROP_TCTX),
    ("Distance Tolerance", "色距容差", PROP_TCTX),
    ("Distance Falloff", "色距衰减", PROP_TCTX),
    ("Distance Color Space", "色距色彩空间", PROP_TCTX),
    ("YCbCr", "YCbCr", PROP_TCTX),
    ("Tolerance", "容差", PROP_TCTX),
    ("Softness", "柔化", PROP_TCTX),
    ("Color Grade", "调色", None),
    ("Color Calibration", "色彩校准", None),
    ("Color Calibration", "色彩校准", OPS_TCTX),
    ("Move Draw Image Layer (Y)", "绘制图层 Y 移动", OPS_TCTX),
    (
        "Move draw image plane along world Y: up/down to next layer, or to top/bottom among layers",
        "沿世界 Y 轴移动绘制图片平面：上下移动到相邻图层中点，或置顶/置底",
        None,
    ),
    ("Direction", "方向", OPS_TCTX),
    ("Move Up", "上移一层", OPS_TCTX),
    ("Move Down", "下移一层", OPS_TCTX),
    ("Move Up", "上移一层", None),
    ("Move Down", "下移一层", None),
    ("Top", "顶层", OPS_TCTX),
    ("Bottom", "底层", OPS_TCTX),
    ("Move to next upper layer on world Y", "移动到世界 Y 轴上一层", None),
    ("Move to next lower layer on world Y", "移动到世界 Y 轴下一层", None),
    ("Move to top layer among draw-image layers", "移动到绘制图层顶层", None),
    ("Move to bottom layer among draw-image layers", "移动到绘制图层底层", None),
    ("Flip Draw Image", "翻转画板图像", OPS_TCTX),
    (
        "Flip active draw image pixels horizontally or vertically",
        "将活动画板图像像素按水平或垂直方向翻转",
        None,
    ),
    ("Pack Objects by View", "按视图紧凑排布", OPS_TCTX),
    ("Pack Objects by View", "按视图紧凑排布", None),
    ("Pack Mode", "排布模式", OPS_TCTX),
    ("Pack Mode", "排布模式", None),
    ("Horizontal Pack", "横向紧贴", OPS_TCTX),
    ("Horizontal Pack", "横向紧贴", None),
    ("Vertical Pack", "纵向紧贴", OPS_TCTX),
    ("Vertical Pack", "纵向紧贴", None),
    ("Grid Pack", "方格排布", OPS_TCTX),
    ("Grid Pack", "方格排布", None),
    ("Pack tightly along screen horizontal axis", "沿屏幕水平方向首尾紧贴排布", OPS_TCTX),
    ("Pack tightly along screen horizontal axis", "沿屏幕水平方向首尾紧贴排布", None),
    ("Pack tightly along screen vertical axis", "沿屏幕垂直方向首尾紧贴排布", OPS_TCTX),
    ("Pack tightly along screen vertical axis", "沿屏幕垂直方向首尾紧贴排布", None),
    ("Pack into a near-square grid with no gaps", "排成近正方形方格，无间隔", OPS_TCTX),
    ("Pack into a near-square grid with no gaps", "排成近正方形方格，无间隔", None),
    ("Cross Axis Align", "交叉轴对齐", OPS_TCTX),
    ("Cross Axis Align", "交叉轴对齐", None),
    ("Top Left", "左上角", OPS_TCTX),
    ("Top Left", "左上角", None),
    (
        "Align to the top-left of the selection bounds in screen space",
        "对齐到选区包围盒在屏幕上的左上角",
        OPS_TCTX,
    ),
    (
        "Align to the top-left of the selection bounds in screen space",
        "对齐到选区包围盒在屏幕上的左上角",
        None,
    ),
    (
        "Align objects on the perpendicular screen axis before packing in a row or column",
        "横/纵排布前，先在垂直于排布方向的屏幕轴上对齐",
        OPS_TCTX,
    ),
    (
        "Align objects on the perpendicular screen axis before packing in a row or column",
        "横/纵排布前，先在垂直于排布方向的屏幕轴上对齐",
        None,
    ),
    ("None", "无", OPS_TCTX),
    ("None", "无", None),
    ("Skip cross-axis alignment", "跳过交叉轴对齐", OPS_TCTX),
    ("Skip cross-axis alignment", "跳过交叉轴对齐", None),
    ("Min", "最小值", OPS_TCTX),
    ("Min", "最小值", None),
    ("Center", "中心", OPS_TCTX),
    ("Center", "中心", None),
    ("Max", "最大值", OPS_TCTX),
    ("Max", "最大值", None),
    ("Align to Min Point", "对齐到最小点", OPS_TCTX),
    ("Align to Min Point", "对齐到最小点", None),
    ("Center Align", "居中对齐", OPS_TCTX),
    ("Center Align", "居中对齐", None),
    ("Align to Max Point", "对齐到最大点", OPS_TCTX),
    ("Align to Max Point", "对齐到最大点", None),
    ("Color Calibration", "色彩校准", "Operator"),
    ("Generate Model (AI)", "生成模型(AI)", OPS_TCTX),
    (
        "Generate 3D model from the active object's material image using the service default model",
        "使用服务默认模型从活动物体材质图像生成 3D 模型",
        None,
    ),
    ("Generate Model is only supported in Account mode", "生成模型仅支持稳定通道,请登录后使用", None),
    ("Failed to compress image", "图片压缩失败", None),
    ("Failed to submit the model generation task", "提交生成模型任务失败", None),
    ("Generate model task submitted", "生成模型任务已提交", None),
    (
        "Fill pixels of the first material image texture with a solid color",
        "将活动物体材质中首个图像纹理的像素填充为纯色",
        None,
    ),
    ("Remove background from canvas image", "移除画板图像背景", None),
    ("Apply canvas image as HDRI to world environment", "将画板图像作为 HDRI 应用到世界环境", None),
    ("Model generation tasks submitted: %d", "已提交生成模型任务: %d", None),
    ("Skipped objects: %d", "已跳过对象: %d", None),
    ("Remove background tool is unavailable", "移除背景工具不可用", None),
    ("InfHeartOS is unavailable", "InfHeartOS 不可用", None),
    ("No active draw image object", "没有可用的画板对象", None),
    ("Submitted remove background for %d objects", "已提交 %d 个对象的移除背景任务", None),
    ("Clipboard has no image or paste failed", "剪贴板没有图像或粘贴失败", None),
    ("No objects imported", "未导入任何对象", None),
    ("Failed to split disconnected PNG regions on all target objects", "所有目标对象均未能完成 PNG 松散拆分", None),
    ("No alpha Image Texture found in the material", "无法在材质中找到 alpha Image Texture", None),
    ("Mesh extraction failed on all target objects, see system console", "所有目标对象均未能提取网格，请查看控制台", None),
    ("Split by PNG completed: %d succeeded, %d skipped", "PNG 松散拆分完成：成功 %d，跳过 %d", None),
    ("Extract and split completed: %d succeeded, %d skipped", "提取并拆分完成：成功 %d，跳过 %d", None),
    ("Remove background failed", "移除背景失败", None),
    ("Remove background cancelled", "移除背景已取消", None),
    ("Remove background finished with no output image", "移除背景完成，但没有输出图像", None),
    ("Remove background output file not found", "移除背景输出文件不存在", None),
    ("Reference image not found", "无法找到参考图像", None),
    ("Could not save the mask image", "无法保存遮罩图像", None),
    ("No image in editor", "编辑器中没有图像", None),
    ("No image window", "没有图像窗口", None),
    ("No image area", "没有图像区域", None),
    ("Remove Background", "移除背景", OPS_TCTX),
    ("Remove BG", "移除背景", OPS_TCTX),
    ("Horizontal Flip", "水平翻转", OPS_TCTX),
    ("Vertical Flip", "垂直翻转", OPS_TCTX),
    ("Merge Canvases", "合并画板", OPS_TCTX),
    ("Merge selected canvases into one canvas by relative position", "按相对位置将选中画板合并为一个新画板", None),
    ("Send to Reference", "发送到参考图", OPS_TCTX),
    ("Send selected canvas to reference list", "将选中画板发送到参考图", None),
    ("Nothing sent to references", "未发送到参考图", None),
    ("Sent %d to references", "已发送 %d 张到参考图", None),
    ("Already in reference images: %s", "已在参考图: %s", None),
    ("Skipped: %d", "已跳过: %d", None),
    ("Selected canvases are not on the same orientation plane", "选中的画板朝向不一致，无法合并", None),
    ("Objects with mismatched orientations: %s", "朝向不一致的物体: %s", None),
    ("Canvas rotation must be in 90-degree increments for merge", "合并画板时旋转角需为 90 度整数倍", None),
    ("Failed to merge canvas images", "合并画板图像失败", None),
    ("Complete adjustment (apply and render)", "完成调整(应用并渲染)", None),
    ("Cancel adjustment", "取消调整", None),
    ("History item has no task spec", "历史记录缺少任务规格", None),
    ("This history item type does not support restoring parameters", "当前历史记录类型不支持参数恢复", None),
    ("History model is unavailable in current mode", "历史任务使用的模型当前不可用", None),
    ("Some reference files are missing", "部分参考文件已丢失", None),
    ("History task resubmitted", "历史任务已重新提交", None),
    ("Drop not supported", "此处不支持投放", None),
    ("Use a reference or attachment area for this asset", "请将此类素材拖入参考区或附件区", None),
    ("Replace asset", "替换资产", None),
    ("Create in scene", "添加到场景", None),
    ("Asset drop failed", "资产投放失败", None),
    ("Drag asset", "拖动资产", None),
    ("Empty objects have no image to capture", "空物体没有可截取的图像", None),
    ("Model contains no visible geometry for an image reference", "模型没有可用于图像参考的几何体", None),
    ("Model source is unavailable", "模型来源不可用", None),
    ("Model contains no objects", "模型文件中没有物体", None),
    ("Model group (%d objects)", "模型组合（%d 个对象）", None),
    ("Group: %d assets", "整体：%d 个资产", None),
    ("Shift: drag selection", "Shift：拖动选中整体", None),
    ("Drag active asset; hold Shift to drag the selection as a group", "拖动活动资产；按住 Shift 将选中资产作为整体拖动", None),
    ("Capture view as reference", "当前视角转为参考图", None),
    ("Capture view and replace", "当前视角截图并替换", None),
    ("Capture view and insert", "当前视角截图并插入", None),
    ("Model preview requires a 3D viewport", "模型参考图需要三维视图", None),
    ("Model preview requires the EEVEE render engine", "模型参考图需要 EEVEE 渲染引擎", None),
    ("Model contains no visible geometry", "模型没有可见几何体", None),
    ("Another render is in progress", "已有渲染任务正在运行", None),
    ("Failed to capture model preview", "模型参考图生成失败", None),
    ("Generation history", "生成记录", None),
    ("Assets", "资产", None),
    ("Save to assets", "保存到资产", None),
    ("Importing assets...", "正在导入资产...", None),
    ("Saved to assets", "已保存到资产", None),
    ("No assets yet", "暂无资产", None),
    ("Uploaded", "上传", None),
    ("Generated", "生成", None),
    ("Scene", "场景", None),
    ("Camera", "相机", None),
    ("Asset file not found", "找不到资产文件", None),
    ("Asset source is unavailable", "资产来源不可用", None),
    ("Use a GLB model with embedded textures and buffers", "请使用内嵌纹理和数据的 GLB 模型", None),
    ("Unable to read the glTF model", "无法读取 glTF 模型", None),
    ("Unsupported asset source", "不支持此资产来源", None),
    ("Unsupported dragged asset type", "不支持此拖拽资产类型", None),
    ("Dragged asset type does not match its file", "拖拽资产类型与文件不匹配", None),
    ("Invalid asset payload", "资产拖拽数据无效", None),
    ("Target object no longer exists", "目标对象已不存在", None),
    ("This asset type is not compatible with the target", "此资产类型与目标不兼容", None),
    ("Source object no longer exists", "源对象已不存在", None),
    ("Source file no longer exists", "源文件已不存在", None),
    ("Asset export did not create a file", "资产导出未生成文件", None),
    ("Image has no readable pixels", "图像没有可读取的像素", None),
    ("Model contains no geometry", "模型不包含几何体", None),
    ("Failed to export model", "模型导出失败", None),
    ("A render is already running", "已有渲染任务正在运行", None),
    ("Failed to capture camera", "相机截图失败", None),
    ("Camera capture requires a 3D viewport", "相机截图需要三维视图", None),
    ("Asset export must run on Blender's main thread", "资产导出必须在 Blender 主线程执行", None),
    ("Source object is no longer a compatible asset", "源对象已不是兼容的资产", None),
    ("This asset type cannot be exported", "此资产类型无法导出", None),
    ("Cannot replace a canvas with zero dimensions", "无法替换尺寸为零的画板", None),
    ("Source media could not be decoded", "无法解码源媒体文件", None),
    ("Model contains no mesh geometry", "模型不包含网格几何体", None),
    ("Failed to combine imported model", "无法合并导入的模型", None),
    ("This object cannot be replaced", "此对象无法替换", None),
    ("Failed to import asset", "资产导入失败", None),
    ("Drop Asset", "投放资产", OPS_TCTX),
    ("Place an asset in the scene or replace compatible content", "将资产放入场景或替换兼容的内容", None),
    ("Import into InfHeartOS", "导入到 InfHeartOS", OPS_TCTX),
    ("Import into InfHeartOS", "导入到 InfHeartOS", None),
    ("Drop files into the scene, references, or Agent Mode attachments", "将文件投放到场景、参考区或 AGENT 附件", None),
    ("External asset drop failed", "外部资产投放失败", None),
    ("Unsupported external asset", "不支持此外部资产格式", None),
    ("No files were dropped", "没有投放文件", None),
    ("Another asset drag is in progress", "已有资产正在拖动", None),
    ("Some assets cannot be placed in the scene", "所选资产中有无法放入场景的类型", None),
    ("{count} assets cannot be placed in the scene and are skipped", "{count} 个资产无法放入场景，已跳过", None),
    ("Asset batch transfer failed", "资产批量投放失败", None),
    ("Failed to preserve imported model orientation", "无法保留导入模型的朝向", None),
    ("Some assets are incompatible or the reference limit is reached", "部分资产不兼容，或参考数量已达上限", None),
    ("Not enough reference slots for {count} assets", "参考区剩余位置不足以接收 {count} 项资产", None),
    ("Insert {count} references", "插入 {count} 项引用", None),
    ("Move {count} assets", "移动 {count} 项资产", None),
    ("Add {count} references", "添加 {count} 项参考", None),
    (" (of which {count} were converted to screenshots)", "（其中 {count} 项转为截图）", None),
    ("Capture video frame and replace", "截取视频画面并替换", None),
    ("Capture video frame as reference", "截取视频画面作为参考", None),
    ("Video preview is unavailable", "无法生成视频预览", None),
    ("Attachment preview is unavailable", "附件预览不可用", None),
    ("Add attachments", "添加附件", None),
    ("Scene snapshot: %s", "场景快照：%s", None),
    ("Scene snapshot: {name}", "场景快照：{name}", None),
    ("From asset library", "来自资产库", None),
    ("Original file", "原始文件", None),
    ("@Attachment", "@附件", None),
    ("Missing attachment", "附件已失效", None),
    ("Missing attachment reference", "存在失效的附件引用", None),
    ("Reference an attachment", "引用附件", None),
    ("No matching attachments", "没有匹配的附件", None),
    ("Remove or replace missing attachment references before sending", "请先删除或替换失效的附件引用，再发送", None),
    ("Preview unavailable; original model is attached", "预览暂不可用；模型文件已保留", None),
    ("Original model with an image preview", "模型文件，附带图像预览", None),
    ("Attach and reference", "添加附件并插入引用", None),
    ("An attachment file is unavailable. Remove or replace it before sending.", "有附件文件不可用，请先删除或替换该附件，再发送。", None),
    ("Go to beginning", "回到开头", None),
    ("Previous frame", "上一帧", None),
    ("Next frame", "下一帧", None),
    ("Play video", "播放视频", None),
    ("Pause video", "暂停视频", None),
    ("Click or drag to seek and pause.", "点击或拖动定位并暂停。", None),
    ('Resource group', '资源组', None),
    ('Resource group · %d items', '资源组 · %d 项', None),
    ('Resource group: %d assets', '资源组：%d 项资产', None),
    ('%d items', '%d 项', None),
    ('Expand group', '展开资源组', None),
    ('Loading group members...', '正在加载组内资源…', None),
    ('Import assets', '导入资产', None),
    ('Create resource group', '创建资源组', None),
    ('Capture resource group as one reference', '将资源组整体转为一张参考图', None),
    ('This reference slot does not support resource groups', '此参考位不支持资源组', None),
    ('Drag %d assets', '拖动 %d 项资产', None),
    ('Shift: group selection', 'Shift：将选中资源作为整体', None),
    ('Drag selected assets; hold Shift to drag them as one resource group', '拖动选中资产；按住 Shift 作为一个资源组拖动', None),
    ('Another video is playing', '另一视频正在播放', None),
    ('Video unavailable; select to retry', '视频不可用；选中后可重试', None),
    ('Loading video...', '正在加载视频…', None),
    ('Previewing (muted)', '正在预览（静音）', None),
    ('Previewing', '正在预览', None),
    ('Double-click to inspect resource group', '双击查看资源组', None),
    ('Retry video', '重试播放', None),
    ('Unmute video', '取消静音', None),
    ('Mute video', '静音', None),
    ('Video unavailable', '视频不可用', None),
    ('Video ended', '播放结束', None),
    ('Playing', '播放中', None),
    ('Click play to retry.', '点击播放重试。', None),
    ('Resource group contains no visible content for an image reference', '资源组没有可用于图像参考的可见内容', None),
    ('Invalid resource group member path', '资源组成员路径无效', None),
    ('Resource group contains too many files', '资源组文件数量过多', None),
    ('Invalid or duplicate resource group member', '资源组成员无效或重复', None),
    ('Resource group directories must be implicit', '资源组目录结构无效', None),
    ('Resource group exceeds the extraction size limit', '资源组解包大小超过限制', None),
    ('Resource group manifest is missing or too large', '资源组清单缺失或过大', None),
    ('Unsupported resource group version', '不支持此资源组版本', None),
    ('Invalid resource group member count', '资源组成员数量无效', None),
    ('Invalid resource group label', '资源组名称无效', None),
    ('Resource group member file is missing', '资源组成员文件丢失', None),
    ('Resource group member path case does not match', '资源组成员路径大小写不匹配', None),
    ('Invalid resource group media type', '资源组成员类型无效', None),
    ('Invalid resource group member label', '资源组成员名称无效', None),
    ('Invalid resource group transform', '资源组空间变换数据无效', None),
    ('Invalid resource group hierarchy', '资源组层级数据无效', None),
    ('Invalid resource group video frame', '资源组视频帧数据无效', None),
    ('Invalid resource group video time', '资源组视频时间无效', None),
    ('Invalid resource group model structure', '资源组模型结构无效', None),
    ('Resource group exceeds the archive size limit', '资源组文件大小超过限制', None),
    ('Resource group source is not a file', '资源组来源文件不可用', None),
    ('Invalid resource group member selection', '资源组成员选择无效', None),
    ('Invalid resource group member index', '资源组成员索引无效', None),
    ('Empty node: {name}', '空节点：{name}', None),
    ('Loading preview...', '正在加载预览…', None),
    ('Preview unavailable', '预览不可用', None),
    ('As resource group', '作为资源组', None),
    ('Failed to capture resource group preview', '资源组预览生成失败', None),
    ('Resource groups are nested too deeply', '资源组嵌套层级过多', None),
    ('Resource group nesting is too deep', '资源组嵌套层级过多', None),
    ('Resource group contains too many assets', '资源组包含的资产过多', None),
    ('Resource group contains no assets', '资源组中没有资产', None),
    ('Audio assets cannot be placed in the scene', '音频资产无法放入场景', None),
    ('Resource group video frame is unavailable', '资源组的视频定帧不可用', None),
    ('Invalid resource group archive', '资源组文件无效', None),
    ('Invalid resource group model dependencies', '资源组的模型依赖文件无效', None),
    ('glTF source JSON exceeds the size limit', 'glTF 模型描述文件超过大小限制', None),
    ('Resource group nesting exceeds the depth limit', '资源组嵌套层级超过限制', None),
    ('glTF resource must be a local relative file', 'glTF 依赖必须是本地相对路径文件', None),
    ('Resource group contains too many resources', '资源组包含的资源过多', None),
    ('Attachment is not a file', '附件不是文件', None),
    ('Stored attachment content has changed', '保存的附件内容已改变', None),
    ('Invalid glTF model', 'glTF 模型无效', None),
    ('Invalid glTF resources', 'glTF 依赖资源无效', None),
    ('Invalid glTF resource', 'glTF 依赖资源无效', None),
    ('glTF resource is outside the attachment', 'glTF 依赖文件不在附件目录内', None),
    ('The suggestion conversation is no longer available', '建议所属的对话已失效', None),
    ('This suggestion has no executable request', '这条建议没有可执行的请求', None),
    ('Finish the pending review before using this suggestion', '请先完成当前审核，再执行建议', None),
    ('Suggestion sent', '建议已发送，开始执行', None),
    ('Suggestion queued', '建议已排队，当前任务结束后执行', None),
    ('Suggestion could not be sent', '建议未能发送，请检查模型配置或任务状态', None),
    ("Message could not be sent. Your draft has been kept.", "消息未能发送，草稿已保留。", STUDIO_TCTX),
    ('Running suggestion', '正在执行建议', None),
    ('Suggestion preparation opened', '已打开准备面板，请确认生成设置', None),
    ('Preparation opened', '已打开准备', None),
    ('This suggestion is unavailable', '这条建议已不可用', None),
    ('This suggestion cannot run right now', '当前无法执行这条建议', None),
    ('Object actions are unavailable', '对象行动暂不可用', None),
    ('Export cancelled', '已取消导出', None),
    ('Sent', '已发送', None),
    ('Reopen this conversation to refresh the older suggestion', '请重新打开对话以更新旧版建议', None),
    ('The source asset of this suggestion is unavailable', '这条建议的来源素材已不可用', None),
    *display_adaptation_translations,
    *preferences_translations,
    *unified_settings_translations,
    *edit_image_translations,
    *error_translations,
    *studio_panel_translations,
    *task_translations,
    *generation_translations,
    *privacy_translations,
    *reference_thumbnail_display_translations,
    *sequencer_translations,
    *image_plane_translations,
    *place_tool_translations,
    *scatter_tool_translations,
    *studio_context_menu_translations,
    *studio_audio_translations,
    *board_translations,
    *agent_provider_translations,
    *debug_ui_translations,
    *agent_translations,
    *role_translations,
    *agent_workflow_auto_translations,
    *coding_tool_translations,
    *prompt_optimizer_translations,
    *prompt_example_translations,
    *notification_translations,
    *((msg, translated, ASSET_ARRANGEMENT_TCTX)
      for msg, translated in asset_arrangement_context_messages),
    *((msg, translated, context) for msg, translated in (*scene_drop_messages, *asset_arrangement_messages, *error_report_messages)
      for context in (None, PROP_TCTX, STUDIO_TCTX, OPS_TCTX)),
    *((msg, translated, context) for msg, translated in
      (*customization_messages, *customization_settings_messages, *character_commentary_messages, *character_voice_messages, *card_library_messages, *card_runtime_messages,
       *card_context_messages, *card_context_ui_messages, *card_presets_messages,
       *card_pool_messages, *card_drop_flow_messages, *card_continuity_messages,
       *card_spending_messages, *card_spending_ui_messages, *card_delivery_messages, *card_asset_roles_messages, *card_activity_messages, *history_asset_messages, *asset_preparation_messages, *history_card_action_messages, *online_history_selection_messages, *local_reference_messages, *reference_workflow_messages, *image_workspace_messages, *training_messages, *training_v2_messages, *training_v5_messages, *training_v9_messages, *training_v10_messages, *training_v11_messages, *training_v12_messages, *training_native_messages, *training_native_ui_messages)
      for context in (None, PROP_TCTX, STUDIO_TCTX)),
    *((message, translated, context) for message, translated in (*hero_card_ux_messages, *hero_companion_messages, *hero_profile_complete_messages, *companion_complete_messages, *hero_task_messages, *squad_collaboration_messages, *card_task_gateway_messages, *inbox_messages, *online_update_messages, *feedback_messages, *asset_bench_messages, *model_service_messages, *conversation_history_messages, *start_page_messages, *media_preview_messages)
      for context in (None, PROP_TCTX, STUDIO_TCTX)),
)


translations = (*translations, *((source, target, context) for source, target in asset_label_messages
    for context in (None, "", STUDIO_TCTX, "AssetLibraryTags")),
    ("Subject", "主体", "AssetLibraryTags"),
    ("Colors", "色彩", "AssetLibraryTags"),
    ("Next", "下一步", "AssetLibraryTags"))

translations += (("Assets", "资产", "AssetLibrary"),)

translations += (('Layout', '版式', 'AssetLibrary'),)

translations += (('Change', '更改', 'AssetLibrary'), ('Clear', '清除', 'AssetLibrary'), ('Refresh', '刷新', 'AssetLibrary'))

translations += tuple((row[0], row[1], context) for row in proofreading_messages
                      for context in (None, STUDIO_TCTX, PROP_TCTX))

_existing_source_labels = {(row[2] if len(row) > 2 else None, row[0]) for row in translations}
translations += tuple((source, target, context) for source, target in source_label_messages
                      for context in (None, "", "Operator", OPS_TCTX, PANEL_TCTX, PROP_TCTX, SEQ_OPS_TCTX, STUDIO_TCTX)
                      if (context, source) not in _existing_source_labels)

translations += tuple((row[0], row[1], "ThemeCollection") for row in theme_collection_messages)
translations += tuple((row[0], row[1], context) for row in theme_collection_messages
                      if row[0] in {"Theme generation", "Collections"}
                      for context in (None, STUDIO_TCTX, "AssetLibrary"))

translations += tuple((row[0], row[1], context) for row in asset_lifecycle_messages
                      for context in (None, "", STUDIO_TCTX, "AssetLibrary"))

_preview_existing = {(row[2] if len(row) > 2 else None, row[0]) for row in translations}
translations += tuple((row[0], row[1], context) for row in preview_performance_messages
                      for context in (None, "", STUDIO_TCTX, "AssetLibrary", "BlenderAIStudioPropTCTX")
                      if (context, row[0]) not in _preview_existing)
translations += tuple((row[0], row[1], "AssetPreview") for row in preview_quality_messages)

translations += tuple((row[0], row[1], context) for row in asset_naming_messages
                      for context in (None, "", STUDIO_TCTX, "BlenderAIStudioPropTCTX"))

translations += tuple((row[0], row[1], context) for row in service_region_messages
                      for context in (None, "", STUDIO_TCTX, "BlenderAIStudioPropTCTX"))

# Studio and preference contexts only: short labels such as "Simple" must not
# replace Blender's own translations in the default context.
translations += tuple((row[0], row[1], context) for row in novice_declutter_messages
                      for context in (STUDIO_TCTX, PROP_TCTX))

# The Agent's action vocabulary and viewport marks, Studio and preference
# contexts only, like the declutter labels above.
translations += tuple((row[0], row[1], context) for row in agent_visibility_messages
                      for context in (STUDIO_TCTX, PROP_TCTX))

# Guide cards, footprints and guide chips keep their own context: "Next" reads
# "next page" in the Studio context.
translations += tuple((row[0], row[1], AGENT_GUIDE_TCTX) for row in agent_guide_messages)

# Task states keep their own context too: "Planning" is a behavior slider and
# "In progress" a training course in the Studio context.
translations += tuple((row[0], row[1], TASK_STATUS_TCTX) for row in task_status_messages)
translations += tuple((row[0], row[1], SQUAD_MODE_TCTX) for row in squad_mode_messages)
translations += tuple((row[0], row[1], SKILLS_TCTX) for row in skill_messages)
translations += tuple((row[0], row[1], TRAINING_STATUS_TCTX) for row in training_status_messages)

# Object rail, sampling and action-result copy, Studio and preference contexts
# only, like the declutter labels above.
translations += tuple((row[0], row[1], context) for row in local_recognition_ux_messages
                      for context in (STUDIO_TCTX, PROP_TCTX))
# The discovery panel, its AI viewer and marker copy, in the same contexts.
translations += tuple((row[0], row[1], context) for row in focus_discovery_messages
                      for context in (STUDIO_TCTX, PROP_TCTX))
# Placement, drops, arrangement and scatter guidance; the scatter help switch's
# description also reads in the default context its property uses.
translations += tuple((row[0], row[1], context) for row in scene_placement_messages
                      for context in (STUDIO_TCTX, PROP_TCTX, OPS_TCTX))
translations += tuple((row[0], row[1], None) for row in scene_placement_messages
                      if row[0] in scene_placement_default_context)
# Master Move, its moves and AI suggestions, in the same contexts.
translations += tuple((row[0], row[1], context) for row in master_move_messages
                      for context in (STUDIO_TCTX, PROP_TCTX))
# The wallet, usage plan, servers, HUD battery and Aurora; her preferences read in the property context.
translations += tuple((row[0], row[1], context) for row in account_wallet_messages
                      for context in (STUDIO_TCTX, PROP_TCTX))
# Rail and toolbar menus, the Agent toolbar and Agent configuration; property text reads in the default context.
translations += tuple((row[0], row[1], context) for row in ui_polish_messages
                      for context in (None, STUDIO_TCTX, PROP_TCTX))
# Studio modes, the Common page's Agent rows, custom instructions and settings search; preferences read in the property context.
translations += tuple((row[0], row[1], context) for row in studio_modes_messages
                      for context in (None, STUDIO_TCTX, PROP_TCTX))
translations += tuple((row[0], row[1], context) for row in environment_generation_messages
                      for context in (None, STUDIO_TCTX))

translations += tuple((row[0], row[1], context) for row in window_data_messages
                      for context in (None, STUDIO_TCTX, OPS_TCTX))

# Property labels name their context; keep the wording they showed in the default context. Rows only
# fill a property-context gap, so an existing property-context translation stays.
_property_existing = {(row[2] if len(row) > 2 else None, row[0]) for row in translations}
translations += tuple((row[0], row[1], PROP_TCTX) for row in property_context_messages
                      if row[1] and (PROP_TCTX, row[0]) not in _property_existing)
# Blender reads descriptions in its default context only; copy the add-on's wording there where it is missing.
_default_existing = {row[0] for row in translations if (row[2] if len(row) > 2 else None) in (None, "", "*")}
translations += tuple((row[0], row[1], None) for row in tooltip_messages
                      if row[1] and row[0] not in _default_existing)

# BEGIN PROOFREAD TRANSLATIONS
_proofread_updates = {(None, 'Active'): '活动项',
 (None, 'Align'): '对齐',
 (None, 'Align to 3D cursor'): '对齐到 3D 游标',
 (None, 'Align to active object'): '对齐到活动物体',
 (None, 'Align to world origin'): '对齐到世界原点',
 (None, 'Align bounding boxes'): '对齐包围盒',
 (None, 'Distribute'): '分布',
 (None, 'Even spacing along an axis'): '沿轴等间距分布',
 (None, 'World'): '世界',
 ('BlenderAIStudioPropTCTX', 'X'): 'X',
 ('BlenderAIStudioPropTCTX', 'Y'): 'Y',
 ('BlenderAIStudioPropTCTX', 'Z'): 'Z',
 ('BlenderAIStudioPropTCTX', 'Sort axis'): '排序轴',
 (None, 'Interval for adjustment mode'): '调整模式的间距',
 ('BlenderAIStudioPropTCTX', 'Spacing'): '间距',
 (None, 'Align Mode'): '对齐模式',
 (None, 'Down'): '向下',
 (None, 'Bottom Left'): '左下',
 (None, 'Top Left'): '左上',
 (None, 'Bottom Right'): '右下',
 (None, 'Top Right'): '右上',
 (None, 'Up'): '向上',
 ('BlenderAIStudioPropTCTX', 'Allow Once'): '仅允许一次',
 ('BlenderAIStudioPropTCTX', 'Always Allow'): '始终允许',
 (None, 'Approve matching requests in the current Agent session'): '批准当前 Agent 会话中符合条件的请求',
 (None, 'Approve only this generation request'): '仅批准本次生成请求',
 ('BlenderAIStudioPropTCTX', 'Authorization'): '授权',
 (None, 'Choose how long this generation permission remains valid'): '选择本次生成权限的有效期限',
 (None, 'Save a matching permission rule for future sessions'): '保存匹配的权限规则，以供后续会话使用',
 ('BlenderAIStudioPropTCTX', 'This Session'): '本次会话',
 (None, 'Replace all models for this provider with the latest API models'): '用 API 提供的最新模型替换此服务商的全部模型',
 (None, "Could not save the image"): '无法保存图像',
 (None, "Could not save the reference image"): '无法保存参考图像',
 (None, "No history yet. Use Render first."): '暂无历史记录，请先使用渲染功能。',
 (None, 'Re-rendering with previous settings...'): '正在使用上次设置重新渲染...',
 ('BlenderAIStudioPropTCTX', 'Document Workspace'): '文档工作区',
 ('BlenderAIStudioPropTCTX', 'Document ID'): '文档 ID',
 ('BlenderAIStudioPropTCTX', 'Document Revision'): '文档修订版本',
 ('BlenderAIStudioPropTCTX', 'Output Directory'): '输出目录',
 ('BlenderAIStudioPropTCTX', 'Image Path'): '图像路径',
 (None, 'Image not found'): '未找到图像',
 (None, 'Flip image horizontally on local X axis'): '沿局部 X 轴水平翻转图像',
 (None, 'Flip image vertically on local Z axis'): '沿局部 Z 轴垂直翻转图像',
 ('BlenderAIStudioPropTCTX', 'Horizontal Flip'): '水平翻转',
 ('BlenderAIStudioPropTCTX', 'Vertical Flip'): '垂直翻转',
 (None, 'Flipped %d objects, skipped %d'): '已翻转 %d 个物体，跳过 %d 个',
 ('BlenderAIStudioPropTCTX', 'Bottom'): '底部',
 ('BlenderAIStudioPropTCTX', 'Top'): '顶部',
 ('BlenderAIStudioSTUDIOTCTX', 'Upload Error Report'): '上传错误报告',
 (None, 'Skipped %d objects'): '已跳过 %d 个物体',
 (None, 'Image export failed'): '图像导出失败',
 (None, 'Exported %d images to "%s"'): '已将 %d 张图像导出到“%s”',
 ('BlenderAIStudioPropTCTX', 'Opacity'): '不透明度',
 (None, 'Filled %d images, skipped %d objects'): '已填充 %d 张图像，跳过 %d 个物体',
 (None, "Could not create the mask image"): '无法创建遮罩图像',
 (None, "Mask image not found"): '未找到遮罩图像',
 (None, "Image not found"): '未找到图像',
 (None, 'Preview'): '预览',
 (None, 'Adopt the generated model and retain the original'): '采用生成的模型并保留原模型',
 (None, 'Preview the aligned generated model'): '预览对齐后的生成模型',
 (None, 'Restore the original model'): '恢复原模型',
 (None, 'Revert'): '还原',
 (None, 'Show the retained original model'): '显示保留的原模型',
 ('BlenderAIStudioPropTCTX', 'Both Directions'): '两个方向',
 (None, 'Flip both directions'): '同时沿两个方向翻转',
 (None, 'Flip horizontally'): '水平翻转',
 (None, 'Flip vertically'): '垂直翻转',
 (None, 'Show a success toast'): '显示成功提示',
 (None, 'Show a warning toast'): '显示警告提示',
 (None, 'Show all toast states'): '显示所有提示状态',
 (None, 'Show an error toast'): '显示错误提示',
 (None, 'Show an info toast'): '显示信息提示',
 ('BlenderAIStudioPropTCTX', 'Toast Type'): '提示类型',
 ('BlenderAIStudioPropTCTX', 'Axis'): '轴',
 ('BlenderAIStudioPropTCTX', 'Set Axis'): '设置轴',
 ('BlenderAIStudioPropTCTX', 'Stop When Intersecting'): '相交时停止',
 ('BlenderAIStudioPropTCTX', 'Base'): '基础',
 ('BlenderAIStudioPropTCTX', 'Active Instance Bounding Box'): '活动实例包围盒',
 ('BlenderAIStudioPropTCTX', 'Include Geometry Nodes Instances in the Scene'): '包含场景中的几何节点实例',
 ('BlenderAIStudioPropTCTX', 'Generation History Source'): '生成历史来源',
 ('BlenderAIStudioPropTCTX', 'Generation History State'): '生成历史状态',
 ('BlenderAIStudioPropTCTX', 'Generation History Type'): '生成历史类型',
 ('BlenderAIStudioPropTCTX', 'Generation History Preview Size'): '生成历史预览尺寸',
 ('BlenderAIStudioPropTCTX', 'Generation History Window Layout'): '生成历史窗口布局',
 (None, 'Medium'): '中等',
 ('BlenderAIStudioPropTCTX', 'Asset Browser State'): '资产浏览器状态',
 (None, 'Agent permission defaults and audit history'): 'Agent 默认权限与审计历史',
 ('BlenderAIStudioPropTCTX', 'Page Type'): '页面类型',
 ('BlenderAIStudioPropTCTX', 'Upgrade'): '升级',
 (None, 'Choose the artwork shown on the welcome page'): '选择欢迎页展示的作品',
 (None, 'Source path for a custom welcome page image'): '自定义欢迎页图像的源文件路径',
 ('BlenderAIStudioPropTCTX', 'Welcome page image'): '欢迎页图像',
 (None, 'Source path for a custom welcome page video'): '自定义欢迎页视频的源文件路径',
 ('BlenderAIStudioPropTCTX', 'Welcome page video'): '欢迎页视频',
 (None, 'Static thumbnail generated from a custom welcome page video'): '从自定义欢迎页视频生成的静态缩略图',
 ('BlenderAIStudioPropTCTX', 'Welcome page thumbnail'): '欢迎页缩略图',
 (None, 'Video position in seconds used when generating the static thumbnail'): '生成静态缩略图时使用的视频时间点（秒）',
 ('BlenderAIStudioPropTCTX', 'Welcome page thumbnail time'): '欢迎页缩略图时间点',
 ('BlenderAIStudioPropTCTX', 'Role voice bindings'): '角色语音绑定',
 ('BlenderAIStudioPropTCTX', 'Generation History Page Size'): '生成历史每页条数',
 (None, 'Choose the package sources used by Agent runtime downloads'): '选择 Agent 运行时下载使用的软件包源',
 ('BlenderAIStudioSTUDIOTCTX', 'Package sources'): '软件包源',
 (None, 'Default built-in image generation model'): '默认内置图像生成模型',
 (None, 'Default built-in video generation model'): '默认内置视频生成模型',
 (None, 'Default built-in 3D generation model'): '默认内置 3D 生成模型',
 ('BlenderAIStudioPropTCTX', 'Chat Completions'): 'Chat Completions',
 ('BlenderAIStudioPropTCTX', 'Responses'): 'Responses',
 ('BlenderAIStudioPropTCTX', 'Supports Vision'): '支持视觉输入',
 ('BlenderAIStudioPropTCTX', 'high'): '高',
 ('BlenderAIStudioPropTCTX', 'low'): '低',
 ('BlenderAIStudioPropTCTX', 'max'): '最大',
 ('BlenderAIStudioPropTCTX', 'medium'): '中等',
 ('BlenderAIStudioPropTCTX', 'minimal'): '最低',
 ('BlenderAIStudioPropTCTX', 'none'): '无',
 ('BlenderAIStudioPropTCTX', 'xhigh'): '极高',
 ('BlenderAIStudioPropTCTX', 'Search Models'): '搜索模型',
 (None, 'Choose the default Agent permission policy'): '选择 Agent 的默认权限策略',
 (None, 'Allow generation requests when all configured usage-limit conditions are met'): '所有配置的额度条件均满足时，允许生成请求',
 (None, 'Allow generation rules with usage limits to upload local reference images'): '允许设有额度限制的生成规则上传本地参考图像',
 ('BlenderAIStudioPropTCTX', 'API Key'): 'API 密钥',
 (None, 'Request version information in the background after Blender starts; nothing is downloaded automatically'): 'Blender '
                                                                                                                    '启动后在后台请求版本信息，不会自动下载任何内容',
 (None, 'Present a newly published version when Studio opens; otherwise only a header dot appears'): '打开 '
                                                                                                     'Studio '
                                                                                                     '时展示新发布的版本，否则仅在顶部显示提示圆点',
 (None, 'The release presentation is not shown again for this version'): '不再显示此版本的发布介绍',
 ('BlenderAIStudioPropTCTX', 'Expand Update Log'): '展开更新日志',
 ('BlenderAIStudioPropTCTX', 'Placement Gizmo Opacity'): '放置 Gizmo 透明度',
 ('BlenderAIStudioPropTCTX', 'Snap Angle (General)'): '吸附角度（常规）',
 ('BlenderAIStudioPropTCTX', 'Snap Angle (Shift)'): '吸附角度（Shift）',
 ('BlenderAIStudioPropTCTX', 'Snap Angle (Alt)'): '吸附角度（Alt）',
 ('BlenderAIStudioPropTCTX', 'Z Offset Step (General)'): 'Z 偏移步长（常规）',
 ('BlenderAIStudioPropTCTX', 'Z Offset Step (Shift)'): 'Z 偏移步长（Shift）',
 ('BlenderAIStudioPropTCTX', 'Z Offset Step (Alt)'): 'Z 偏移步长（Alt）',
 ('BlenderAIStudioPropTCTX', 'Collision Alert'): '碰撞警告',
 ('BlenderAIStudioPropTCTX', 'Gizmo'): 'Gizmo',
 ('BlenderAIStudioPropTCTX', 'Placement Gizmo: Handle All Events'): '放置 Gizmo：处理全部事件',
 ('BlenderAIStudioPropTCTX', 'Privacy settings have been initialized'): '隐私设置已初始化',
 (None, 'Check this box and we will collect your plugin version, Blender version, and hardware information'): '勾选此项后，我们将收集您的插件版本、Blender '
                                                                                                              '版本和硬件信息',
 ('BlenderAIStudioPropTCTX', 'Save images generated in stable mode to the cloud'): '将稳定模式生成的图像保存到云端',
 (None, 'We retain a copy of the generated image in the cloud to prevent file loss.'): '我们会在云端保留生成图像的副本，以防文件丢失。',
 ('BlenderAIStudioPropTCTX', 'Check Failed'): '检查失败',
 ('BlenderAIStudioPropTCTX', 'Mask Image'): '遮罩图像',
 ('BlenderAIStudioPropTCTX', 'Edit Mask Image'): '编辑遮罩图像',
 ('BlenderAIStudioPropTCTX', 'Expand UI Images'): '展开界面图像',
 ('BlenderAIStudioPropTCTX', 'Mask Image Index'): '遮罩图像索引',
 ('BlenderAIStudioPropTCTX', 'Canvas Type'): '画布类型',
 ('BlenderAIStudioPropTCTX', 'Image Plane'): '图像平面',
 ('BlenderAIStudioPropTCTX', 'Video Plane'): '视频平面',
 ('BlenderAIStudioPropTCTX', 'Use Raycast Rotation for Image Planes'): '对图像平面使用射线投射旋转',
 ('BlenderAIStudioPropTCTX', 'running    completed    failed TaskState'): 'running    completed    failed '
                                                                          'TaskState',
 (None, 'Upper bound of the random density'): '随机密度上限',
 ('BlenderAIStudioSTUDIOTCTX', 'Service busy'): '服务繁忙',
 ('BlenderAIStudioSTUDIOTCTX', 'Waiting for your input'): '等待您操作',
 ('BlenderAIStudioSTUDIOTCTX', ' → '): ' → ',
 ('BlenderAIStudioSTUDIOTCTX', '· '): '· ',
 ('BlenderAIStudioSTUDIOTCTX', '%s  /  %s'): '%s  /  %s',
 ('BlenderAIStudioSTUDIOTCTX', 'This legacy tool can no longer be resubmitted. Use the current model tool.'): '此旧版工具已无法重新提交，请使用当前的模型工具。',
 ('BlenderAIStudioSTUDIOTCTX', 'The generation returned no image'): '本次生成未返回图像',
 ('BlenderAIStudioSTUDIOTCTX', 'Esc'): 'Esc',
 ('BlenderAIStudioSTUDIOTCTX', 'H'): 'H',
 ('BlenderAIStudioSTUDIOTCTX', 'S'): 'S',
 ('BlenderAIStudioSTUDIOTCTX', 'V'): 'V',
 ('BlenderAIStudioSTUDIOTCTX', 'A'): 'A',
 ('BlenderAIStudioSTUDIOTCTX', 'Location'): '位置',
 ('BlenderAIStudioSTUDIOTCTX', 'The image is no longer in the reference list. Select it again.'): '该图像已不在参考列表中，请重新选择。',
 ('BlenderAIStudioSTUDIOTCTX', 'Choose built-in artwork or a local image/video and manage its static thumbnail.'): '选择内置作品或本地图像／视频，并管理其静态缩略图。',
 ('BlenderAIStudioSTUDIOTCTX', 'Proxy, privacy, and message delivery'): '代理、隐私与消息传递',
 ('BlenderAIStudioSTUDIOTCTX', 'Recognition engine, focuses, and discovery'): '识别引擎、关注点与发现',
 ('BlenderAIStudioSTUDIOTCTX', 'Copy image results'): '复制图像结果',
 ('BlenderAIStudioPropTCTX', 'Lock Movement on This Axis'): '锁定此轴上的移动',
 ('BlenderAIStudioPropTCTX', 'Along the Up Axis'): '沿向上轴',
 (None, 'Folder cannot be written to'): '无法写入此文件夹'}
translations = apply_proofread_updates(translations, _proofread_updates)
# END PROOFREAD TRANSLATIONS

translations += tuple((row[0], row[1], context) for row in midjourney_video_messages
                      for context in (None, "", "BlenderAIStudioTCTX", "BlenderAIStudioPropTCTX"))
translations += tuple((row[0], row[1], context) for row in video_generation_messages
                      for context in (None, "", "BlenderAIStudioTCTX", "BlenderAIStudioPropTCTX"))
