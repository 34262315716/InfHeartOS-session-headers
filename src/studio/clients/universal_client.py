import copy
import time
from pathlib import Path
from typing import Iterable, Dict, Any, TYPE_CHECKING

import bpy

from .asset_actions import dispatch_image_action
from .base import StudioClient, StudioHistoryItem
from .client_pricing import build_pricing_context, compute_price
from .history_regeneration import (
    regenerate_from_history as _regenerate_from_history,
    restore_history_params as _restore_history_params,
)
from .model_config_state import resolve_model_config, resolve_model_id
from .model_meta import build_default_params, create_extra_param_groups, extra_params_for_generation_type, generate_meta
from .model_runtime_state import (
    current_model_params,
    get_model_value,
    set_model_value,
    temporary_current_model as temporary_model_runtime_state,
)
from .spec_builder import build_spec_from_client, build_spec_from_submission
from .submission_params import build_submission_params_from_spec
from .submission_gate import require_submission
from .submission_validation import validate_before_submit
from .task_payloads import (
    build_edit_text_params,
    build_generate_model_params,
    build_generate_model_payload,
    build_line_art_params,
)
from .task_result_handler import handle_completed_task
from .task_submission import cancel_generation_task, submit_batch_tasks, submit_universal_task
from ..config.model_registry import ModelConfig, ModelRegistry
from ..assets.bindings import ATOMIC_REFERENCE_TOKEN_RE, remove_prompt_asset_binding_token
from ..assets.models import PromptAssetBinding
from ..assets.service import AssetLibraryService
from ..core.path_relocation import relocate_json, relocate_path
from ..core.common import GenerationType, WidgetName
from ..core.exception import SubmissionRefusedException
from ..core.image_asset import ImageAssetList
from ..core.media_asset import MediaAssetList
from ..core.model_param_store import ModelParamStore
from ..core.price_cache import PriceCache
from ..core.pricing import PriceAmount, PricingContext, PricingService, round_price
from ...utils.render import capture_render_context
from ..core.task_spec import TaskSpec
from ..core.source_locations import normalize_source_locations
from ..tasks import UniversalModelTask
from ..core.generation_state import (
    GenerationStateStore,
    decode_params,
    encode_params,
    model_identity,
)
from .model_state_transfer import compatible_scalar_params, filter_prompt_assets_for_target

if TYPE_CHECKING:
    from ..account.task_auth import TaskAuth
    from ..account import Account
    from ..studio import AIStudio


class UniversalClient(StudioClient):
    """通用客户端 - 基于配置驱动的多模型支持

    **核心特性：**
    - 支持任意 AI 模型(图像、音频、视频、文本)
    - 通过 models_config.json 配置模型
    - 动态生成 UI 参数(无需硬编码)
    - 支持多认证模式(API Key / Account)
    - 每个模型独立保存参数值

    **职责：**
    - 参数存储和访问 (get_value/set_value)
    - 模型配置管理 (ModelConfig)
    - 价格计算 (calc_price)
    - 任务提交入口 (add_task)
    """

    # 服务目录尚未同步时保持空状态；首次使用时解析服务默认模型。
    DEFAULT_MODEL_ID = ""
    DEFAULT_MODEL_NAME = ""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.help_url = ""
        # 为每个模型保存独立的参数值
        self._model_params = ModelParamStore(self._default_params)

        self._model_config: ModelConfig = None

        self._meta_cache: Dict[str, Dict[str, Any]] = {}

        # 额外参数(不会传递给模型,用于UI显示)
        self._extra_param_groups = create_extra_param_groups()

        # 当前选择的模型 ID
        self._current_model_name = self.DEFAULT_MODEL_NAME
        # 用于手动设置模型 ID
        self._model_id_set_by_user: str = ""

        self._pricing_service = PricingService.get_instance()
        # 价格缓存: calc_price 每帧被绘制调用, 但价格只随模型/参数/价格表变化。
        # dirty 在 set_value / 模型切换 / restore 时置位; 价格表更新用版本号感知。
        self._price_cache = PriceCache()
        # 动态加载模型配置
        self._model_registry = ModelRegistry.get_instance()
        self._update_model_config()

        self._asset_bindings_by_model: dict[str, list[PromptAssetBinding]] = {}
        self._asset_bindings_revision = 0
        self._state_baselines: dict[str, dict[str, Any]] = {}
        self._generation_state_store = GenerationStateStore.get_instance()
        self._generation_state_store.load()

    @property
    def model_config(self):
        """获取当前模型配置"""
        return self._model_config

    @property
    def model_name(self) -> str:
        return self._model_config.model_name if self._model_config else ""

    @property
    def model_id(self) -> str:
        return resolve_model_id(self._model_registry, self.model_name, self._model_id_set_by_user, self._model_config)

    @model_id.setter
    def model_id(self, value: str):
        self._model_id_set_by_user = value

    @property
    def meta(self) -> Dict[str, Any]:
        return self._meta_cache.get(self.model_name, {})

    @property
    def current_model_name(self) -> str:
        """当前选择的模型 ID"""
        return self._current_model_name

    @current_model_name.setter
    def current_model_name(self, model_name: str):
        """切换模型"""
        if model_name != self._current_model_name:
            self.switch_model_state(model_name)

    @property
    def generation_type(self) -> str:
        return str(getattr(self._model_config, "category", "") or "")

    def _set_current_model_runtime(self, model_name: str) -> None:
        """Change model without inheritance (used by temporary API contexts)."""
        if model_name == self._current_model_name:
            return
        self._current_model_name = model_name
        self._update_model_config()
        self._price_cache.mark_dirty()

    def _model_state_identity(self, config: ModelConfig | None = None) -> str:
        return model_identity(config or self._model_config)

    def _snapshot_current_state(self) -> dict[str, Any]:
        config = self._model_config
        if config is None:
            return {}
        category = str(config.category)
        channel = self._model_registry.get_selected_channel(self.model_name)
        bindings = [binding.to_dict() for binding in self.get_asset_bindings()]
        prompt = str(self.get_value(WidgetName.PROMPT) or "")
        return {
            "model_name": self.model_name,
            "model_id": str(getattr(config, "model_id", "") or ""),
            "catalog_key": str(getattr(config, "catalog_key", "") or ""),
            "generation_type": category,
            "provider": str(getattr(config, "provider", "") or ""),
            "channel": str(channel or ""),
            "last_used_at": time.time(),
            "prompt": prompt,
            "prompt_tokens": list(dict.fromkeys(match.group(0) for match in ATOMIC_REFERENCE_TOKEN_RE.finditer(prompt))),
            "params": encode_params(self._model_params.snapshot(self._current_model_name)),
            "asset_bindings": copy.deepcopy(bindings),
        }

    def snapshot_state(self) -> dict[str, Any]:
        return copy.deepcopy(self._snapshot_current_state())

    def persist_state(self) -> None:
        """Persist the live model snapshot (including in-place asset edits)."""
        self._persist_current_state()

    def restore_model_state(self, model_name: str) -> None:
        """Load a model's persisted values without inheriting another model."""
        if not model_name:
            return
        if model_name != self._current_model_name:
            self._set_current_model_runtime(model_name)
        self._restore_persisted_model_state()

    def _persist_current_state(self) -> None:
        if self.__dict__.get("_reference_batch_depth", 0):
            return
        state = self._snapshot_current_state()
        if not state:
            return
        category = str(state.get("generation_type") or "")
        identity = self._model_state_identity()
        prompt = self.get_value(WidgetName.PROMPT)
        last_input = {
            "prompt": str(prompt or ""),
            "model_name": state.get("model_name", ""),
        }
        baseline = self._state_baselines.get(identity)
        if baseline is None:
            self._generation_state_store.save_model_state(
                category, identity, state, last_input=last_input
            )
        else:
            patch: dict[str, Any] = {}
            current_params = state.get("params", {})
            baseline_params = baseline.get("params", {})
            changed_params = {
                key: value
                for key, value in current_params.items()
                if baseline_params.get(key) != value
            }
            removed_params = [key for key in baseline_params if key not in current_params]
            if changed_params:
                patch["params"] = changed_params
            if removed_params:
                patch["params_removed"] = removed_params
            if state.get("asset_bindings") != baseline.get("asset_bindings"):
                patch["asset_bindings"] = state.get("asset_bindings", [])
            for key in (
                "model_name",
                "model_id",
                "catalog_key",
                "generation_type",
                "provider",
                "channel",
                "prompt",
                "prompt_tokens",
            ):
                if state.get(key) != baseline.get(key):
                    patch[key] = state.get(key)
            prompt_changed = baseline_params.get(WidgetName.PROMPT) != current_params.get(WidgetName.PROMPT)
            self._generation_state_store.merge_model_state(
                category,
                identity,
                patch,
                last_input=last_input if prompt_changed else None,
            )
        self._state_baselines[identity] = copy.deepcopy(state)

    def _restore_record(self, record: dict[str, Any]) -> None:
        if not record:
            return
        params = decode_params(record.get("params") or {})
        if isinstance(params, dict):
            # Ignore malformed legacy snapshots (the old implementation
            # could serialize an asset list as its string representation).
            # The source model remains usable and receives a clean empty list.
            for param in self._model_config.parameters or []:
                name = str(param.get("name") or "")
                if param.get("type") == "IMAGE_LIST" and not isinstance(params.get(name), ImageAssetList):
                    params[name] = ImageAssetList()
                elif param.get("type") == "MEDIA_LIST" and not isinstance(params.get(name), MediaAssetList):
                    params[name] = MediaAssetList()
            if WidgetName.PROMPT not in params and record.get("prompt") is not None:
                params[WidgetName.PROMPT] = str(record.get("prompt") or "")
            self._model_params.restore(self._current_model_name, params)
        raw_bindings = record.get("asset_bindings") or []
        bindings: list[PromptAssetBinding] = []
        for item in raw_bindings:
            if isinstance(item, dict):
                try:
                    bindings.append(PromptAssetBinding.from_dict(item))
                except (TypeError, ValueError):
                    continue
        self._asset_bindings_by_model[self.model_name] = bindings
        self._asset_bindings_revision += 1
        self._state_baselines[self._model_state_identity()] = self._snapshot_current_state()

    def _restore_persisted_model_state(self, *, use_category_fallback: bool = True) -> None:
        """Restore one model, optionally using the category's new-model prompt."""
        if self._model_config is None:
            return
        identity = self._model_state_identity()
        record = self._generation_state_store.model_state(self.generation_type, identity)
        channel = str(record.get("channel", "") or record.get("provider", "") or "")
        if channel and self._model_registry.select_channel(self.model_name, channel):
            self._meta_cache.pop(self.model_name, None)
            self._update_model_config()
        self._restore_record(record)
        if not record and use_category_fallback:
            category_input = self._generation_state_store.category_last_input(self.generation_type)
            prompt = category_input.get("prompt") if isinstance(category_input, dict) else None
            if prompt and WidgetName.PROMPT in self.get_properties():
                self.set_value(WidgetName.PROMPT, str(prompt))

    def _inherit_enabled(self) -> bool:
        try:
            from ...utils import get_pref

            return bool(get_pref().inherit_params_on_model_switch)
        except Exception:
            return True

    def _clear_model_switch_references(self, parameter_defs: list[dict[str, str]]) -> None:
        """Remove restored reference lists before applying the source transfer."""
        for param in parameter_defs:
            name = str(param.get("name") or "")
            param_type = str(param.get("type") or "").upper()
            if param_type == "IMAGE_LIST":
                self.set_value(name, ImageAssetList())
            elif param_type == "MEDIA_LIST":
                self.set_value(name, MediaAssetList())

    def switch_model_state(self, model_name: str, *, inherit: bool | None = None) -> None:
        """Switch models, optionally copying the current generation state."""
        if not model_name:
            return
        if model_name == self._current_model_name:
            # A same-name call is also how the channel/provider picker asks
            # the client to refresh its config.  Keep the live values and
            # persist the newly selected channel instead of restoring stale
            # JSON over it.
            self._update_model_config()
            self._persist_current_state()
            return

        source_config = self._model_config
        source_params = self._model_params.snapshot(self._current_model_name) if source_config else {}
        source_bindings = self.get_asset_bindings()
        source_category = str(getattr(source_config, "category", "") or "")
        if source_config is not None:
            self._persist_current_state()

        should_inherit = self._inherit_enabled() if inherit is None else bool(inherit)
        self._set_current_model_runtime(model_name)
        target_config = self._model_config
        self._restore_persisted_model_state(use_category_fallback=should_inherit)
        target_config = self._model_config
        if target_config is None:
            return

        target_category = str(getattr(target_config, "category", "") or "")
        if not should_inherit:
            # The target snapshot is the complete per-model state.  When
            # inheritance is disabled, leave its prompt/references untouched.
            self._persist_current_state()
            return
        if not source_config or source_category != target_category:
            self._persist_current_state()
            return

        source_defs = list(source_config.parameters or [])
        target_defs = list(target_config.parameters or [])
        try:
            source_defs.extend(
                self._get_extra_params_by_generation_type(GenerationType(source_category))
            )
            target_defs.extend(
                self._get_extra_params_by_generation_type(GenerationType(target_category))
            )
        except ValueError:
            pass
        compatible = compatible_scalar_params(source_params, source_defs, target_defs)
        for name, value in compatible.items():
            self.set_value(name, value)

        source_assets = {
            name: value
            for name, value in source_params.items()
            if isinstance(value, (ImageAssetList, MediaAssetList))
        }
        prompt = str(source_params.get(WidgetName.PROMPT, "") or "")
        transfer = filter_prompt_assets_for_target(
            prompt,
            source_bindings,
            source_assets,
            target_defs,
            source_defs,
        )
        if WidgetName.PROMPT in self.get_properties():
            self.set_value(WidgetName.PROMPT, transfer.prompt)
        # The target snapshot may contain references from an earlier visit.
        # Clear every target list before applying the source transfer so an
        # empty source (or an incompatible source asset) cannot resurrect them.
        self._clear_model_switch_references(target_defs)
        for name, assets in transfer.assets_by_param.items():
            if assets is not None and len(assets):
                self.set_value(name, assets)
        # Replace the target binding set even when every source asset was
        # filtered out; otherwise stale target bindings could outlive the
        # inherited prompt and be expanded during submission.
        self.set_asset_bindings(transfer.bindings)
        self._persist_current_state()

    @property
    def batch_count(self) -> int:
        return self.get_value(WidgetName.BATCH_COUNT) or 1

    @property
    def post_process(self) -> str:
        return self.get_value(WidgetName.POST_PROCESS) or "None"

    def get_value(self, prop: str):
        return get_model_value(self._current_model_name, self._model_params, prop)

    def set_value(self, prop: str, value):
        # 仅在值真正变化时使价格缓存失效。slider/checkbox 等 widget 每帧无条件
        # 写回当前值(忽略 changed), 不能让这种无变化的写回每帧翻 dirty。
        changed = set_model_value(self._current_model_name, self._model_params, prop, value, self._price_cache.mark_dirty)
        if changed:
            self._persist_current_state()

    def _get_extra_params_by_generation_type(self, gt: GenerationType):
        return extra_params_for_generation_type(self._extra_param_groups, gt)

    def _default_params(self):
        if not self._model_config:
            return {}
        extra_params = self._get_extra_params_by_generation_type(self.model_config.category)
        return build_default_params(self._model_config, extra_params)

    def _update_model_config(self):
        """更新当前模型配置"""
        self._current_model_name, self._model_config = resolve_model_config(self._model_registry, self._current_model_name)
        if not self._model_config:
            return

        params = self._model_params.params_for(self._current_model_name)
        for param in self._model_config.parameters or []:
            name = str(param.get("name") or "")
            if param.get("type") == "IMAGE_LIST" and not isinstance(params.get(name), ImageAssetList):
                params[name] = ImageAssetList()
            elif param.get("type") == "MEDIA_LIST" and not isinstance(params.get(name), MediaAssetList):
                params[name] = MediaAssetList()

        self.help_url = self._model_config.get_help_url()

        # 重新生成 meta(缓存模型参数)
        if self.model_name not in self._meta_cache:
            self._meta_cache[self.model_name] = self._generate_meta()

    def _resolve_generation_model_name(self, category: str) -> str:
        """Resolve the configured model key, then the current service default."""
        try:
            from ..agent.config import AgentConfig

            preferred = AgentConfig().generation_default_model(category)
            if preferred:
                try:
                    return self._model_registry.get_model_by_catalog_key(
                        preferred
                    ).model_name
                except ValueError:
                    pass
        except (ImportError, OSError, ValueError):
            pass
        models = self._model_registry.list_models(category=category)
        if not models:
            raise ValueError(f"No service model is available for {category}")
        return models[0].model_name

    def _generate_meta(self) -> Dict[str, Any]:
        """从 ModelConfig 动态生成 meta 配置

        完全从 ModelConfig.parameters 中加载，不再硬编码任何参数。
        """
        category = self.model_config.category if self.model_config else GenerationType.IMAGE
        extra_params = self._get_extra_params_by_generation_type(category)
        return generate_meta(self._model_config, self._current_model_name, extra_params)

    def get_properties(self) -> Iterable[str]:
        return self.meta.keys()

    def get_meta(self, prop: str):
        return self.meta.get(prop, {})

    def on_image_action(self, prop: str, action: str, index: int = -1) -> None:
        dispatch_image_action(self, prop, action, index)

    def calc_display_price(self) -> PriceAmount | None:
        """The video footer estimates settlement; task quotes retain the precharge."""
        config = self.model_config
        if config is not None and config.category == GenerationType.VIDEO:
            unit = self._pricing_service.estimate_video_price(
                self.model_name, self.build_pricing_context().to_dict(), config,
            )
            return round_price(unit * self.batch_count) if unit is not None else None
        return self.calc_price()

    def calc_price(self) -> PriceAmount | None:
        """计算价格，统一走定价上下文与 resolver。

        每帧被绘制调用, 但价格只随模型/参数/价格表变化, 故做缓存:
        - dirty 标志: set_value / 模型切换 / restore 时置位
        - 价格表版本: 后端更新价格表时变化
        命中缓存时跳过 build_pricing_context + asdict 等开销。
        """
        if self.model_config and self.model_config.category == GenerationType.VIDEO:
            return self._compute_price()

        pricing_version = self._pricing_service.version
        if self._price_cache.is_valid(pricing_version):
            return self._price_cache.value

        return self._price_cache.update(self._compute_price(), pricing_version)

    def _compute_price(self) -> int | None:
        params = current_model_params(self._current_model_name, self._model_params)
        return compute_price(
            self._pricing_service,
            self.model_name,
            self.model_config,
            params,
            self.batch_count,
            self.post_process,
        )

    def build_pricing_context(self) -> PricingContext:
        params = current_model_params(self._current_model_name, self._model_params)
        return build_pricing_context(self.model_name, self.model_config, params, self.batch_count)

    def _set_current_model_for_restore(self, model_name: str) -> None:
        self._set_current_model_runtime(model_name)

    def _set_manual_model_id(self, model_id) -> None:
        self.model_id = model_id

    def _temporary_current_model(self, model_name: str):
        return temporary_model_runtime_state(lambda: self.current_model_name, self._set_current_model_for_restore, model_name)

    def restore_history_params(self, item: StudioHistoryItem, app: "AIStudio") -> bool:
        return _restore_history_params(self, item, app)

    def regenerate_from_history(self, item: StudioHistoryItem, app: "AIStudio") -> bool:
        return _regenerate_from_history(self, item, app)

    def add_task(self, account: "Account"):
        if self.post_process != "None":
            self.push_error(ValueError("Automatic background removal has retired. Generate first, then review background removal in the image editor."))
            return False
        # 预校验
        if not self._validate_before_submit(account):
            return False
        try:
            auth = account.task_auth(self.model_config)
        except SubmissionRefusedException as error:
            self.push_error(error)
            return False

        # 构建任务规格(用户意图快照, 进历史), 再由规格构建提交参数
        spec = self.build_task_spec()
        params = build_submission_params_from_spec(spec, bpy.context, self.push_error)
        estimated_cost = compute_price(
            self._pricing_service,
            self.model_name,
            self.model_config,
            params,
            1,
            self.post_process,
        )

        return submit_batch_tasks(
            self.batch_count,
            auth,
            params,
            self.post_process,
            account,
            lambda _auth, task_params: self._add_task_one(
                account,
                task_params,
                spec=spec,
                estimated_cost=estimated_cost,
            ),
            self._submit_post_process_api_action,
            self.push_error,
        )

    def add_edit_task(
        self,
        model_name: str,
        params: dict[str, str | bool | list[str]],
        account: "Account",
        *,
        source_locations: list[dict] | None = None,
        task_id: str = "",
        frozen_auth: "TaskAuth | None" = None,
        frozen_model: ModelConfig | None = None,
        frozen_cost: int | float | None = None,
    ) -> str:
        """Submit an image-edit request through the normal history lifecycle."""
        if frozen_auth is not None:
            if frozen_model is None:
                raise ValueError("An accepted edit requires its original model configuration")
            submitted, _item, _task = submit_universal_task(
                frozen_model.model_id, model_name, frozen_model, frozen_auth, params,
                capture_render_context(), self.task_manager, self.history,
                self._register_task_callbacks, self._on_completed,
                task_id=task_id, estimated_cost=frozen_cost,
            )
            return submitted
        with self._temporary_current_model(model_name):
            spec = None
            if source_locations is not None:
                spec = build_spec_from_submission(model_name, self.model_id, self.model_config, params)
                spec.source_locations = normalize_source_locations(source_locations)
            estimated_cost = compute_price(
                self._pricing_service,
                model_name,
                self.model_config,
                params,
                1,
                "None",
            )
            _item, task = self._add_task_one(
                account,
                params,
                task_id=task_id,
                spec=spec,
                estimated_cost=estimated_cost,
            )
        return task.task_id

    def calc_edit_price(self, model_name: str) -> int | None:
        """Resolve the image-edit cost with the selected model/channel defaults."""
        model = ModelRegistry.get_instance().get_model(model_name)
        definition = model.get_parameter("resolution") or {}
        options = definition.get("options") or []
        resolution = definition.get("default") or (options[0] if options else "1K")
        params: dict[str, str | list[str]] = {
            "resolution": str(resolution),
            "__action": "edit",
        }
        return compute_price(
            self._pricing_service,
            model_name,
            model,
            params,
            1,
            "None",
        )

    def _submit_post_process_api_action(
        self,
        image_path: str,
        account: "Account",
        action: str,
    ) -> tuple[StudioHistoryItem, UniversalModelTask]:
        raise ValueError("Automatic legacy image processing has retired. Use the image editor's model tools.")

    def build_task_spec(self) -> TaskSpec:
        """从当前客户端状态构建任务规格(UI 形态参数快照)。"""
        spec = build_spec_from_client(
            self.model_name,
            self.model_id,
            self.model_config,
            self.meta,
            self.get_value,
            [binding.to_dict() for binding in self.get_asset_bindings()],
        )
        from ..spaces.provenance import source_for_task
        spec.source_locations = source_for_task(spec.params, source_locations=spec.source_locations)
        return spec

    def relocate_asset_paths(self, previous: Path, target: Path) -> None:
        """Repoint every model's asset paths after the asset library moved."""
        for model_name in self._model_params.model_names():
            params = encode_params(self._model_params.snapshot(model_name))
            moved = relocate_json(params, previous, target)
            if moved != params:
                self._model_params.restore(model_name, decode_params(moved))
        for bindings in self._asset_bindings_by_model.values():
            for binding in bindings:
                for ref in binding.refs:
                    ref.managed_path = relocate_path(ref.managed_path, previous, target)
        for identity, baseline in list(self._state_baselines.items()):
            self._state_baselines[identity] = relocate_json(baseline, previous, target)
        self._asset_bindings_revision += 1

    def get_asset_bindings(self) -> list[PromptAssetBinding]:
        return copy.deepcopy(self._asset_bindings_by_model.get(self.model_name, []))

    @property
    def asset_bindings_token(self) -> tuple[str, int]:
        """Revision for UI consumers retaining their own binding snapshot."""
        return self.model_name, self._asset_bindings_revision

    def set_asset_bindings(self, bindings: list[dict] | list[PromptAssetBinding]) -> None:
        normalized: list[PromptAssetBinding] = []
        for item in bindings:
            normalized.append(copy.deepcopy(item) if isinstance(item, PromptAssetBinding) else PromptAssetBinding.from_dict(item))
        self._asset_bindings_by_model[self.model_name] = normalized
        self._asset_bindings_revision += 1
        self._persist_current_state()

    def find_asset_binding(self, source_kind: str, source_id: str) -> PromptAssetBinding | None:
        for binding in self._asset_bindings_by_model.get(self.model_name, []):
            if binding.source_kind == source_kind and binding.source_id == source_id:
                return copy.deepcopy(binding)
        return None

    def upsert_asset_binding(self, binding: PromptAssetBinding) -> None:
        bindings = self._asset_bindings_by_model.setdefault(self.model_name, [])
        for index, current in enumerate(bindings):
            if current.source_kind == binding.source_kind and current.source_id == binding.source_id:
                bindings[index] = copy.deepcopy(binding)
                self._asset_bindings_revision += 1
                self._persist_current_state()
                return
        bindings.append(copy.deepcopy(binding))
        self._asset_bindings_revision += 1
        self._persist_current_state()

    def remove_asset_binding(self, binding_id: str) -> PromptAssetBinding | None:
        bindings = self._asset_bindings_by_model.get(self.model_name, [])
        for index, binding in enumerate(bindings):
            if binding.id == binding_id:
                removed = bindings.pop(index)
                self._asset_bindings_revision += 1
                self._persist_current_state()
                return removed
        return None

    def remove_asset_bindings_for_list_asset(self, list_asset_id: str) -> None:
        if not list_asset_id:
            return
        bindings = self._asset_bindings_by_model.get(self.model_name, [])
        removed = [
            binding
            for binding in bindings
            if any(ref.list_asset_id == list_asset_id for ref in binding.refs)
        ]
        if not removed:
            return
        removed_ids = {binding.id for binding in removed}
        self._asset_bindings_by_model[self.model_name] = [
            binding for binding in bindings if binding.id not in removed_ids
        ]
        self._asset_bindings_revision += 1
        prompt = self.get_value(WidgetName.PROMPT)
        if isinstance(prompt, str):
            for binding in removed:
                prompt = remove_prompt_asset_binding_token(
                    prompt,
                    binding,
                )
            self.set_value(WidgetName.PROMPT, prompt)
        self._persist_current_state()

    def _add_task_one(
        self,
        account: "Account",
        params,
        task_id: str = "",
        spec: TaskSpec | None = None,
        estimated_cost: int | None = None,
    ) -> tuple[StudioHistoryItem, UniversalModelTask]:
        # Same refusal as every other entry point, before the task or its worker exists.
        require_submission(account, self.model_config)
        self.task_id, item, task = submit_universal_task(
            self.model_id,
            self.model_name,
            self.model_config,
            account.task_auth(self.model_config),
            params,
            capture_render_context(),
            self.task_manager,
            self.history,
            self._register_task_callbacks,
            self._on_completed,
            spec=spec,
            task_id=task_id,
            estimated_cost=estimated_cost,
        )
        return item, task

    def _on_completed(self, event_data):
        handle_completed_task(event_data, self.history)

    def add_line_art_task(
        self,
        prompt: str,
        account: "Account",
        reference_images: list[str] | None = None,
        resolution="1K",
    ) -> tuple[StudioHistoryItem, UniversalModelTask]:
        """提交线稿提取任务

        Args:
            prompt: 提示词
            account: 账户实例
            reference_images: 外部图片路径列表。为空时使用 FastRender 渲染当前视口。
        """
        params = build_line_art_params(
            prompt,
            reference_images,
            resolution,
            bpy.context.scene.frame_current,
        )
        return self._add_task_one(account, params)

    def add_edit_text_task(
        self,
        prompt: str,
        account: "Account",
        reference_images: list[str],
        aspect_ratio: str = "Auto",
        resolution: str = "1K",
    ) -> tuple[StudioHistoryItem, UniversalModelTask]:
        params = build_edit_text_params(prompt, reference_images, aspect_ratio, resolution)
        return self._add_task_one(account, params)

    def add_remove_background_task(
        self,
        image_path: str,
        account: "Account",
        *, task_id: str = "",
    ) -> tuple[StudioHistoryItem, UniversalModelTask]:
        raise ValueError("The legacy background-removal route has retired. Use the image editor's model tool.")

    def add_generate_model_task(
        self,
        image_path: str,
        account: "Account",
    ) -> tuple[StudioHistoryItem, UniversalModelTask]:
        """提交图生3D模型任务（使用服务当前默认模型）

        Args:
            image_path: 图片路径
            account: 账户实例
        Returns:
            (历史记录项, 任务)
        """
        try:
            model_name = self._resolve_generation_model_name("MODEL_GENERATION")
            with self._temporary_current_model(model_name):
                task_id, params = build_generate_model_payload(image_path)
                return self._add_task_one(account, params, task_id)
        except Exception as e:
            self.push_error(e)
            return None, None

    def generate_model_estimate(self) -> tuple[str, PriceAmount | None]:
        """Model and per-task price ``add_generate_model_task`` would submit with now."""
        try:
            model_name = self._resolve_generation_model_name("MODEL_GENERATION")
        except ValueError:
            return "", None
        model_config = self._model_registry.get_model(model_name)
        params = build_generate_model_params("")
        return model_name, compute_price(self._pricing_service, model_name, model_config, params, 1, "None")

    def add_ocr_task(
        self,
        image_path: str,
        account: "Account",
    ) -> tuple[StudioHistoryItem, UniversalModelTask]:
        raise ValueError("The legacy OCR route has retired. Use the shared vision model.")

    def add_api_task(
        self,
        image_path: str,
        account: "Account",
        action: str,
        *, task_id: str = "",
    ) -> tuple[StudioHistoryItem, UniversalModelTask]:
        raise ValueError("The legacy API task route has retired. Use Models & Services.")

    def add_prompt_reverse_task(
        self,
        image_path: str,
        account: "Account",
    ) -> tuple[StudioHistoryItem, UniversalModelTask]:
        raise ValueError("The legacy prompt-reverse route has retired. Use the shared vision model.")

    def cancel_generate_task(self):
        self.task_id = cancel_generation_task(self.task_manager, self.task_id)

    def _validate_before_submit(self, account: "Account") -> bool:
        """提交前验证"""
        return validate_before_submit(account, self._model_config, self.meta, self.get_value, self.push_error)


def _relocate_after_library_move(previous: Path, target: Path) -> None:
    """Saved generation state and open clients keep absolute library paths."""
    GenerationStateStore.get_instance().relocate_paths(previous, target)
    for client in list(StudioClient._instances):
        if isinstance(client, UniversalClient):
            client.relocate_asset_paths(previous, target)


AssetLibraryService.add_root_moved_listener(_relocate_after_library_move)
