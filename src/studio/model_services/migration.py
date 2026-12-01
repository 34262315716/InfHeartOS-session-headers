"""Repeatable, atomic upgrades into the existing provider configuration file."""
from __future__ import annotations

import json
from urllib.parse import urlsplit

from ..agent.config import AgentConfig, MODEL_SERVICE_SESSION, _normalize_api_mode, infer_supports_vision

MIGRATION_VERSION = 2
_OPTIMIZER_MIGRATION_VERSION = 1
# Historical preference defaults identify an untouched optimizer setup. Keep
# these migration values stable even if the product's new defaults change.
_LEGACY_OPTIMIZER_BASE_URL = "https://api.deepseek.com"
_LEGACY_OPTIMIZER_MODEL = "deepseek-v4-flash"


class ModelServiceMigrationError(ValueError):
    def __init__(self, message: str, purposes: tuple[str, ...]) -> None:
        super().__init__(message)
        self.purposes = purposes


def initialize_model_services(config: AgentConfig, *, ignore_legacy_recognition: bool = False) -> bool:
    """Preserve old choices and retire the reverse route without changing billing."""
    if config.model_service_error:
        raise ValueError(config.model_service_error)
    old_version = config.model_service_settings()["migration_version"]
    if old_version >= MIGRATION_VERSION:
        return False
    if config.load_error:
        raise ValueError("模型配置无法读取，已保留原文件；请修复后重试迁移。")
    recognition_key = ""
    recognition_path = config.data_dir / "local_recognition.json"
    if old_version < 1 and recognition_path.exists() and not ignore_legacy_recognition:
        try:
            recognition = json.loads(recognition_path.read_text(encoding="utf-8"))
            recognition_key = str(recognition.get("model_key", "")).strip() if isinstance(recognition, dict) else ""
        except (OSError, ValueError) as exc:
            raise ModelServiceMigrationError("旧识别设置无法读取，已保留原文件；请修复后重试迁移。", ("recognition",)) from exc

    def update(override: dict) -> bool:
        section = override.setdefault("model_services", {})
        if not isinstance(section, dict):
            raise ValueError("model_services must be an object")
        previous_version = section.get("migration_version", 0)
        if previous_version >= MIGRATION_VERSION:
            return False
        overrides = section.setdefault("overrides", {})
        if not isinstance(overrides, dict):
            raise ValueError("model_services.overrides must be an object")
        if previous_version < 1 and (config.had_user_config or recognition_path.exists()):
            if not ignore_legacy_recognition:
                overrides.setdefault("recognition", recognition_key or MODEL_SERVICE_SESSION)
            overrides.setdefault("scene_analysis", MODEL_SERVICE_SESSION)
        if previous_version < 1 and ignore_legacy_recognition:
            section["legacy_recognition_skipped"] = True
        section.setdefault("vision_model", "")
        legacy_route = section.pop("reverse_route", None)
        if "reverse_legacy_pending" not in section:
            # Old installs used the fixed-credit task by default. Its absence
            # cannot imply consent to a different account or billing route.
            section["reverse_legacy_pending"] = legacy_route == "official_task" or (
                legacy_route is None and config.had_user_config)
        section["migration_version"] = MIGRATION_VERSION
        return True

    changed = bool(config._update_user_config(update, backup_name="model-services-v1" if old_version < 1 else "model-services-v2"))
    config.migration_error = ""
    config.migration_error_purposes = ()
    return changed


def _normalized_legacy_url(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    if "://" not in url:
        url = f"https://{url}"
    # The old optimizer accepted both API roots and complete request endpoints.
    if url.endswith("/chat/completions"):
        url = url[:-len("/chat/completions")]
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None:
        raise ValueError("旧提示词优化服务地址无效；原配置已保留，请在模型与服务中修正。")
    return url


def migrate_legacy_optimizer(config: AgentConfig, base_url: str, api_key: str, model: str) -> str:
    """Import once, retaining original Blender preferences as rollback data.

    Matching URL/key providers are reused only when their protocol preserves the
    legacy Chat Completions behavior. Provider/model insertion, route pinning and
    the completion marker commit together; failures leave the file untouched.
    Returns the imported model key, or an empty string for untouched legacy
    preferences. A custom endpoint with no key remains an explicit recovery
    choice, since the old client also supported anonymous local services.
    Repeated calls never overwrite a subsequent user route choice.
    """
    if config.load_error:
        raise ValueError("模型配置无法读取，旧优化设置已保留；请修复后重试迁移。")
    if config.model_service_error:
        raise ValueError(config.model_service_error)
    secret, identifier = api_key.strip(), model.strip()

    def update(override: dict) -> str:
        section = override.get("model_services", {})
        if not isinstance(section, dict):
            raise ValueError("model_services must be an object")
        if section.get("optimizer_migration_version", 0) >= _OPTIMIZER_MIGRATION_VERSION:
            return str(section.get("legacy_optimizer_model", ""))
        if not secret:
            legacy_url = base_url.strip().rstrip("/")
            untouched_url = legacy_url in {"", _LEGACY_OPTIMIZER_BASE_URL, "api.deepseek.com"}
            untouched_model = identifier in {"", _LEGACY_OPTIMIZER_MODEL}
            if not untouched_url or not untouched_model:
                raise ModelServiceMigrationError(
                    "旧提示词优化使用了未填写 API Key 的自定义服务；原设置已保留，请在模型与服务中配置凭证，或明确选择使用共享默认模型。",
                    ("optimizer",),
                )
            return ""
        section = override.setdefault("model_services", {})
        url = _normalized_legacy_url(base_url)
        if not identifier or len(identifier) > 512 or any(ord(char) < 32 for char in identifier):
            raise ValueError("旧提示词优化模型名称无效；原配置已保留。")
        providers = config._provider_entries(override)
        provider_name = ""
        for name, entry in providers.items():
            if not isinstance(entry, dict) or name == "official":
                continue
            mode = str(entry.get("api_mode", "")).strip()
            if str(entry.get("base_url", "")).strip().rstrip("/") != url or str(entry.get("api_key", "")).strip() != secret or mode not in {"", "auto", "chat_completions"}:
                continue
            models = entry.get("models", [])
            if not isinstance(models, list):
                continue
            existing = next((item for item in models if isinstance(item, dict) and item.get("id") == identifier), None)
            if existing is not None and _normalize_api_mode(existing.get("api_mode", mode), identifier) != "chat_completions":
                continue
            provider_name = str(name)
            break
        if not provider_name:
            provider_name = "prompt-optimizer"
            index = 2
            while provider_name in providers:
                provider_name = f"prompt-optimizer-{index}"
                index += 1
            providers[provider_name] = {"base_url": url, "api_key": secret, "api_mode": "chat_completions", "models": [], "auxiliary_only": True}
        entries = providers[provider_name].setdefault("models", [])
        if not any(isinstance(entry, dict) and entry.get("id") for entry in entries):
            # Importing an old optimizer must not change Genesis' implicit
            # provider preference, including while the official account is
            # logged out. The model remains available for explicit selection.
            providers[provider_name]["auxiliary_only"] = True
        existing = next((entry for entry in entries if isinstance(entry, dict) and entry.get("id") == identifier), None)
        if existing is None:
            entries.append({"id": identifier, "label": identifier, "supports_vision": infer_supports_vision(identifier), "api_mode": "chat_completions"})
        selected = f"{provider_name}/{identifier}"
        overrides = section.setdefault("overrides", {})
        if not isinstance(overrides, dict):
            raise ValueError("model_services.overrides must be an object")
        overrides.setdefault("optimizer", selected)
        section["optimizer_migration_version"] = _OPTIMIZER_MIGRATION_VERSION
        section["legacy_optimizer_model"] = selected
        return selected

    return str(config._update_user_config(update, backup_name="model-services-v1"))


def retry_model_service_migration(
    config: AgentConfig,
    base_url: str = "",
    api_key: str = "",
    model: str = "",
    *,
    use_shared_defaults: bool = False,
) -> bool:
    """Explicit retry or opt-out without deleting any legacy recovery data.

    Opt-out only skips imports that have not successfully completed. Existing
    purpose overrides and saved model choices remain authoritative. Malformed
    shared configuration must still be repaired and cannot be bypassed.
    """
    config.reload()
    config.migration_error = ""
    config.migration_error_purposes = ()
    failures: list[str] = []
    affected: set[str] = set()
    try:
        initialize_model_services(config, ignore_legacy_recognition=use_shared_defaults)
    except (OSError, ValueError) as exc:
        if isinstance(exc, ModelServiceMigrationError):
            failures.append(str(exc))
            affected.update(exc.purposes)
        else:
            config.migration_error = str(exc)
            return False
    try:
        if use_shared_defaults:
            def skip(override: dict) -> None:
                section = override.setdefault("model_services", {})
                if section.get("optimizer_migration_version", 0) < _OPTIMIZER_MIGRATION_VERSION:
                    section["optimizer_migration_version"] = _OPTIMIZER_MIGRATION_VERSION
                    section["legacy_optimizer_skipped"] = True
            config._update_user_config(skip, backup_name="model-services-v1")
        else:
            migrate_legacy_optimizer(config, base_url, api_key, model)
    except (OSError, ValueError) as exc:
        # A URL/API error can contain sensitive endpoint text. Keep a fixed
        # user-facing message; original preferences remain available for repair.
        failures.append(str(exc) if isinstance(exc, ModelServiceMigrationError) else
                        "旧提示词优化设置未能导入；原设置已保留，请修复后重试，或明确选择使用共享默认模型。")
        affected.add("optimizer")
    config.migration_error = "\n".join(failures)
    config.migration_error_purposes = tuple(sorted(affected))
    return not failures
