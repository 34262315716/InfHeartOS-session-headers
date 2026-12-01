import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import bpy
from bpy.app.translations import pgettext_iface as iface

from ..i18n import OPS_TCTX, PROP_TCTX
from ..studio.config.tripo_endpoints import TRIPO_REGION_ITEMS, TRIPO_REGION_SELECTABLE

translation_context = {}
_VIRTUAL_ASSET_TEST_RESULT_RE = re.compile(r"^BAS_VIRTUAL_ASSET_ARTIFACTS=(.+)$", re.MULTILINE)
_VIRTUAL_ASSET_TEST_RUNNING = False
_VIRTUAL_ASSET_TEST_PROCESS = None
_VIRTUAL_ASSET_TEST_LOG = None
_VIRTUAL_ASSET_TEST_LOG_PATH: Path | None = None
_VIRTUAL_ASSET_TEST_OWNER = None
_VIRTUAL_ASSET_TEST_DEADLINE = 0.0
_VIRTUAL_ASSET_TEST_RUN_DIR = None

if bpy.app.version >= (4, 0, 0):
    translation_context["translation_context"] = PROP_TCTX


def _update_tripo_region(self: bpy.types.AddonPreferences, _context: bpy.types.Context) -> None:
    # preferences and Studio/account import each other during registration.
    from ..studio.account import Account
    account = Account._INSTANCE
    if account is not None and account._session_initialized:
        account.switch_region(self.tripo_region)


def _update_regional_service(self: bpy.types.AddonPreferences, _context: bpy.types.Context) -> None:
    # preferences and Studio/account import each other during registration.
    from ..studio.account import Account
    account = Account._INSTANCE
    if account is not None and account._session_initialized:
        account.switch_region(self.tripo_region, manual=False)


def _virtual_asset_test_script() -> Path:
    return Path(__file__).resolve().parents[2] / "tests" / "blender" / "blender_virtual_asset_prompt_artifacts.py"


def _clear_virtual_asset_test_state() -> None:
    global _VIRTUAL_ASSET_TEST_RUNNING
    global _VIRTUAL_ASSET_TEST_PROCESS
    global _VIRTUAL_ASSET_TEST_LOG
    global _VIRTUAL_ASSET_TEST_LOG_PATH
    global _VIRTUAL_ASSET_TEST_OWNER
    global _VIRTUAL_ASSET_TEST_DEADLINE
    global _VIRTUAL_ASSET_TEST_RUN_DIR

    log = _VIRTUAL_ASSET_TEST_LOG
    log_path = _VIRTUAL_ASSET_TEST_LOG_PATH
    run_dir = _VIRTUAL_ASSET_TEST_RUN_DIR
    _VIRTUAL_ASSET_TEST_RUNNING = False
    _VIRTUAL_ASSET_TEST_PROCESS = None
    _VIRTUAL_ASSET_TEST_LOG = None
    _VIRTUAL_ASSET_TEST_LOG_PATH = None
    _VIRTUAL_ASSET_TEST_OWNER = None
    _VIRTUAL_ASSET_TEST_DEADLINE = 0.0
    _VIRTUAL_ASSET_TEST_RUN_DIR = None
    if log is not None:
        try:
            log.close()
        except OSError:
            pass
    if log_path is not None:
        try:
            log_path.unlink(missing_ok=True)
        except OSError:
            pass
    if run_dir is not None:
        try:
            run_dir.cleanup()
        except OSError:
            pass


def _isolated_virtual_asset_test_environment(base_env):
    run_dir = tempfile.TemporaryDirectory(
        prefix="blender-ai-studio-virtual-asset-test-"
    )
    try:
        run_root = Path(run_dir.name).resolve(strict=True)
        directory_names = {
            "BLENDER_USER_CONFIG": "config",
            "BLENDER_USER_SCRIPTS": "scripts",
            "BLENDER_USER_DATAFILES": "datafiles",
            "BLENDER_USER_EXTENSIONS": "extensions",
            "TEMP": "temp",
            "TMP": "temp",
            "TMPDIR": "temp",
            "PYTHONPYCACHEPREFIX": "pycache",
        }
        directories = {}
        for name in dict.fromkeys(directory_names.values()):
            path = run_root / name
            path.mkdir()
            resolved = path.resolve(strict=True)
            resolved.relative_to(run_root)
            sentinel = resolved / ".write-test"
            sentinel.write_text("ok", encoding="ascii")
            sentinel.unlink()
            directories[name] = resolved
    except Exception:
        run_dir.cleanup()
        raise

    env = dict(base_env)
    for key, name in directory_names.items():
        env[key] = str(directories[name])
    return env, run_dir


def _read_virtual_asset_test_output() -> str:
    log = _VIRTUAL_ASSET_TEST_LOG
    if log is None:
        return ""
    try:
        log.flush()
        log.seek(0)
        return log.read()
    except (OSError, ValueError):
        return ""


def _finish_virtual_asset_test(status: str, output_path: str = "") -> None:
    owner = _VIRTUAL_ASSET_TEST_OWNER
    _clear_virtual_asset_test_state()
    if owner is None:
        return
    try:
        owner.virtual_asset_test_status = status
        if output_path:
            owner.virtual_asset_test_output = output_path
    except (AttributeError, ReferenceError):
        pass


def _translate_virtual_asset_test_status(status: str) -> str:
    failure_prefix = "Artifact generation failed: "
    if status.startswith(failure_prefix):
        detail = status[len(failure_prefix):]
        return f"{iface('Artifact generation failed')}: {iface(detail)}"
    return iface(status)


def _translate_optimizer_status(status: str) -> str:
    """Translate stored optimizer status text, including ``label: detail`` forms."""
    from ..i18n import STUDIO_TCTX

    def translate(text: str) -> str:
        translated = iface(text, STUDIO_TCTX)
        return iface(text) if translated == text else translated

    label, separator, detail = status.partition(": ")
    if separator and label:
        return f"{translate(label)}: {detail}"
    return translate(status)


def _poll_virtual_asset_test() -> float | None:
    process = _VIRTUAL_ASSET_TEST_PROCESS
    if process is None:
        return None

    if process.poll() is None:
        if time.monotonic() < _VIRTUAL_ASSET_TEST_DEADLINE:
            return 0.2
        try:
            process.kill()
            process.wait(timeout=1.0)
        except (OSError, subprocess.TimeoutExpired):
            pass
        _finish_virtual_asset_test("Artifact generation timed out")
        return None

    output = _read_virtual_asset_test_output()
    if process.returncode != 0:
        detail = next(
            (line.strip() for line in reversed(output.splitlines()) if line.strip()),
            "Unknown error",
        )
        _finish_virtual_asset_test(f"Artifact generation failed: {detail}")
        return None

    match = _VIRTUAL_ASSET_TEST_RESULT_RE.search(output)
    if match is None:
        _finish_virtual_asset_test("Artifact generation finished without an output path")
        return None

    _finish_virtual_asset_test(
        "Virtual asset test artifacts generated",
        match.group(1).strip(),
    )
    return None


def cancel_virtual_asset_test() -> None:
    process = _VIRTUAL_ASSET_TEST_PROCESS
    if process is not None and process.poll() is None:
        try:
            process.terminate()
            process.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
                process.wait(timeout=1.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
        except OSError:
            pass
    try:
        if bpy.app.timers.is_registered(_poll_virtual_asset_test):
            bpy.app.timers.unregister(_poll_virtual_asset_test)
    except (AttributeError, RuntimeError):
        pass
    _clear_virtual_asset_test_state()


def _generate_virtual_asset_test_artifacts(self, _context) -> None:
    global _VIRTUAL_ASSET_TEST_RUNNING
    global _VIRTUAL_ASSET_TEST_PROCESS
    global _VIRTUAL_ASSET_TEST_LOG
    global _VIRTUAL_ASSET_TEST_LOG_PATH
    global _VIRTUAL_ASSET_TEST_OWNER
    global _VIRTUAL_ASSET_TEST_DEADLINE
    global _VIRTUAL_ASSET_TEST_RUN_DIR

    if not self.generate_virtual_asset_test_artifacts:
        return
    self.generate_virtual_asset_test_artifacts = False
    if _VIRTUAL_ASSET_TEST_RUNNING:
        return

    script = _virtual_asset_test_script()
    if not script.is_file():
        self.virtual_asset_test_status = "Test script is unavailable in this build"
        return

    _VIRTUAL_ASSET_TEST_RUNNING = True
    self.virtual_asset_test_status = "Generating virtual asset test artifacts..."
    try:
        env, run_dir = _isolated_virtual_asset_test_environment(os.environ)
        _VIRTUAL_ASSET_TEST_RUN_DIR = run_dir
        artifact_root = script.parent / "artifacts" / "virtual_asset_prompt"
        artifact_root.mkdir(parents=True, exist_ok=True)
        env["BAS_VIRTUAL_ASSET_ARTIFACT_ROOT"] = str(artifact_root)
        command = [
            bpy.app.binary_path,
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(script),
        ]
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        log_path = artifact_root / f".virtual-asset-test-{os.getpid()}-{time.monotonic_ns()}.log"
        log = log_path.open("w+", encoding="utf-8", errors="replace")
        process = subprocess.Popen(
            command,
            cwd=str(script.parents[1]),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=creation_flags,
        )
        _VIRTUAL_ASSET_TEST_PROCESS = process
        _VIRTUAL_ASSET_TEST_LOG = log
        _VIRTUAL_ASSET_TEST_LOG_PATH = log_path
        _VIRTUAL_ASSET_TEST_OWNER = self
        _VIRTUAL_ASSET_TEST_DEADLINE = time.monotonic() + 15 * 60
        bpy.app.timers.register(_poll_virtual_asset_test, first_interval=0.2)
    except Exception as exc:
        if "process" in locals() and process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=1.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    process.kill()
                    process.wait(timeout=1.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        if "log" in locals():
            try:
                log.close()
            except OSError:
                pass
        if "log_path" in locals():
            try:
                log_path.unlink(missing_ok=True)
            except OSError:
                pass
        _clear_virtual_asset_test_state()
        self.virtual_asset_test_status = f"Artifact generation failed: {exc}"


class Debug:
    use_dev_ui: bpy.props.BoolProperty(
        name="Use Development UI",
        default=False,
        **translation_context,
    )
    debug_native_image_edit: bpy.props.BoolProperty(
        name="Debug Native Image Editor",
        description="Show image, mask and task diagnostics in Blender's native Image Editor",
        default=False,
        **translation_context,
    )
    # 环境配置
    use_dev_environment: bpy.props.BoolProperty(
        name="Use Development Environment",
        default=False,
        update=_update_regional_service,
        **translation_context,
    )
    use_tripo_staging: bpy.props.BoolProperty(
        name="Tripo staging",
        description="Use the selected region's Tripo staging servers and a separate sign-in.",
        default=False,
        update=_update_regional_service,
        **translation_context,
    )
    force_show_generation_interface: bpy.props.BoolProperty(
        name="Force Show Generation Interface",
        description="Bypass the model list loading screen and show the generation interface for UI debugging",
        default=False,
        **translation_context,
    )
    use_debug_mode: bpy.props.BoolProperty(
        name="Use Development Mode",
        default=True,
        **translation_context,
    )

    dev_api_base_url: bpy.props.StringProperty(
        name="Dev API Base URL",
        update=_update_regional_service,
        default="http://47.109.144.82:10000",
        # subtype="PASSWORD",
        **translation_context,
    )

    # Tripo 站点地区: 决定登录 / 中转打哪一组主机; 账号在哪个站注册就选哪个
    tripo_region: bpy.props.EnumProperty(
        name="Tripo Region",
        description="Tripo site where your account is registered; sign-in, balance and generation use this region's servers",
        items=TRIPO_REGION_ITEMS,
        default="cn",
        update=_update_tripo_region,
        **translation_context,
    )

    dev_tripo_api_base_url: bpy.props.StringProperty(
        name="Dev Tripo API Base URL",
        default="",
        **translation_context,
    )

    dev_tripo_token: bpy.props.StringProperty(
        name="Dev Tripo API Key",
        update=_update_regional_service,
        default="",
        subtype="PASSWORD",
        **translation_context,
    )

    enable_experimental_features: bpy.props.BoolProperty(
        name="Experimental Features",
        description="Get early access to new tool features (which may be unstable). Restart Blender after enabling.",
        default=False,
        **translation_context,
    )

    enable_profiler_overlay: bpy.props.BoolProperty(
        name="Profiler Overlay",
        description="Show real-time performance profiler overlay in the viewport",
        default=False,
        **translation_context,
    )

    enable_gpu_batch_cache: bpy.props.BoolProperty(
        name="GPU Batch Cache",
        description="Reuse unchanged UI geometry on the GPU",
        default=True,
        **translation_context,
    )

    image_plane_hud_font_size: bpy.props.IntProperty(
        name="Image Plane HUD Font Size",
        description="Base font size for image plane HUD labels in the 3D viewport",
        default=13,
        min=8,
        max=36,
        **translation_context,
    )

    debug_show_vfx_gallery: bpy.props.BoolProperty(
        name="VFX Gallery",
        description="Show VFX Gallery panel in the 3D viewport",
        default=False,
        **translation_context,
    )

    prompt_optimizer_base_url: bpy.props.StringProperty(
        name="Base URL",
        description="OpenAI-compatible upstream used by the prompt optimizer",
        default="https://api.deepseek.com",
        **translation_context,
    )
    prompt_optimizer_api_key: bpy.props.StringProperty(
        name="API Key",
        description="Prompt optimizer API key; it is never logged or stored in history",
        default="",
        subtype="PASSWORD",
        **translation_context,
    )
    prompt_optimizer_model_id: bpy.props.StringProperty(
        name="Model ID",
        description="Model used to optimize prompts; editable even when the upstream has no /models endpoint",
        default="deepseek-v4-flash",
        **translation_context,
    )
    prompt_optimizer_test_status: bpy.props.StringProperty(
        default="",
        options={"SKIP_SAVE"},
    )

    generate_virtual_asset_test_artifacts: bpy.props.BoolProperty(
        name="Generate Virtual Asset Test Artifacts",
        description="Run the source-checkout Blender test suite and save prompts and references under tests/artifacts",
        default=False,
        options={"SKIP_SAVE"},
        update=_generate_virtual_asset_test_artifacts,
        **translation_context,
    )
    virtual_asset_test_status: bpy.props.StringProperty(
        default="",
        options={"SKIP_SAVE"},
    )
    virtual_asset_test_output: bpy.props.StringProperty(
        default="",
        options={"SKIP_SAVE"},
    )

    def draw_virtual_asset_tests(self, layout) -> None:
        if not _virtual_asset_test_script().is_file():
            return
        layout.separator()
        layout.label(text="Virtual Asset Tests")
        layout.prop(self, "generate_virtual_asset_test_artifacts", toggle=True)
        if self.virtual_asset_test_status:
            layout.label(
                text=_translate_virtual_asset_test_status(
                    self.virtual_asset_test_status
                )
            )
        if self.virtual_asset_test_output:
            layout.label(text=self.virtual_asset_test_output)

    def draw_dev(self, layout):
        from . import ui_icon

        # 环境配置
        column = layout.column()
        column.operator("bas.upload_error_report", icon=ui_icon("URL"))
        column.operator("bas.clear_window_data", icon=ui_icon("WINDOW"))
        column.label(text="Environment Settings")
        column.prop(self, "init_privacy")
        column.prop(self, "use_debug_mode")
        column.prop(self, "use_dev_ui")
        column.prop(self, "debug_native_image_edit")
        column.prop(self, "use_dev_environment")
        column.prop(self, "force_show_generation_interface")
        self.draw_virtual_asset_tests(column)

        if self.use_dev_environment:
            column.prop(self, "dev_api_base_url")
            column.prop(self, "use_tripo_staging")
            production_overrides = column.column()
            production_overrides.enabled = not self.use_tripo_staging
            production_overrides.prop(self, "dev_tripo_api_base_url")
            production_overrides.prop(self, "dev_tripo_token")
        if TRIPO_REGION_SELECTABLE:
            column.prop(self, "tripo_region")

        column.separator()
        column.label(text="Performance")
        column.prop(self, "enable_profiler_overlay")
        column.prop(self, "enable_gpu_batch_cache")

        column.separator()
        column.label(text="Image Plane HUD")
        column.prop(self, "image_plane_hud_font_size")
        column.prop(self, "debug_show_vfx_gallery")
