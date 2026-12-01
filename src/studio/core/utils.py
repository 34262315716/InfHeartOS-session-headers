import bpy
import mimetypes
import time
from pathlib import Path
from datetime import datetime
from traceback import print_exc
from uuid import uuid4
from ...utils import get_temp_folder
from ...logger import logger
from ...timer import Timer


def save_mime_typed_datas_to_temp_files(mime_typed_datas: list[tuple[str, str | bytes]]) -> list[tuple[str, str]]:
    """保存 MIME 类型数据到临时文件

    Args:
        mime_typed_datas: MIME 类型数据，每个元素为 (mime_type, data) 元组

    Returns:
        保存的文件路径列表
    """
    # Task status completion normally runs on the poller thread.  Resolve the
    # Blender preference and create the per-generation folder on Blender's
    # main thread; ``Timer.wait_run`` is a direct call when we are already on
    # that thread.
    temp_folder = Timer.wait_run(get_temp_folder)(prefix="generate")
    timestamp = time.time()
    time_str = datetime.fromtimestamp(timestamp).strftime("%Y%m%d%H%M%S")
    saved_files = []

    for idx, (mime_type, data) in enumerate(mime_typed_datas):
        ext = mimetypes.guess_extension(mime_type) or ""
        # 使用索引避免多个文件名冲突
        if len(mime_typed_datas) > 1:
            save_file = Path(temp_folder, f"Gen_{time_str}_{idx}{ext}")
        else:
            save_file = Path(temp_folder, f"Gen_{time_str}{ext}")

        if isinstance(data, bytes):
            save_file.write_bytes(data)
        elif isinstance(data, str):
            save_file.write_text(data, encoding="utf-8")

        saved_files.append((mime_type, save_file.as_posix()))

    # Result metadata is stored in the blend file, so the files it references
    # must not live only in the OS temporary directory.  Keep the historical
    # function name/API, but publish a durable copy before returning paths to
    # task history.  The local import avoids a package-initialisation cycle:
    # ``studio.core`` imports this module before ``clients.history`` is ready.
    try:
        from ..clients.history.media import persist_history_outputs

        # The call above already resolved the Blender preference on the main
        # thread.  Pass its parent explicitly because this function is also
        # called by background task-sync workers and must not read RNA
        # preferences again from that thread.
        durable_files = persist_history_outputs(
            saved_files,
            f"batch-{uuid4().hex}",
            preferred_root=Path(temp_folder).parent,
        )
        for _mime_type, file_path in durable_files:
            logger.info(f"结果已保存到: {file_path}")
        return durable_files
    except (ImportError, OSError, RuntimeError, TypeError, ValueError):
        logger.warning("无法创建持久化历史结果，保留临时文件路径")
        for _mime_type, file_path in saved_files:
            logger.info(f"结果已保存到: {file_path}")
        return saved_files


def load_into_blender(outputs: list[tuple[str, str]]):
    for mime_type, file_path in outputs:
        if mime_type.startswith("image/"):

            def load_image_into_blender(file_path: str):
                try:
                    bpy.data.images.load(file_path)
                except Exception:
                    print_exc()

            Timer.put((load_image_into_blender, file_path))

        elif mime_type.startswith("model/") or file_path.endswith((".blend", ".glb", ".gltf")):
            # 预留：自动导入 3D 模型到场景
            pass

        elif mime_type.startswith("audio/"):
            # 预留：加载音频到 VSE 或 Speaker
            pass

        elif mime_type.startswith("video/"):
            # 预留：加载视频到 VSE
            pass
