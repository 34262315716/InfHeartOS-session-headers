from typing import Any
from .base import InputProcessor, CancelledError
from ..core.image_asset import ImageAsset, ImageSource
from ..core.media_asset import MediaAsset, MediaSource
from ...utils.render import BlenderRenderHelper, RenderType
from ...logger import logger


class RenderProcessor(InputProcessor):
    """Blender 渲染输入处理器

    职责：
    - 扫描 reference_images (ImageAssetList 序列化数据) 中的渲染源 Asset
    - 对每个渲染源执行 Blender 渲染，将渲染结果路径写回列表
    - 支持取消渲染
    - 管理临时文件

    线程安全：
    - 运行在 Task 子线程中
    - 取消方法是线程安全的

    新的输入格式 (通过 input_mapping 映射)：
        params["render_sources"]: list[str] — 参考图路径列表 (paths_for_submission)
                                  同时从 params 的上下文中读取 __render_source_info

    旧的输入格式 (向后兼容)：
        params["input_type"]: str — 渲染类型 (CameraRender/CameraDepth/FastRender/WhiteModel/No)
    """

    def __init__(self):
        """初始化渲染处理器"""
        self.render_helper = BlenderRenderHelper()
        self._cancel_flag = False

    def process(self, params: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        """处理 Blender 渲染输入

        支持两种模式：

        1. 新模式 (render_sources): 从 ImageAssetList 的序列化数据中扫描渲染源，
           对每个渲染源执行渲染并替换为真实路径
        2. 旧模式 (input_type): 向后兼容，按单一 input_type 渲染

        Args:
            params: 输入参数字典
            context: Blender 上下文字典

        Returns:
            dict: 渲染结果
                新模式: {"rendered_images": list[str]} — 渲染后的路径列表
                旧模式: {"image_path": str}

        Raises:
            ValueError: 参数无效
            RuntimeError: 渲染失败
            CancelledError: 渲染被取消
        """
        # 重置取消标志
        self._cancel_flag = False

        # 新模式: render_sources — 接收 ImageAssetList 的路径列表 + 渲染源信息
        if "render_sources" in params:
            return self._process_render_sources(params, context)

        # 旧模式: input_type — 向后兼容
        return self._process_legacy(params, context)

    def _process_render_sources(self, params: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        """新模式: 从参考图列表中的渲染源信息执行渲染

        params 中应包含:
        - render_sources: list[str] — paths_for_submission 的结果
        - __render_source_info: dict — ImageAssetList.get_render_source_info() 的结果
        """
        image_paths: list[str] = list(params.get("render_sources", []))
        render_info: dict[str, Any] = params.get("__render_source_info", {})
        render_sources: list[dict[str, str | int]] = render_info.get("render_sources", [])

        if not render_sources:
            # 没有渲染源，直接返回原始列表
            return {"rendered_images": image_paths}

        for source_info in render_sources:
            if self._cancel_flag:
                raise CancelledError("Render Canceled")
            try:
                asset = (
                    MediaAsset.from_dict(source_info)
                    if "media_type" in source_info
                    else ImageAsset.from_dict(source_info)
                )
            except Exception:
                continue

            seq = asset.seq
            render_type = asset.render_type

            if render_type == RenderType.NO:
                raise ValueError(
                    f"Render source seq={seq} has no supported render type"
                )

            # Frame 类型需要切换到指定帧再渲染
            frame = asset.frame if asset.source_type in (ImageSource.FRAME, MediaSource.FRAME) else None
            frame_range = (
                asset.normalized_frame_range()
                if isinstance(asset, MediaAsset) and asset.source_type == MediaSource.VIDEO_FRAME_RANGE
                else None
            )

            range_log = f" frames={frame_range[0]}-{frame_range[1]}" if frame_range is not None else ""
            logger.info(
                f"RenderProcessor: Render Started ({render_type}) for seq={seq}"
                + (f" frame={frame}" if frame is not None else "")
                + range_log
            )
            try:
                if frame_range is not None:
                    rendered_path = self.render_helper.render_frame_range(
                        render_type,
                        context,
                        frame_range[0],
                        frame_range[1],
                        camera_name=asset.camera_name,
                        resolution=asset.resolution,
                        frame_range_mode=asset.frame_range_mode,
                        duration_seconds=asset.duration_seconds,
                    )
                else:
                    rendered_path = self.render_helper.render(render_type, context, frame=frame)

                if self._cancel_flag:
                    raise CancelledError("Render Canceled")

                # 将渲染结果写回到对应的 seq 位置 (seq 是 1-indexed, 列表是 0-indexed)
                idx = seq - 1
                if 0 <= idx < len(image_paths):
                    image_paths[idx] = rendered_path
                else:
                    # seq 超出范围，追加到末尾
                    image_paths.append(rendered_path)

                logger.info(f"RenderProcessor: Render Completed ({render_type}) -> {rendered_path}")
            except CancelledError:
                raise
            except Exception as e:
                if self._cancel_flag:
                    raise CancelledError("Render Canceled") from e
                logger.error(f"RenderProcessor: Render Failed ({render_type}) -> {e}")
                raise RuntimeError(f"Render Failed: {e}") from e

        return {"rendered_images": image_paths}

    def _process_legacy(self, params: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        """旧模式: 按单一 input_type 渲染"""
        input_type = params.get("input_type", RenderType.NO)

        # 如果不需要渲染，直接返回
        if input_type == RenderType.NO:
            return {"image_path": ""}

        # 验证渲染类型
        if input_type not in [
            RenderType.CAMERA_RENDER,
            RenderType.CAMERA_DEPTH,
            RenderType.FAST_RENDER,
            RenderType.WHITE_MODEL,
        ]:
            raise ValueError(f"Not supported input type: {input_type}.")

        # 检查取消
        if self._cancel_flag:
            raise CancelledError("Render Canceled")

        # 执行渲染
        logger.info(f"RenderProcessor: Render Started ({input_type})")
        try:
            image_path = self.render_helper.render(input_type, context)

            # 检查取消
            if self._cancel_flag:
                logger.info("RenderProcessor: Render Canceled")
                raise CancelledError("Render Canceled")

            logger.info(f"RenderProcessor: Render Completed -> {image_path}")
            return {"image_path": image_path}
        except CancelledError as e:
            logger.info(f"RenderProcessor: Render Canceled {e}")
            raise
        except Exception as e:
            logger.error(f"RenderProcessor: Render Failed -> {e}")
            raise RuntimeError(f"Render Failed: {e}") from e

    def cancel(self) -> None:
        """取消渲染

        设置取消标志，通知 BlenderRenderHelper 停止渲染。

        线程安全：可以从任何线程调用。
        """
        logger.info("RenderProcessor: 收到取消请求")
        self._cancel_flag = True
        self.render_helper.cancel()

    def cleanup(self) -> None:
        """清理资源

        BlenderRenderHelper 的临时文件由系统管理，这里不需要额外清理。
        """
        # BlenderRenderHelper 使用 tempfile.NamedTemporaryFile(delete=False)
        # 临时文件会在适当的时候被系统清理
        pass
