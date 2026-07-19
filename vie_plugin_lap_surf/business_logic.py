"""搭接面检测业务逻辑：检测框按类别归集 → 几何匹配 → MoMResult，收敛到模板方法。

场景从 ctx.image.shape 读取原图尺寸，不在检测器上保存每请求状态。坐标输出像素值，
归一化交基类 normalize_hook（与 dc_fuse 一致）。本场景无型号，路由用 EmptyRequest。
"""

from services.base import BusinessLogicBase
from services.inference import (
    OnnxRuntimeOptions,
    RunnerSpec,
    create_inference_runner,
)
from services.scenario_registry import scenario_registry
from schemas.data_base import DetectionItem, MoMResult
from schemas.exceptions import ModelInferenceError
from schemas.inference_context import InferenceContext
from utils import vision_logger
from .lap_surf_core import BoundingBox, ROI, LapJoint, match_all_targets
from .lap_surf_det import LapSurfDetONNX


@scenario_registry.register("lap_surf")
class LapSurfJudgeApi(BusinessLogicBase):
    def _initialize_model(self, settings):
        from .config import LapSurfConfig
        cfg = LapSurfConfig()
        runner = None
        try:
            runner = create_inference_runner(
                RunnerSpec(scenario="lap_surf", onnx_path=cfg.model_path),
                OnnxRuntimeOptions.from_settings(settings),
            )
            self.detector = LapSurfDetONNX(
                runner,
                nc=4,
                confThreshold=cfg.confThreshold,
            )
        except Exception as e:
            if runner is not None:
                try:
                    runner.close()
                except Exception as close_error:
                    vision_logger.warning(
                        f"lap_surf 初始化回滚清理失败: {close_error}"
                    )
            vision_logger.error(f"加载模型失败: {e}")
            raise ModelInferenceError(
                "lap_surf 模型加载失败",
                scenario="lap_surf",
                original_error=e,
            ) from e

    def business_post_process(self, ctx: InferenceContext) -> None:
        outputs = ctx.raw_result  # DetectResult
        src_shape = ctx.image.shape  # 取代旧的 self.detector.image_src_shape
        ROIs, screws, nuts, lap_joints = [], [], [], []
        for i, cls in enumerate(outputs.class_ids):
            x1, y1, x2, y2 = map(int, outputs.boxes[i][:4])
            conf = outputs.scores[i]
            if cls == 0:
                ROIs.append(ROI(BoundingBox(x1, y1, x2, y2, cls, conf, src_shape)))
            elif cls == 2:
                nuts.append(BoundingBox(x1, y1, x2, y2, cls, conf, src_shape))
            elif cls == 3:
                lap_joints.append(LapJoint(x1, y1, x2, y2, cls, conf, src_shape))
            else:
                screws.append(BoundingBox(x1, y1, x2, y2, cls, conf, src_shape))
        ROIs.sort(key=lambda x: (x.bb.x1, x.bb.y1))

        rois_info = match_all_targets(ROIs, lap_joints, nuts, screws)

        is_valid = all(roi.is_valid for roi in rois_info)
        result = MoMResult()
        for roi in rois_info:
            for item in roi.to_dict():
                result.detailList.append(DetectionItem.from_dict(item))
        if len(result.detailList) == 0:
            is_valid = False
            result.detailList.append(DetectionItem(status=is_valid))
        result.message = "success" if is_valid else "failed"
        result.status = is_valid
        ctx.result = result
