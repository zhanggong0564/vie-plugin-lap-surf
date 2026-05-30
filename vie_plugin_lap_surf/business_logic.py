"""搭接面检测业务逻辑：检测框按类别归集 → 几何匹配 → MoMResult，收敛到模板方法。

迁移要点：旧 business_logic_post_process(outputs, product_type) 依赖 self.detector.image_src_shape
（旧有状态 YoloOnnxInfer 字段）；新无状态框架改用 ctx.image.shape。坐标输出像素值，归一化交
基类 normalize_hook（与 dc_fuse 一致）。本场景无型号，路由用 EmptyRequest。
"""

from services.api import detection_factory
from services.base import BusinessLogicBase
from schemas.data_base import DetectionItem, MoMResult
from schemas.exceptions import ModelInferenceError
from schemas.inference_context import InferenceContext
from utils import vision_logger
from .lap_surf_core import BoundingBox, ROI, LapJoint, match_all_targets
from .lap_surf_det import LapSurfDetONNX


@detection_factory.register("lap_surf")
class LapSurfJudgeApi(BusinessLogicBase):
    def _initialize_model(self, settings):
        from .config import LapSurfConfig
        cfg = LapSurfConfig()
        try:
            self.detector = LapSurfDetONNX(cfg.model_path, nc=4, confThreshold=cfg.confThreshold)
        except Exception as e:
            vision_logger.error(f"加载模型失败: {e}")
            raise ModelInferenceError("lap_surf 模型加载失败", scenario="lap_surf", original_error=e)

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
