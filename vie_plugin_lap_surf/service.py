"""lap-surf scenario business orchestration on 2.0 local ONNX Runtime."""

from schemas.data_base import DetectionItem, MoMResult
from schemas.exceptions import ModelInferenceError
from schemas.inference_context import InferenceContext
from services.base import (
    BusinessLogicBase,
    DetectionResult,
    InspectionVerdict,
    region_box,
)
from services.inference import YoloDetector, YoloOutputSpec
from services.scenario_registry import scenario_registry
from utils import vision_logger

from .config import LapSurfConfig
from .rules import CLASS_NAMES, judge_detections


@scenario_registry.register("lap_surf")
class LapSurfService(BusinessLogicBase):
    """Load the local ONNX runner via ScenarioBase and apply lap-surf rules."""

    def _initialize_model(self, settings) -> None:
        cfg = LapSurfConfig()
        try:
            runners = self.load_runners("lap_surf", cfg.runner_models())
            self.detector = YoloDetector(
                runner=runners["detector"],
                class_names=CLASS_NAMES,
                output_spec=YoloOutputSpec(class_count=len(CLASS_NAMES)),
                confidence_threshold=cfg.conf_threshold,
                iou_threshold=cfg.nms_threshold,
                output_layout="BCN",
            )
        except Exception as exc:
            vision_logger.error("lap_surf 模型初始化失败: {}", exc)
            raise ModelInferenceError(
                "lap_surf 模型加载失败",
                scenario="lap_surf",
                original_error=str(exc),
            ) from exc

    def business_post_process(self, ctx: InferenceContext) -> None:
        raw_result: DetectionResult = ctx.raw_result
        judgement = judge_detections(raw_result.detections)
        is_valid = judgement.verdict is InspectionVerdict.PASS
        result = MoMResult(
            status=is_valid,
            message="success" if is_valid else "failed",
        )
        for detail in judgement.details:
            if detail.detection is None:
                result.detailList.append(DetectionItem(status=False))
                continue
            x1, y1, x2, y2 = region_box(detail.detection.region)
            result.detailList.append(
                DetectionItem(
                    status=detail.verdict is InspectionVerdict.PASS,
                    scene=detail.detection.class_name,
                    coordinate=[x1, y1, x2, y2],
                    accuracy=detail.detection.score,
                )
            )
        ctx.result = result
