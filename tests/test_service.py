"""Service lifecycle and orchestration tests for the lap-surf plugin."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from schemas.data_base import InputParamsBusiness, MoMResult
from schemas.exceptions import ModelInferenceError
from services.base import InspectionVerdict
from services.inference import TensorInfo, YoloDetector
from services.scenario_registry import scenario_registry
from vie_plugin_lap_surf.rules import CLASS_NAMES
from vie_plugin_lap_surf.service import LapSurfService


def _fake_settings() -> MagicMock:
    settings = MagicMock()
    settings.ONNX_REQUIRE_CUDA = False
    settings.ORT_CUDA_DEVICE_ID = 0
    settings.ORT_CUDNN_CONV_ALGO_SEARCH = "HEURISTIC"
    settings.ORT_ARENA_EXTEND_STRATEGY = "kSameAsRequested"
    settings.ORT_CUDA_MEM_LIMIT_GB = 0.0
    return settings


class _FakeRunner:
    input_infos = (TensorInfo("images", (1, 3, 1280, 1280), "tensor(float)"),)
    output_infos = (TensorInfo("output0", (1, 8, 8), "tensor(float)"),)
    providers = ("CPUExecutionProvider",)

    def __init__(self, output: np.ndarray | None = None):
        self.output = (
            output if output is not None else np.zeros((1, 8, 8), dtype=np.float32)
        )
        self.closed = False

    def run(self, inputs):
        assert inputs["images"].shape == (1, 3, 1280, 1280)
        return [self.output]

    def close(self):
        self.closed = True


def _xyxy_to_xywh(box: list[float]) -> list[float]:
    x1, y1, x2, y2 = box
    return [(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1]


def test_scene_registers_lap_surf_service():
    assert scenario_registry.snapshot()["lap_surf"] is LapSurfService


def test_service_initializes_yolo_detector():
    runner = _FakeRunner()
    with patch(
        "services.inference.group.create_inference_runner",
        return_value=runner,
    ):
        svc = LapSurfService(_fake_settings())

    assert isinstance(svc.detector, YoloDetector)
    assert svc.detector.class_names == CLASS_NAMES
    assert svc.detector.confidence_threshold == 0.4
    assert svc.detector.iou_threshold == 0.5


def test_service_rolls_back_runner_group_when_detector_creation_fails():
    fake_runner = MagicMock()
    with (
        patch(
            "services.inference.group.create_inference_runner",
            return_value=fake_runner,
        ),
        patch(
            "vie_plugin_lap_surf.service.YoloDetector",
            side_effect=RuntimeError("detector failed"),
        ),
        pytest.raises(ModelInferenceError, match="lap_surf 模型加载失败"),
    ):
        LapSurfService(_fake_settings())

    fake_runner.close.assert_called_once_with()


def test_service_close_is_idempotent():
    runner = _FakeRunner()
    with patch(
        "services.inference.group.create_inference_runner",
        return_value=runner,
    ):
        svc = LapSurfService(_fake_settings())

    svc.close()
    svc.close()

    assert runner.closed is True
    assert svc.detector is None


def test_detect_end_to_end_pass_normalizes_coordinates():
    output = np.zeros((1, 8, 8), dtype=np.float32)
    items = [
        (0, [128, 128, 1152, 1152], 0.98),  # roi -> [0.1..0.9]
        (3, [256, 256, 640, 640], 0.97),    # 搭接面
        (2, [320, 384, 372, 436], 0.95),    # 螺母 in lap
        (2, [512, 384, 564, 436], 0.95),    # 螺母 in lap
        (2, [768, 384, 820, 436], 0.95),    # 螺母 in roi
        (2, [960, 384, 1012, 436], 0.95),   # 螺母 in roi
        (2, [768, 768, 820, 820], 0.95),    # 螺母 in roi
        (2, [960, 768, 1012, 820], 0.95),   # 螺母 in roi
    ]
    for idx, (cls_id, box, score) in enumerate(items):
        output[0, :4, idx] = _xyxy_to_xywh(box)
        output[0, 4 + cls_id, idx] = score

    with patch(
        "services.inference.group.create_inference_runner",
        return_value=_FakeRunner(output),
    ):
        svc = LapSurfService(_fake_settings())

    result = svc.detect(
        InputParamsBusiness(image=np.zeros((1280, 1280, 3), dtype=np.uint8))
    )

    assert isinstance(result, MoMResult)
    out = result.to_dict()
    assert out["status"] == "true"
    assert out["verdict"] == InspectionVerdict.PASS.value
    assert out["message"] == "success"
    assert len(out["detailList"]) == 8
    assert out["detailList"][0]["coordinate"] == pytest.approx(
        [0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9]
    )


def test_detect_empty_emits_fail_placeholder():
    with patch(
        "services.inference.group.create_inference_runner",
        return_value=_FakeRunner(),
    ):
        svc = LapSurfService(_fake_settings())

    out = svc.detect(
        InputParamsBusiness(image=np.zeros((1280, 1280, 3), dtype=np.uint8))
    ).to_dict()

    assert out["status"] == "false"
    assert out["verdict"] == InspectionVerdict.FAIL.value
    assert out["message"] == "failed"
    assert len(out["detailList"]) == 1
    assert out["detailList"][0]["coordinate"] == []
