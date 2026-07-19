from unittest.mock import MagicMock, patch

import pytest

from services.inference import OnnxRuntimeOptions, RunnerSpec
from services.scenario_registry import scenario_registry


def test_scene_registers_with_scenario_registry():
    from vie_plugin_lap_surf.business_logic import LapSurfJudgeApi

    assert scenario_registry.snapshot()["lap_surf"] is LapSurfJudgeApi


def test_business_initialization_creates_and_injects_runner():
    from vie_plugin_lap_surf.business_logic import LapSurfJudgeApi

    settings = MagicMock()
    runner = MagicMock()
    with (
        patch(
            "vie_plugin_lap_surf.business_logic.create_inference_runner",
            return_value=runner,
        ) as runner_factory,
        patch("vie_plugin_lap_surf.business_logic.LapSurfDetONNX") as detector_class,
    ):
        api = LapSurfJudgeApi(settings)

    runner_factory.assert_called_once_with(
        RunnerSpec(
            scenario="lap_surf",
            onnx_path="./weights/lap_surf/rec_yolo_v2.onnx",
        ),
        OnnxRuntimeOptions.from_settings(settings),
    )
    detector_class.assert_called_once_with(runner, nc=4, confThreshold=0.4)
    assert api.detector is detector_class.return_value


def test_business_initialization_closes_runner_when_detector_creation_fails():
    from vie_plugin_lap_surf.business_logic import LapSurfJudgeApi

    runner = MagicMock()
    with (
        patch(
            "vie_plugin_lap_surf.business_logic.create_inference_runner",
            return_value=runner,
        ),
        patch(
            "vie_plugin_lap_surf.business_logic.LapSurfDetONNX",
            side_effect=RuntimeError("detector failed"),
        ),
        pytest.raises(Exception, match="lap_surf 模型加载失败"),
    ):
        LapSurfJudgeApi(MagicMock())

    runner.close.assert_called_once_with()


def test_business_close_is_idempotent():
    from vie_plugin_lap_surf.business_logic import LapSurfJudgeApi

    detector = MagicMock()
    with (
        patch("vie_plugin_lap_surf.business_logic.create_inference_runner"),
        patch(
            "vie_plugin_lap_surf.business_logic.LapSurfDetONNX",
            return_value=detector,
        ),
    ):
        api = LapSurfJudgeApi(MagicMock())

    api.close()
    api.close()

    detector.close.assert_called_once_with()
