"""Configuration contract tests for the 2.0 ONNX Runtime lap-surf plugin."""

import pytest
from pydantic import ValidationError

from vie_plugin_lap_surf.config import LapSurfConfig, get_weight_paths


def test_config_defaults_and_weight_paths():
    config = LapSurfConfig(_env_file=None)

    assert config.model_path == "./weights/lap_surf/rec_yolo_v2.onnx"
    assert config.conf_threshold == 0.4
    assert config.nms_threshold == 0.5
    assert config.runner_models() == {
        "detector": "./weights/lap_surf/rec_yolo_v2.onnx",
    }
    assert get_weight_paths() == ["./weights/lap_surf/rec_yolo_v2.onnx"]


def test_config_reads_prefixed_environment(monkeypatch):
    monkeypatch.setenv("LAP_SURF_MODEL_PATH", "./weights/lap_surf/custom.onnx")
    monkeypatch.setenv("LAP_SURF_CONF_THRESHOLD", "0.55")
    monkeypatch.setenv("LAP_SURF_NMS_THRESHOLD", "0.6")

    config = LapSurfConfig(_env_file=None)

    assert config.model_path == "./weights/lap_surf/custom.onnx"
    assert config.conf_threshold == 0.55
    assert config.nms_threshold == 0.6
    assert get_weight_paths() == ["./weights/lap_surf/custom.onnx"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_path", ""),
        ("conf_threshold", "bad"),
        ("conf_threshold", -0.1),
        ("conf_threshold", 1.1),
        ("nms_threshold", -0.1),
        ("nms_threshold", 1.1),
    ],
)
def test_config_rejects_invalid_values(field, value):
    with pytest.raises(ValidationError):
        LapSurfConfig(_env_file=None, **{field: value})
