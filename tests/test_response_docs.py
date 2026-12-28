"""响应文档示例与 mock 检测结果经过真实业务后处理的契约。"""
from types import SimpleNamespace

import numpy as np
import pytest

from services.base import Detection, DetectionResult, xyxy_region
from vie_plugin_lap_surf.response_docs import RESPONSE_EXAMPLES
from vie_plugin_lap_surf.rules import CLASS_NAMES
from vie_plugin_lap_surf.service import LapSurfService


@pytest.mark.parametrize("name", list(RESPONSE_EXAMPLES))
def test_documented_response_matches_business_postprocess(name):
    expected = RESPONSE_EXAMPLES[name]["result"]
    detections = [
        Detection(
            region=xyxy_region(
                [round(item["coordinate"][i] * 1000) for i in (0, 1, 4, 5)]
            ),
            score=item["accuracy"],
            class_id=CLASS_NAMES.index(item["scene"]),
            class_name=item["scene"],
        )
        for item in expected["detailList"]
        if item["coordinate"]
    ]
    raw = DetectionResult(detections=detections)
    ctx = SimpleNamespace(raw_result=raw, product_type='', image=np.zeros((1000, 1000, 3), np.uint8), w=1000, h=1000)
    api = object.__new__(LapSurfService)
    api.business_post_process(ctx)
    api.normalize_hook(ctx)
    actual = ctx.result.to_dict()
    assert actual["verdict"] == expected["verdict"]
    assert actual["status"] == expected["status"]
    assert actual["message"] == expected["message"]
    assert len(actual["detailList"]) == len(expected["detailList"])
    for item, documented in zip(actual["detailList"], expected["detailList"]):
        assert item["coordinate"] == pytest.approx(documented["coordinate"])
        assert {k: v for k, v in item.items() if k != "coordinate"} == {k: v for k, v in documented.items() if k != "coordinate"}
