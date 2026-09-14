"""响应文档示例与 mock 检测结果经过真实业务后处理的契约。"""
from types import SimpleNamespace

import numpy as np
import pytest

from schemas.data_base import DetectResult
from vie_plugin_lap_surf.business_logic import LapSurfJudgeApi
from vie_plugin_lap_surf.response_docs import RESPONSE_EXAMPLES


@pytest.mark.parametrize("name", list(RESPONSE_EXAMPLES))
def test_documented_response_matches_business_postprocess(name):
    expected = RESPONSE_EXAMPLES[name]["result"]
    detections = [item for item in expected["detailList"] if item["coordinate"]]
    boxes = [[round(item["coordinate"][i] * 1000) for i in (0, 1, 4, 5)] for item in detections]
    raw = DetectResult(boxes=boxes, scores=[item["accuracy"] for item in detections],
                       class_names=[item["scene"] for item in detections])
    labels = {"roi": 0, "螺丝": 1, "螺母": 2, "搭接面": 3}
    raw.class_ids = [labels[item["scene"]] for item in detections]
    ctx = SimpleNamespace(raw_result=raw, product_type='', image=np.zeros((1000, 1000, 3), np.uint8), w=1000, h=1000)
    api = object.__new__(LapSurfJudgeApi)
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
