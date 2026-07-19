"""lap_surf 插件单元测试：几何匹配有效性、business_post_process 契约、空检测。"""
import numpy as np
import pytest
from unittest.mock import patch, MagicMock

from schemas.inference_context import InferenceContext
from schemas.data_base import DetectResult
from vie_plugin_lap_surf.lap_surf_core import BoundingBox, ROI, LapJoint, match_all_targets

SHAPE = (1000, 1000, 3)


def _bb(x1, y1, x2, y2, cls, conf=0.9):
    return BoundingBox(x1, y1, x2, y2, cls, conf, SHAPE)


def test_roi_is_valid_full_match():
    roi = ROI(_bb(0, 0, 1000, 1000, 0))
    lap = LapJoint(100, 100, 500, 500, 3, 0.9, SHAPE)
    # 2 螺母中心落在搭接面内 + 4 螺母落在 ROI 内但搭接面外
    nuts = [
        _bb(150, 150, 200, 200, 2), _bb(400, 400, 450, 450, 2),         # in lap
        _bb(600, 600, 650, 650, 2), _bb(700, 700, 750, 750, 2),         # in roi only
        _bb(800, 800, 850, 850, 2), _bb(600, 100, 650, 150, 2),
    ]
    match_all_targets([roi], [lap], nuts, [])
    assert roi.lap_joint is lap
    assert len(roi.lap_joint.nuts) == 2
    assert len(roi.nuts) == 4
    assert roi.is_valid is True


def test_roi_invalid_when_nuts_insufficient():
    roi = ROI(_bb(0, 0, 1000, 1000, 0))
    lap = LapJoint(100, 100, 500, 500, 3, 0.9, SHAPE)
    nuts = [_bb(150, 150, 200, 200, 2), _bb(400, 400, 450, 450, 2)]  # 仅搭接面内 2 个，ROI 内 0 个
    match_all_targets([roi], [lap], nuts, [])
    assert roi.is_valid is False  # roi.nuts != 4


@pytest.fixture
def api():
    with (
        patch("vie_plugin_lap_surf.business_logic.create_inference_runner"),
        patch("vie_plugin_lap_surf.business_logic.LapSurfDetONNX"),
    ):
        from vie_plugin_lap_surf.business_logic import LapSurfJudgeApi
        yield LapSurfJudgeApi(MagicMock())


def test_business_post_process_valid(api):
    ctx = InferenceContext(image=np.zeros(SHAPE, np.uint8), h=1000, w=1000)
    boxes = [
        [0, 0, 1000, 1000],    # roi   cls0
        [100, 100, 500, 500],  # 搭接面 cls3
        [150, 150, 200, 200],  # 螺母 in lap
        [400, 400, 450, 450],  # 螺母 in lap
        [600, 600, 650, 650],  # 螺母 in roi
        [700, 700, 750, 750],
        [800, 800, 850, 850],
        [600, 100, 650, 150],
    ]
    ctx.raw_result = DetectResult(
        boxes=boxes, scores=[0.9] * 8, class_ids=[0, 3, 2, 2, 2, 2, 2, 2],
        class_names=["roi", "搭接面"] + ["螺母"] * 6,
    )
    api.business_post_process(ctx)
    assert ctx.result.status is True
    # detailList = roi(1) + 搭接面(1) + 搭接面螺母(2) + 螺丝(0) + ROI螺母(4) = 8
    assert len(ctx.result.detailList) == 8


def test_business_post_process_empty(api):
    ctx = InferenceContext(image=np.zeros(SHAPE, np.uint8), h=1000, w=1000)
    ctx.raw_result = DetectResult()
    api.business_post_process(ctx)
    assert ctx.result.status is False
    assert len(ctx.result.detailList) == 1


def test_to_dict_without_lap_joint_does_not_crash():
    # ROI 未匹配到搭接面（lap_joint=None）时 to_dict 不应 AttributeError
    roi = ROI(_bb(0, 0, 1000, 1000, 0))
    result = roi.to_dict()
    # bb 明细 + 搭接面空占位（无搭接面螺母循环）
    assert len(result) == 2
    assert result[1]["coordinate"] == []


def test_business_post_process_roi_without_lap_joint(api):
    # 检测到 ROI 但无搭接面：整体无效且不崩
    ctx = InferenceContext(image=np.zeros(SHAPE, np.uint8), h=1000, w=1000)
    ctx.raw_result = DetectResult(
        boxes=[[0, 0, 1000, 1000]], scores=[0.9], class_ids=[0], class_names=["roi"],
    )
    api.business_post_process(ctx)
    assert ctx.result.status is False
