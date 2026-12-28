"""Pure domain geometry and judgement unit tests for the lap-surf plugin."""

from services.base import Detection, InspectionVerdict, xyxy_region
from vie_plugin_lap_surf.rules import CLASS_NAMES, judge_detections


def _det(name: str, box: list[float], score: float = 0.9) -> Detection:
    return Detection(
        region=xyxy_region(box),
        score=score,
        class_id=CLASS_NAMES.index(name),
        class_name=name,
    )


def _full_valid_detections() -> list[Detection]:
    return [
        _det("roi", [0, 0, 1000, 1000]),
        _det("搭接面", [100, 100, 500, 500]),
        # 2 nuts inside lap joint
        _det("螺母", [150, 150, 200, 200]),
        _det("螺母", [400, 400, 450, 450]),
        # 4 nuts inside ROI only
        _det("螺母", [600, 600, 650, 650]),
        _det("螺母", [700, 700, 750, 750]),
        _det("螺母", [800, 800, 850, 850]),
        _det("螺母", [600, 100, 650, 150]),
    ]


def test_full_match_passes_with_ordered_details():
    judgement = judge_detections(_full_valid_detections())

    assert judgement.verdict is InspectionVerdict.PASS
    assert [
        (d.detection.class_name if d.detection else None, d.verdict)
        for d in judgement.details
    ] == [
        ("roi", InspectionVerdict.PASS),
        ("搭接面", InspectionVerdict.PASS),
        ("螺母", InspectionVerdict.PASS),
        ("螺母", InspectionVerdict.PASS),
        ("螺母", InspectionVerdict.PASS),
        ("螺母", InspectionVerdict.PASS),
        ("螺母", InspectionVerdict.PASS),
        ("螺母", InspectionVerdict.PASS),
    ]


def test_insufficient_roi_nuts_fails():
    judgement = judge_detections(
        [
            _det("roi", [0, 0, 1000, 1000]),
            _det("搭接面", [100, 100, 500, 500]),
            _det("螺母", [150, 150, 200, 200]),
            _det("螺母", [400, 400, 450, 450]),
        ]
    )

    assert judgement.verdict is InspectionVerdict.FAIL
    assert judgement.details[0].verdict is InspectionVerdict.FAIL
    assert judgement.details[1].verdict is InspectionVerdict.PASS


def test_empty_detections_emit_fail_placeholder():
    judgement = judge_detections([])

    assert judgement.verdict is InspectionVerdict.FAIL
    assert len(judgement.details) == 1
    assert judgement.details[0].detection is None
    assert judgement.details[0].verdict is InspectionVerdict.FAIL


def test_roi_without_lap_joint_emits_missing_lap_placeholder():
    judgement = judge_detections([_det("roi", [0, 0, 1000, 1000])])

    assert judgement.verdict is InspectionVerdict.FAIL
    assert len(judgement.details) == 2
    assert judgement.details[0].detection is not None
    assert judgement.details[0].verdict is InspectionVerdict.FAIL
    assert judgement.details[1].detection is None
    assert judgement.details[1].verdict is InspectionVerdict.FAIL


def test_overlapping_rois_break_nut_and_screw_ties_by_lap_distance():
    # Two overlapping ROIs: left ROI [0..600], right ROI [400..1000]
    # Left lap_joint at [50..250], right lap_joint at [700..900]
    # Nut in overlap at center (500, 500) is closer to right lap center (800, 500) than left (150, 500) -> right
    # Screw in overlap at center (460, 500) is closer to left lap right-edge (250) than right lap right-edge (900) -> left
    judgement = judge_detections(
        [
            _det("roi", [400, 0, 1000, 1000]),
            _det("roi", [0, 0, 600, 1000]),
            _det("搭接面", [50, 400, 250, 600]),
            _det("搭接面", [700, 400, 900, 600]),
            _det("螺母", [490, 490, 510, 510]),
            _det("螺丝", [450, 490, 470, 510]),
        ]
    )

    # ROIs sorted by (x1, y1): left ROI first, then right ROI
    names = [d.detection.class_name if d.detection else None for d in judgement.details]
    assert names == ["roi", "搭接面", "螺丝", "roi", "搭接面", "螺母"]


def test_screw_and_nut_outside_all_rois_do_not_crash():
    judgement = judge_detections(
        [
            _det("roi", [0, 0, 200, 200]),
            _det("螺母", [500, 500, 520, 520]),
            _det("螺丝", [600, 600, 620, 620]),
        ]
    )

    assert judgement.verdict is InspectionVerdict.FAIL
    assert len(judgement.details) == 2
