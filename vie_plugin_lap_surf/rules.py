"""Pure domain geometry matching and judgement rules for the lap-surf scene."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math

from services.base import Detection, InspectionVerdict, region_box
from utils import vision_logger


CLASS_NAMES: tuple[str, ...] = ("roi", "螺丝", "螺母", "搭接面")

REQUIRED_LAP_NUTS = 2
REQUIRED_ROI_NUTS = 4

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class LapSurfDetail:
    """One ordered output item; ``detection=None`` denotes a missing placeholder."""

    detection: Detection | None
    verdict: InspectionVerdict


@dataclass(frozen=True)
class LapSurfJudgement:
    """Overall scene verdict and ordered grouped details."""

    verdict: InspectionVerdict
    details: tuple[LapSurfDetail, ...]


@dataclass
class _RoiGroup:
    detection: Detection
    box: Box
    lap_joint: Detection | None = None
    lap_box: Box | None = None
    lap_nuts: list[Detection] = field(default_factory=list)
    nuts: list[Detection] = field(default_factory=list)
    screws: list[Detection] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return (
            self.lap_joint is not None
            and len(self.lap_nuts) == REQUIRED_LAP_NUTS
            and len(self.nuts) == REQUIRED_ROI_NUTS
        )


def _center(box: Box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def _contains_center(outer: Box, inner: Box) -> bool:
    cx, cy = _center(inner)
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def _pick_roi(
    target_box: Box,
    rois: Sequence[_RoiGroup],
    distance_fn: Callable[[Box, Box], float],
) -> tuple[_RoiGroup | None, int]:
    """Assign a target to its containing ROI, breaking overlaps by distance to lap_joint."""
    candidates = [roi for roi in rois if _contains_center(roi.box, target_box)]
    if len(candidates) == 1:
        return candidates[0], 1
    with_lap = [roi for roi in candidates if roi.lap_box is not None]
    if not with_lap:
        return None, len(candidates)
    best = min(with_lap, key=lambda roi: distance_fn(target_box, roi.lap_box))
    return best, len(candidates)


def _center_distance(a: Box, b: Box) -> float:
    ax, ay = _center(a)
    bx, by = _center(b)
    return math.hypot(ax - bx, ay - by)


def _right_edge_distance(screw_box: Box, lap_box: Box) -> float:
    sx, _ = _center(screw_box)
    return abs(sx - lap_box[2])


def judge_detections(detections: Sequence[Detection]) -> LapSurfJudgement:
    """Group lap joints, nuts, and screws into ROIs and derive PASS/FAIL verdicts."""
    rois: list[_RoiGroup] = []
    lap_joints: list[tuple[Detection, Box]] = []
    nuts: list[tuple[Detection, Box]] = []
    screws: list[tuple[Detection, Box]] = []

    for det in detections:
        box = region_box(det.region)
        if det.class_name == "roi":
            rois.append(_RoiGroup(detection=det, box=box))
        elif det.class_name == "搭接面":
            lap_joints.append((det, box))
        elif det.class_name == "螺母":
            nuts.append((det, box))
        elif det.class_name == "螺丝":
            screws.append((det, box))

    rois.sort(key=lambda roi: (roi.box[0], roi.box[1]))

    matched_nut_indices: set[int] = set()
    for lap_det, lap_box in lap_joints:
        lap_nuts: list[Detection] = []
        for idx, (nut_det, nut_box) in enumerate(nuts):
            if _contains_center(lap_box, nut_box):
                matched_nut_indices.add(idx)
                lap_nuts.append(nut_det)
        for roi in rois:
            if _contains_center(roi.box, lap_box):
                roi.lap_joint = lap_det
                roi.lap_box = lap_box
                roi.lap_nuts = lap_nuts
                break

    for idx, (nut_det, nut_box) in enumerate(nuts):
        if idx in matched_nut_indices:
            continue
        target_roi, candidate_count = _pick_roi(nut_box, rois, _center_distance)
        if candidate_count != 1:
            vision_logger.warning("螺母 可能超出 ROI 范围")
        if target_roi is not None:
            target_roi.nuts.append(nut_det)

    for screw_det, screw_box in screws:
        target_roi, _ = _pick_roi(screw_box, rois, _right_edge_distance)
        if target_roi is not None:
            target_roi.screws.append(screw_det)

    if not rois:
        return LapSurfJudgement(
            verdict=InspectionVerdict.FAIL,
            details=(LapSurfDetail(detection=None, verdict=InspectionVerdict.FAIL),),
        )

    details: list[LapSurfDetail] = []
    all_valid = True
    for roi in rois:
        roi_valid = roi.is_valid
        all_valid = all_valid and roi_valid
        details.append(
            LapSurfDetail(
                detection=roi.detection,
                verdict=InspectionVerdict.PASS if roi_valid else InspectionVerdict.FAIL,
            )
        )
        details.append(
            LapSurfDetail(
                detection=roi.lap_joint,
                verdict=(
                    InspectionVerdict.PASS
                    if roi.lap_joint is not None
                    else InspectionVerdict.FAIL
                ),
            )
        )
        details.extend(
            LapSurfDetail(detection=det, verdict=InspectionVerdict.PASS)
            for det in (*roi.lap_nuts, *roi.screws, *roi.nuts)
        )

    return LapSurfJudgement(
        verdict=InspectionVerdict.PASS if all_valid else InspectionVerdict.FAIL,
        details=tuple(details),
    )
