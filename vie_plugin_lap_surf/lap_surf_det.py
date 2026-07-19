"""搭接面检测器：YOLO det（4 类：roi/螺丝/螺母/搭接面）。"""

from services.inference import InferenceRunner
from services.yolo import YoloInfer


class LapSurfDetONNX(YoloInfer):
    def __init__(
        self,
        runner: InferenceRunner,
        nc,
        confThreshold=0.5,
        nmsThreshold=0.5,
        task="det",
    ):
        super().__init__(
            nc=nc,
            runner=runner,
            confThreshold=confThreshold,
            nmsThreshold=nmsThreshold,
            task=task,
        )
        self.id2name = {0: "roi", 1: "螺丝", 2: "螺母", 3: "搭接面"}
