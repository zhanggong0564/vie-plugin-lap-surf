"""搭接面检测器：YOLO det（4 类：roi/螺丝/螺母/搭接面），适配无状态 YoloOnnxInfer。"""

from services.yolo import YoloOnnxInfer


class LapSurfDetONNX(YoloOnnxInfer):
    def __init__(self, model_path, nc, confThreshold=0.5, nmsThreshold=0.5, task="det"):
        super().__init__(model_path, nc, confThreshold, nmsThreshold, task)
        self.id2name = {0: "roi", 1: "螺丝", 2: "螺母", 3: "搭接面"}
