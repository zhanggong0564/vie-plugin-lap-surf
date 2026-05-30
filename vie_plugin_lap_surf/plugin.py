"""entry_point 模块：导入 business_logic 触发工厂注册，并暴露 lap_surf_router。"""

import numpy as np

from routers.base_router import BaseRouter
from schemas import EmptyRequest
from schemas.data_base import InputParamsBusiness
from . import business_logic  # noqa: F401  导入即触发 @detection_factory.register("lap_surf")


class LapSurfRouter(BaseRouter):
    def __init__(self, router_name, api_path, summary, description, detector_type, tag=None):
        super().__init__(router_name, api_path, summary, description, detector_type, tag=tag)

    def request_schema(self, json_dict):
        return EmptyRequest(**json_dict)

    def get_inputs(self, request_params: EmptyRequest, image: np.ndarray):
        return InputParamsBusiness(image=image)


lap_surf_router = LapSurfRouter(
    router_name="lap_surf_router",
    api_path="/lap_surf_detect",
    summary="搭接面检测接口",
    description="检测搭接面/螺母/螺丝并按几何归属判定装配有效性",
    detector_type="lap_surf",
    tag="搭接面检测",
)
