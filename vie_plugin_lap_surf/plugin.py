"""Entry point: register the scene and expose ``lap_surf_router``."""

import numpy as np

from routers.base_router import BaseRouter
from schemas.inspection import InspectionVerdict
from .response_docs import RESPONSE_EXAMPLES, RESPONSE_NOTES
from schemas import EmptyRequest
from schemas.data_base import InputParamsBusiness
from . import business_logic  # noqa: F401  触发 ScenarioRegistry 注册


class LapSurfRouter(BaseRouter):
    response_document_verdicts = (InspectionVerdict.PASS, InspectionVerdict.FAIL)
    response_document_notes = RESPONSE_NOTES
    response_document_examples = RESPONSE_EXAMPLES
    request_document_model = EmptyRequest
    request_document_example = {}
    request_document_notes = "本场景仅根据图片检测，不需要产品或型号参数；仍须提交 json_data={}。"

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
