"""请求示例与插件实际解析、输入转换保持一致。"""

import asyncio
import copy

import numpy as np

from vie_plugin_lap_surf.plugin import lap_surf_router


def test_document_example_matches_request_parser():
    router = lap_surf_router
    payload = copy.deepcopy(router.request_document_example)
    request = router.request_schema(payload)
    assert isinstance(request, router.request_document_model)
    assert request.model_dump(by_alias=True) == router.request_document_model.model_validate(payload).model_dump(by_alias=True)


def test_document_example_builds_inputs():
    router = lap_surf_router
    request = router.request_schema(copy.deepcopy(router.request_document_example))
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    inputs = router.get_inputs(request, image)
    assert router.request_document_example == {}
    assert inputs.image is image
