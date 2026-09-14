"""场景响应文档：合成示例，保留实际业务字段和判定语义。"""

from schemas.data_base import DetectionItem, MoMResult


RESPONSE_NOTES = (
    '### 场景明细与判定规则\n\n明细 scene 为 roi、搭接面、螺母、螺丝；name 当前为空字符串，accuracy 为目标检测置信度。明细按 R'
    'OI 分组展开，roi 项反映该区域的装配结论，目标项反映几何匹配情况，不能把所有明细布尔值直接当作整体规则。当前有效 ROI 要求存在搭接面、搭接面内'
    '螺母为 2 个、ROI 另外归属的螺母为 4 个；螺丝数量当前不参与该有效性条件。所有 ROI 有效才整体 PASS。未检出 ROI 时返回一个 FAI'
    'L 占位项，scene 为空、coordinate=[]、accuracy=0；缺失搭接面也可能产生空坐标项。\n\n本场景默认 coordinate 为原'
    '图宽高归一化的四边形八个数：[x1,y1,x2,y2,x3,y3,x4,y4]，矩形按左上、右上、右下、左下排列；x 乘原图宽、y 乘原图高可还原像素。'
    '缺失项可以为 []，不得当作原点检测框。color 是显示颜色，不作为判定依据；以 verdict 为准。vis_image 为可选 JPEG data'
    ' URI，关闭可视化或绘制失败时可为空；示例使用空字符串，不填伪造 base64。 当前这些示例场景的公共 ocr_tokens 为 null；不要把内'
    '部 OCR 结构当作既有接口字段。'
)


def _result():
    items = [DetectionItem(status=True, scene="roi", accuracy=0.98,
                           coordinate=[0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9]),
             DetectionItem(status=True, scene="搭接面", accuracy=0.97,
                           coordinate=[0.2, 0.2, 0.5, 0.2, 0.5, 0.5, 0.2, 0.5])]
    for x, y in [(0.25, 0.3), (0.4, 0.3), (0.6, 0.3), (0.75, 0.3), (0.6, 0.6), (0.75, 0.6)]:
        items.append(DetectionItem(status=True, scene="螺母", accuracy=0.95,
                                   coordinate=[x, y, x + 0.04, y, x + 0.04, y + 0.04, x, y + 0.04]))
    return MoMResult(status=True, message="success", detailList=items).to_dict()


RESPONSE_EXAMPLES = {
    "PASS": {"summary": "通过：一个搭接区域的六个螺母归属满足规则", "result": _result()},
    "FAIL": {"summary": "不通过：ROI 缺少搭接面和螺母", "result": MoMResult(
        status=False, message="failed", detailList=[
            DetectionItem(status=False, scene="roi", accuracy=0.97,
                          coordinate=[0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9]),
            DetectionItem(status=False),
        ],
    ).to_dict()},
    "NO_ROI": {"summary": "未检出区域：FAIL 空坐标占位项", "result": MoMResult(
        status=False, message="failed", detailList=[DetectionItem(status=False)],
    ).to_dict()},
}
