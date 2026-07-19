# vie-plugin-lap-surf

搭接面装配检测插件，识别 ROI、搭接面、螺母和螺丝并按几何归属判定结果。
插件通过 `vie.plugins` entry point 注册到 VIE `ScenarioRegistry`。

## API

- 路径：`POST /api/v1/lap_surf_detect`
- 表单字段：`file` 为图片，`json_data` 可传 `{}`
- 本场景不需要产品型号

响应沿用框架 `CommonResponse`，坐标由业务层输出像素值后统一归一化。

## 模型与配置

| 配置 | 默认值 |
| --- | --- |
| 检测模型 | `./weights/lap_surf/rec_yolo_v2.onnx` |
| 置信度阈值 | `0.4` |

模型不随插件仓库提交。运行目录必须能解析上述相对路径。

## 安装与运行

在框架仓库根目录执行：

```bash
conda run -n padocr pip install -e plugins/vie-plugin-lap-surf --no-deps
conda run -n padocr python plugins/vie-plugin-lap-surf/examples/run.py \
  /path/to/image.jpg
```

检测 runner 由框架统一创建，服务 shutdown 和示例退出时会释放资源。

## 测试

在本插件目录执行：

```bash
conda run -n padocr env PYTHONPATH=../..:. python -m pytest tests/ -v
```

变更记录见 [CHANGELOG.md](CHANGELOG.md)。
