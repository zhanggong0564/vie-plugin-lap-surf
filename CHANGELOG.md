# Changelog

本插件变更记录遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.0.0/)
规范，版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

## [0.2.0] - 2026-12-28

### 变更

- 按 2.0 本地 ORT 分层架构重构插件为 `config` / `rules` / `service` / `plugin`：`LapSurfService` 直接使用框架 `YoloDetector` 并通过 `ScenarioBase.load_runners` 托管生命周期；将 `lap_surf_core.py` 中重复的 `BoundingBox`/`LapJoint`/`ROI` 及跨 ROI 归属循环收敛为纯领域模块 `rules.py`，移除旧 `business_logic.py`、`lap_surf_det.py`、`lap_surf_core.py` 与遗留 `confThreshold` 别名，框架依赖升级至 `vie-framework>=2.4.0`。
- 修复 editable 安装触发 Cython 编译问题，并为 Pydantic 配置方法补充 Cython `ignored_types` 兼容与契约测试。
- 通过 vie.weights 入口从场景配置提供部署所需的模型和元数据清单。

## [0.1.2] - 2026-09-14（Git tag: `v0.1.2`）

- 补充场景响应字段语义、整体判定与空结果规则，以及含明细的通过、不通过和边界响应示例；文档仅声明实际支持的 PASS/FAIL。

- 修复接口文档：声明实际请求模型、参数规则及可校验示例，由框架生成 Swagger 参数说明和响应示例。

### 变更

- 场景运行配置迁移到框架 `SceneSettings`，支持 `LAP_SURF_` 环境变量前缀及阈值校验。

## [0.1.1] - 2026-07-28

### 修复

- 修复无搭接面 ROI 时结果序列化触发螺母循环的问题。

### 变更

- 收敛 ROI、搭接面和紧固件详情序列化的重复结构，保持输出顺序与字段不变。
- 忽略本地运行日志目录，避免生成文件污染插件工作区。
- 场景注册迁移到框架 `ScenarioRegistry`。
- YOLO 检测器改为接收框架创建的推理 runner。
- 初始化失败时回滚 runner，正常退出时关闭检测资源。
- 新增 runner 注入、初始化回滚和关闭契约测试。
- 同步示例和配置中的模型路径，采用 `weights/{scene}/{task}_{arch}_v{N}` 命名规范。

## [0.1.0] - 2026-05-30

### 新增

- 将搭接面旧场景迁移为 `vie-plugin-lap-surf` 独立插件。
- 新增插件配置、路由、业务逻辑、单元测试和运行示例。
- 新增无搭接面 ROI 的回归测试。
- 新增框架与插件二进制 wheel 构建配置。
