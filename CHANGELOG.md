# Changelog

本插件变更记录遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.0.0/)
规范，版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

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
