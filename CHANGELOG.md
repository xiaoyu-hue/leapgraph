# 变更日志

本项目所有重要变更均记录于此文件。

格式遵循 [Keep a Changelog 1.1.0](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循[语义化版本 2.0.0](https://semver.org/lang/zh-CN/spec/v2.0.0.html)。每条变更按类型归类：新增（Added）、变更（Changed）、修复（Fixed）、废弃（Deprecated）、移除（Removed）、安全（Security）。版本按时间倒序排列。

## [未发布]

尚无变更。

## [0.1.0] - 2026-12-01

首个可用版本，完成从经验数据学习概念关联、执行概率跳跃、检测闭环的完整链路。

### 新增

- **数据结构层**：`Edge`、`Graph`、`LearningParams`、`WalkParams`、`WalkStep`、`WalkResult`，以及统一异常基类 `LeapGraphError`。
- **核心算法层**：
  - `learning.py`：共现统计与 PPMI（Positive Pointwise Mutual Information，正点互信息）权重学习，支持加一平滑与权重下限过滤。
  - `walking.py`：带温度的 softmax 采样与随机游走，随机源外部注入，输出逐步可解释的候选概率。
  - `cycles.py`：简单环枚举与规范化去重，可设最大环长度。
- **输入输出层**：`corpus.py` 经验数据加载与清洗；`serialize.py` 图 JSON 读写与格式版本校验。
- **应用层**：`LeapGraph` 门面类，统一加载、学习、跳跃、闭环、保存流程。
- **命令行**：`learn`、`walk`、`cycles`、`demo`、`--version` 五个子命令，异常映射为退出码。
- **测试**：74 项单元测试，行覆盖率 96%。
- **示例**：`episodes.json` 经验数据与 `demo.py` 端到端脚本。
- **项目文档**：产品需求文档、系统架构设计文档、实施计划方案、API 接口文档、数据模型与数据字典。
- **许可**：代码采用 PolyForm Noncommercial 1.0.0，文档采用 CC BY-NC 4.0，版权署名 xiaoyu-hue。

### 技术基线

- Python 3.15.x（最低 3.15），零第三方运行时依赖。
- src 布局与四层单向依赖架构（数据层 → 核心层 → 输入输出层 → 应用层 → 适配层）。

> v0.1.0 已于 2026-12-01 正式发布，发行包见仓库 Releases 页面。
