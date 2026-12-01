# 变更日志

本项目所有重要变更均记录于此文件。

格式遵循 [Keep a Changelog 1.1.0](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循[语义化版本 2.0.0](https://semver.org/lang/zh-CN/spec/v2.0.0.html)。每条变更按类型归类：新增（Added）、变更（Changed）、修复（Fixed）、废弃（Deprecated）、移除（Removed）、安全（Security）。版本按时间倒序排列。

## [未发布]

尚无变更。

## [0.3.0] - 2026-12-01

新增文本摄入能力：项目首次能直接吃纯文本，不再要求手工编写经验数据。

### 新增

- **`ingest` 子命令**：把 `.txt` / `.md` 转成经验数据 JSON。按句（默认）或按段切分，jieba 词性分词，停用词与词性白名单双过滤，片段内去重，输出可直接交给 `learn`。
- **`leapgraph.io.ingest` 模块**：`build_episodes()`、`ingest_file()`、`split_units()`、`load_stopwords()`、`IngestParams`、`IngestError`，全部从 `leapgraph` 顶层导出。
- **可注入分词器**：`build_episodes()` 接受 `tokenizer` 参数，替换 jieba 无需改动库代码，测试也不必依赖 jieba。
- **可选依赖**：`pip install leapgraph[ingest]` 安装 jieba；不安装时核心库与其余子命令完全不受影响，调用 `ingest` 时才提示安装方式。
- **领域适配**：`--stopwords` 追加停用词，`--userdict` 加载 jieba 自定义词典，`--max-terms` 对长句按窗口切分（25% 重叠）。

### 变更

- **版本**：0.2.0 → 0.3.0。新增功能，无破坏性变更。
- **测试**：113 项（新增 34 项），行覆盖率 96%。
- **文档**：README 增补摄入流程、真实输出与已知限制；`--version` 断言改为读取 `__version__`，发版不再需要改测试。

### 已知限制

- 918 字散文只能学出 12–17 条边，图过稀时跳跃会在少量节点间往返；建议语料在万字量级。
- 泛化动词与比喻词仍可能进入图，需用 `--stopwords` 校正。
- jieba 面向现代汉语，古文分词需自建词典。

## [0.2.0] - 2026-12-01

修复权重学习算法的稀有词虚高缺陷。真实数据验证发现 v0.1 的 PPMI 会把"只同框一次的冷门概念对"判为最强关联（该缺陷经受控实验证实）。

### 修复

- **权重算法**：`learning.py` 从 PPMI 改用 NPMI（归一化点互信息）。边缘概率与联合概率统一按片段数归一，权重稳定在 [0,1]，修正冷门概念对权重虚高的问题；`P(a,b)=1` 的完全绑定场景给上界 1.0，避免退化为 0。
- **偶然搭配过滤**：`LearningParams` 新增 `min_cooccurrence`（共现次数下限，默认 2），只同框一次的概念对不建边；`learn` 子命令新增 `--min-cooccurrence` 参数。
- **序列化**：图文件的 `params` 增加 `min_cooccurrence` 字段；读取旧文件缺此字段时按 1 兼容（v0.1 行为）。

### 变更

- **测试**：新增 5 项稀有词修复回归断言（高频关联权重更高、共现下限过滤、权重值域 [0,1]、共现增加不降权），共 79 项单元测试，行覆盖率 95%。
- **文档**：README 同步算法说明、真实输出与参数表；版本号升至 0.2.0。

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
