# LeapGraph

> 从经验数据中学习概念关联、执行带温度的随机跳跃、并检测闭环的 Python 算法库。核心零依赖，扩散可选加速。

![Python](https://img.shields.io/badge/Python-3.11%20to%203.15-blue)
![版本](https://img.shields.io/badge/version-0.6.0-green)
![测试](https://img.shields.io/badge/tests-193%20passed-brightgreen)
![覆盖率](https://img.shields.io/badge/coverage-95%25-brightgreen)
![依赖](https://img.shields.io/badge/core%20deps-none-brightgreen)
![CI](https://github.com/xiaoyu-hue/leapgraph/actions/workflows/ci.yml/badge.svg)
![代码许可](https://img.shields.io/badge/code-PolyForm%20NC%201.0.0-orange)
![文档许可](https://img.shields.io/badge/docs-CC%20BY--NC%204.0-orange)

## 目录

- [项目简介](#项目简介)
- [核心特性](#核心特性)
- [快速开始](#快速开始)
- [效果与边界](#效果与边界)
- [安装](#安装)
- [使用指南](#使用指南)
  - [Python API](#python-api)
  - [命令行](#命令行)
- [核心概念](#核心概念)
- [数据格式](#数据格式)
- [项目结构](#项目结构)
- [文档导航](#文档导航)
- [开发与测试](#开发与测试)
- [技术基线](#技术基线)
- [已知限制](#已知限制)
- [致谢](#致谢)
- [许可与署名](#许可与署名)

## 项目简介

LeapGraph 解决一个具体问题：给定一批"哪些概念曾一起出现"的经验数据，自动学出一张带权重的关联图，在这张图上模拟"跳跃式联想"，并找出其中首尾相接的闭环。

它不预设任何概念之间的关系。所有边的权重都由数据计算得出——同一批数据必然得到同一张图，换一批数据则图随之改变。这一点使它区别于把规则写死的演示程序：连接是学出来的，不是编出来的。

典型用途包括：概念联想建模、语义网络的探索性分析、关联规则的可视化前处理，以及作为"网状 / 跳跃 / 闭环"这一类思维模型的算法研究基座。

## 核心特性

- **文本摄入**：`ingest` 子命令把纯文本切成概念片段——文末注释自动剥离、按句或按段切分、jieba 词性分词、停用词与词性双过滤、片段内去重，输出可直接交给 `learn` 的经验数据。分词器可替换，核心库仍保持零依赖。
- **数据驱动的权重学习**：以共现统计与 NPMI（归一化点互信息）计算边权，权重稳定在 [0,1]，支持加一平滑、权重下限与共现次数下限过滤；只同框一次的偶然搭配不会建边。
- **带温度的跳跃**：以 softmax 按边权采样下一步；温度越低越接近确定性选择，越高越随机，用单一参数刻画"逻辑"与"跳跃"之间的过渡。
- **可解释的每一步**：一次游走不仅返回路径，还记录每一步所有候选节点的采样概率与实际选择，便于解释"为什么这样跳"。
- **全图相关度排序**：个性化 PageRank（PPR）从种子出发按边权扩散至收敛，给出全图每个节点的相关度分数与稳定排序。与游走互补——游走回答"跳了哪几步"，扩散回答"最相关的 N 个是谁"。无随机源，同输入必同输出。
- **按度数路由的相关查询**：`related()` 按种子连接度自动在「一阶邻居排序」与「扩散补全」之间切换。种子周围信息足够时信一阶，孤立时才动用多跳——这条规则来自离线评测，不是拍脑袋。
- **健壮的文本摄入**：全角字母数字在分词前统一转半角（`阿Ｑ` → `阿Q`），中文标点原样保留，避免"主角进不了图"这类静默失败。
- **闭环检测**：枚举图中的简单环（长度下限为 3，排除 A→B→A 的往返），按节点序列规范化去重，可设最大环长度。
- **核心零第三方依赖**：默认安装只用 Python 标准库；`[fast]` 与 `[ingest]` 是可选加速层，不装也能跑完整流程。
- **双入口**：Python API 与命令行共享同一套应用层逻辑，行为一致。
- **可复现**：随机种子外部注入，固定种子后游走结果完全一致。

## 快速开始

三步跑通完整流程（需 Python 3.11 及以上）：

```bash
# 1. 安装（要从纯文本摄入概念时加 [ingest]）
pip install -e ".[ingest]"

# 2. 用内置数据看一遍全流程（学习 → 邻居 → 跳跃 → 闭环）
leapgraph demo

# 3. 从自己的文本提取概念片段（需 [ingest]）
leapgraph ingest -i 我的笔记.txt -o episodes.json

# 4. 学习成图，再跳跃与查环
leapgraph learn -i episodes.json -o graph.json
leapgraph walk  -g graph.json -s 月色 -n 5 -t 1.0 --seed 42
leapgraph cycles -g graph.json --max-length 3
```

也可以直接从已有的经验数据开始（跳过第 3 步）：

```bash
leapgraph learn -i examples/episodes.json -o graph.json
```

`leapgraph demo` 的真实输出：

```text
学习结果：7 个节点，9 条边

月色的邻居：
  思念: 1.000
  中秋: 1.000

从月色跳跃 5 步（种子 42）：
  月色 → 中秋 → 月色 → 思念 → 月色 → 中秋

闭环：8 个
  中秋 → 思念 → 月色 → 中秋
  大树 → 家 → 房屋 → 大树
  ...
```

## 效果与边界

这一节回答一个库通常回避的问题：**它到底准不准。**

### 实测数字

在鲁迅小说集（24 万字 → 5,346 个概念、79,340 条边）上，取 10 个人物与物件做种子，人工标注 100 组"应该相关"的概念，比较各方法返回的前 10 名：

| 方法 | P@10 | MRR |
|---|---|---|
| 共现次数排序 | 0.160 | 0.450 |
| NPMI 一阶邻居 | 0.190 | 0.574 |
| 随机游走落点统计 | 0.080 | 0.270 |
| PPR 扩散 | 0.170 | 0.362 |
| PPR ÷ 度数^0.5 | 0.120 | 0.238 |
| **按度数路由（`related()` 默认）** | **0.220** | **0.599** |

**P@10 = 0.220 是什么意思**：给出 10 个推荐，平均 2.2 个被标注者认可。这是**探索工具**的精度，不是知识图谱的精度——它适合"给我几个方向去翻原文"，不适合直接当答案用。

### 三个必须知道的限制

1. **样本小、未经 held-out**。10 个种子、100 个判断，95% 置信区间约 ±0.08；路由阈值又是从同一批种子上选出来的，存在过拟合。第二批盲测（19 个新种子、408 个候选，换到《故事新编》）已备好，尚未完成标注。
2. **只在一种文体上验证过**。数字全部来自鲁迅小说集。换到技术文档、笔记、论文，结果会变，方向未知。
3. **规模上限未知**。5,346 节点是实测过的最大规模。十万节点时内存占用、迭代收敛速度、矩阵缓存是否仍然有效，都没有测过。

### 什么时候不该用它

- 需要**确定性答案**的场景（医疗、法律、事实核查）——它产出的是联想，不是事实
- 语料不足万字——边太稀，跳跃会在两三个节点之间打转
- 需要**跨语言**或**跨领域**关联——当前没有证据支持

## 安装

### 环境要求

- **Python 3.11 – 3.15**（`requires-python = ">=3.11"`）。CI 在三个平台各跑五个版本，均需通过。
  3.11 支持到 2027 年 10 月；对 3.10 的支持已放弃，因为它已于 2026 年 10 月停止安全更新。
- **核心零依赖**：只装本库时，建图、NPMI、游走、扩散（纯 Python）、相关查询全部可用。

### 安装方式（按需选一层）

```bash
pip install leapgraph                  # 零依赖，任何环境都能装
pip install "leapgraph[fast]"          # + numpy/scipy，扩散快约 100 倍
pip install "leapgraph[ingest]"        # + jieba，从纯文本建图
pip install "leapgraph[fast,ingest]"   # 两者都要
pip install "leapgraph[dev]"           # 开发：测试、覆盖率、类型检查
```

| 组合 | 装了什么 | 扩散后端 | 适用场景 |
|---|---|---|---|
| 默认 | 仅标准库 | 纯 Python | 嵌入式、审计环境、PyPy、Alpine |
| `[fast]` | numpy + scipy | CSR 稀疏矩阵 | 服务端、批量查询、大图 |
| `[ingest]` | jieba | 不变（取决于是否另装 `[fast]`） | 从中文文本建图 |

扩展层是**可选加速**，不是功能前置：没装 numpy/scipy 时 `diffuse()` 自动退回纯 Python，
结果一致（归一化分数差在 1e-16 量级），只是慢。返回值里的 `backend` 字段会告诉你实际走了哪条路。

### 从源码安装

```bash
cd <项目根目录>
pip install -e ".[dev]"
```

安装完成后验证：

```bash
leapgraph --version
# 预期输出：leapgraph 0.6.0
```

`leapgraph` 命令由 `pyproject.toml` 中的 `[project.scripts]` 注册；若命令未出现在 PATH 中，可用 `python -m leapgraph.cli` 等价调用。

### 安装文本摄入依赖（可选）

从纯文本提取概念需要中文分词：

```bash
pip install -e ".[ingest]"
```

不装也能用全部核心能力——`ingest` 之外的子命令与 Python API 都不依赖任何第三方包；调用 `ingest` 时会提示安装方式而不是抛导入错误。

### 安装测试依赖（可选）

```bash
pip install -e ".[dev]"
```

`[test]` 只含 pytest 与 jieba，够跑功能测试；要执行下文的覆盖率统计与类型检查，必须用 `[dev]`（它额外装了 pytest-cov 与 mypy）。

## 使用指南

### Python API

`LeapGraph` 是统一入口，封装加载、学习、跳跃、闭环、保存的全流程。

从经验片段学习并跳跃：

```python
from leapgraph import LeapGraph, WalkParams

episodes = [
    ["月色", "思念", "中秋"],
    ["月色", "思念", "中秋"],
    ["大树", "木材", "房屋", "家"],
]

lg = LeapGraph.from_episodes(episodes)

# 查看某节点的邻居及其权重（由数据学出，非预设）
print(lg.graph.neighbors("月色"))

# 从"月色"跳 5 步，固定种子以复现
result = lg.walk("月色", WalkParams(steps=5, temperature=1.0, seed=42))
print(" → ".join(result.path))

# 查看每一步的候选概率与实际选择
for step in result.steps:
    print(step.source, step.candidates, "→", step.chosen)
```

从文件加载与保存：

```python
from leapgraph import LeapGraph, LearningParams

# 从经验数据文件学习
lg = LeapGraph.from_file("examples/episodes.json", LearningParams(smoothing=True))
lg.save("graph.json")

# 从图文件恢复（追加数据、换参数重新跳跃，无需重新学习）
lg2 = LeapGraph.load("graph.json")
print(len(lg2.graph.nodes), "个节点，", len(lg2.graph.edges), "条边")
```

闭环检测：

```python
cycles = lg.cycles(max_length=3)
for cycle in cycles[:5]:
    print(" → ".join(cycle) + " → " + cycle[0])
```

全图相关度排序：

```python
from leapgraph import DiffusionParams

# 从"月色"出发扩散，返回全图每个节点的相关度分数与稳定排序
# 与 walk() 的区别：walk() 给一条路径，diffuse() 给一个排名
result = lg.diffuse("月色", DiffusionParams(damping=0.85))
for node, score in result.top(5):
    print(f"{node}: {score:.6f}")

# 支持多个种子同时扩散（质量按种子均分）
result = lg.diffuse(["月色", "思念"])
print(result.ranking[:10])
```

`top(k)` 默认剔除种子本身——种子恒为第一名，不参与命中统计，这是检索评测的常规做法。

相关概念查询（推荐入口）：

```python
result = lg.related("闰土")
print(result.method)       # neighbors：走一阶邻居；diffusion：走扩散补全
print(result.seed_degree)  # 种子度数，决定走哪条路的指标
for node, score in result.top(10):
    print(f"{node}: {score:.4f}")
```

`related()` 按种子度数自动选策略，不需要调用方自己判断该用哪个方法：

| 种子度数 | 策略 | 依据 |
|---|---|---|
| ≥ 4（默认阈值） | 一阶 NPMI 邻居排序 | 图干净时，一阶邻居本身就是最相关的答案 |
| < 4 | PPR 扩散，分数 ÷ 度数^0.5 | 只有一两个邻居时，一阶排序等于没有排序，必须多跳补全 |

这条规则来自 10 个种子、100 个标注组的离线评测：整体 P@10 从 0.190 提到 0.220，MRR 从 0.574 提到 0.599；在孤立种子上，扩散是一阶的四倍。阈值取 2–16 结果完全一致，不是精调出来的。

> **这组数字未经 held-out 验证。** 阈值正是从这 10 个种子上选出来的，存在过拟合可能；10 个种子时 P@10 的 95% 置信区间约 ±0.08，精度只够判断数量级。第二批盲测（19 个新种子、408 个候选，换到《故事新编》）已备好，尚未完成标注。详见[效果与边界](#效果与边界)。

### 命令行

| 子命令 | 作用 | 主要参数 |
|---|---|---|
| `ingest` | 从纯文本提取概念片段 | `-i` 输入文本，`-o` 输出 JSON，`--unit` 切分单位（sentence/paragraph），`--no-pos` 关闭词性过滤，`--min-length` 词长下限，`--max-terms` 单片段词数上限，`--keep-appendix` 保留文末注释，`--stopwords` 追加停用词，`--userdict` 自定义词典 |
| `learn` | 从经验数据学习并保存图 | `-i` 输入 JSON，`-o` 输出 JSON，`--no-smoothing` 关闭平滑，`--min-cooccurrence` 共现次数下限（默认 2） |
| `walk` | 从起点执行带温度的跳跃 | `-g` 图文件，`-s` 起点，`-n` 步数，`-t` 温度，`--seed` 种子 |
| `cycles` | 枚举图中的闭环 | `-g` 图文件，`--max-length` 最大环长度 |
| `diffuse` | 从种子扩散，输出全图相关度排序 | `-g` 图文件，`-s` 种子（可重复），`-k` 前 k 名，`--damping` 阻尼系数，`--include-seeds` 结果含种子 |
| `related` | 查询最相关概念，自动选策略 | `-g` 图文件，`-s` 种子，`-k` 前 k 名，`--degree-threshold` 路由阈值，`--hub-penalty` 枢纽惩罚 |
| `demo` | 用内置数据跑通全流程 | 无 |
| `--version` | 打印版本号 | 无 |

从真实文本摄入的真实输出（918 字现代散文，句为单位）：

```text
$ leapgraph ingest -i 我的笔记.txt -o episodes.json
提取完成：42 个片段，184 个概念 → episodes.json
```

生成的 `episodes.json` 节选：

```json
{
  "episodes": [
    ["故乡", "秋天", "稻田", "金黄", "母亲", "院子", "玉米"],
    ["月亮", "院子", "爷爷", "竹椅", "槐树", "故事"]
  ],
  "meta": {
    "source": "我的笔记.txt",
    "unit": "sentence",
    "use_pos": true,
    "episode_count": 42,
    "concept_count": 184
  }
}
```

`meta` 只用于自查，`learn` 只读 `episodes`。分词与过滤规则见[核心概念](#核心概念)与 `IngestParams` 的参数说明。

用 `examples/episodes.json` 的真实输出：

```text
$ leapgraph learn -i examples/episodes.json -o graph.json
学习完成：7 个节点，9 条边 → graph.json

$ leapgraph walk -g graph.json -s 月色 -n 5 -t 1.0 --seed 42
月色 → 思念 → 中秋 → 思念 → 中秋 → 月色
  第1步 月色: [中秋=0.432, 思念=0.568] → 选 思念
  第2步 思念: [中秋=0.432, 月色=0.568] → 选 中秋
  第3步 中秋: [思念=0.500, 月色=0.500] → 选 思念
  第4步 思念: [中秋=0.432, 月色=0.568] → 选 中秋
  第5步 中秋: [思念=0.500, 月色=0.500] → 选 月色

$ leapgraph cycles -g graph.json --max-length 3
发现 5 个闭环：
  中秋 → 思念 → 月色 → 中秋
  大树 → 家 → 房屋 → 大树
  大树 → 家 → 木材 → 大树
  大树 → 房屋 → 木材 → 大树
  家 → 房屋 → 木材 → 家
```

**退出码**：0 成功；1 未预期错误；2 输入数据或参数错误；3 图文件版本不兼容；4 起点不在图中。脚本可直接依赖退出码做自动化判断。

## 核心概念

| 概念 | 含义 | 对应实现 |
|---|---|---|
| 文本摄入 | 把纯文本切成概念片段，是 `learn` 的上游 | `ingest.py` 切分 + 分词 + 过滤 |
| 联想图 | 由节点（概念）与边（关联）构成的结构 | `Graph`、`Edge` |
| 关联学习 | "一起出现"的概念之间建立更强的边 | `learning.py` 共现统计 + NPMI |
| 跳跃 | 按边权概率从当前节点走到邻居 | `walking.py` 温度采样 + 随机游走 |
| 闭环 | 从一点出发沿边绕回自身的路径 | `cycles.py` 简单环枚举 |

**权重如何学出**：统计每对概念的经验共现次数，用 NPMI（归一化点互信息）衡量关联强度，权重落在 [0,1]——两个概念越倾向于"绑定出现"，权重越高。相比 v0.1 的 PPMI，NPMI 修正了冷门概念对权重虚高的缺陷；共现次数低于 `min_cooccurrence`（默认 2）的偶然搭配不建边，权重低于 `min_weight` 的边被丢弃，加一平滑避免零概率。

**温度如何起作用**：跳转概率正比于 `exp(边权 / 温度)` 并经 softmax 归一化。温度趋近 0 时几乎总走最强连接（确定性，近似"逻辑"）；温度升高时各邻居概率趋于均匀（随机性，近似"跳跃"）。

**闭环如何去重**：同一组节点构成环，无论从哪个节点起、顺时针还是逆时针，都归一化为同一个规范序列，只计一次。长度小于 3 的往返（A→B→A）不计为环。

**概念如何提取**：文本先按句或按段切开，每段交给 jieba 做词性分词，再依次过三道筛——停用词表（代词、助词、连词与泛化动词）、词性白名单（名词、动词、形容词、成语、时间词、处所词、英文）、片内去重。过滤后不足两个概念的片段直接丢弃，因为单个概念产生不了任何共现。三个环节都可配置：`--stopwords` 追加领域停用词，`--userdict` 补充领域术语，`--no-pos` 关闭词性过滤。

## 数据格式

### 经验数据（输入）

一个 JSON 对象，`episodes` 是若干片段的数组，每个片段是一组共同出现的概念：

```json
{
  "episodes": [
    ["月色", "思念", "中秋", "烧烤"],
    ["月色", "思念", "中秋"],
    ["大树", "木材", "房屋", "家"]
  ]
}
```

加载时会自动清洗：去除空片段、去除片段内重复概念、去除概念前后的空白。

### 图数据（输出 / 可再加载）

```json
{
  "version": "0.1",
  "nodes": ["中秋", "思念", "月色", "大树", "家"],
  "edges": [
    {
      "a": "中秋",
      "b": "思念",
      "weight": 0.7248301433933958,
      "cooccurrence": 3
    }
  ],
  "params": {
    "smoothing": true,
    "min_weight": 0.0,
    "min_cooccurrence": 2
  }
}
```

`version` 为格式主版本号，加载时校验：主版本不兼容会抛出 `VersionMismatchError`（命令行退出码 3）。边以无向方式存储，`a`、`b` 顺序不影响语义。`params` 记录学习配置以便复现；`min_cooccurrence` 为 v0.2 新增字段，缺失时按 v0.1 行为（下限 1）兼容读取。

## 项目结构

```text
leapgraph/
├── src/leapgraph/
│   ├── __init__.py          # 公共 API 门面与版本号
│   ├── model.py             # 数据层：Edge/Graph/参数/结果/异常基类
│   ├── core/                # 核心算法层（纯函数，不碰文件）
│   │   ├── learning.py      # 共现 + NPMI 权重学习
│   │   ├── walking.py       # 温度采样 + 随机游走
│   │   ├── propagation.py   # 个性化 PageRank 扩散排序
│   │   ├── relevance.py     # 按度数路由的相关概念查询
│   │   └── cycles.py        # 环枚举 + 规范化去重
│   ├── io/                  # 输入输出层
│   │   ├── corpus.py        # 经验数据加载与清洗
│   │   ├── ingest.py        # 文本摄入：切分、分词、过滤、去重
│   │   └── serialize.py     # 图 JSON 读写与版本校验
│   ├── service.py           # 应用层：LeapGraph 门面
│   ├── cli.py               # 适配层：命令行
│   └── py.typed             # PEP 561 类型标记，下游可获类型提示
├── tests/                   # 193 项单元测试
├── .github/workflows/       # CI：3 平台 × 5 版本 + 加速后端 + 打包验证
├── docs/                    # 项目文档（见"文档导航"）
├── examples/                # 经验数据示例与端到端脚本
├── pyproject.toml           # 包元数据、依赖分层与构建配置
├── CHANGELOG.md             # 变更日志
├── LICENSE                  # 代码许可
└── LICENSE-DOCS             # 文档许可
```

依赖方向单向：`cli → service → (core, io) → model`。核心算法层只处理内存中的数据结构，不读写文件、不依赖命令行，可独立测试。

## 文档导航

| 文档 | 内容 |
|---|---|
| [产品需求文档](docs/01-产品需求文档-PRD.md) | 需求背景、功能需求、验收标准、数据需求 |
| [系统架构设计文档](docs/02-系统架构设计文档.md) | 分层架构、模块职责、关键数据结构、算法公式、依赖关系 |
| [实施计划方案](docs/03-实施计划方案.md) | 阶段划分、任务拆解、里程碑验收、交付边界 |
| [API 接口文档](docs/05-API接口文档.md) | 公共类与函数签名、参数、返回值、异常 |
| [数据模型与数据字典](docs/06-数据模型与数据字典.md) | 数据结构字段、文件格式、约束 |
| [变更日志](CHANGELOG.md) | 版本变更记录 |

## 开发与测试

```bash
# 运行全部测试
python -m pytest -q

# 运行测试并查看行覆盖率
python -m pytest -q --cov=leapgraph --cov-report=term-missing
```

当前状态：193 项测试全部通过（纯 Python 环境 186 通过 + 7 项快路径测试跳过），有 scipy 时覆盖率 95%、无 scipy 时 88%（门槛 85%）。测试覆盖权重学习随数据变化、温度效应、种子复现、环去重与长度下限、数据清洗规则、序列化往返一致性、版本校验、端到端流程与命令行退出码、v0.2 稀有词修复的专项回归断言、文本摄入的切分、过滤、去重、窗口与文件编码、全角字母数字归一（含中文标点不受影响）、扩散的收敛、归一、悬挂节点、确定性与参数校验，相关查询的路由分支、同分排序与参数校验，以及双后端一致性、降级行为与矩阵缓存失效。摄入测试通过注入假分词器运行，未安装 jieba 时只跳过真实分词那两项。

## 技术基线

| 项 | 值 |
|---|---|
| 语言版本 | Python 3.11 – 3.15（`requires-python = ">=3.11"`） |
| 核心运行时依赖 | **无**，仅标准库 |
| 可选依赖 | `[fast]` numpy≥1.24 + scipy≥1.10；`[ingest]` jieba≥0.42 |
| 测试依赖 | pytest 8+、pytest-cov 5+、mypy 1.8+（见 `[dev]`） |
| 构建后端 | setuptools 77+（PEP 639 许可证表达式） |
| 布局 | src 布局，含 `py.typed` |
| 架构 | 四层单向依赖 |
| CI | GitHub Actions：3 平台 × 5 版本 + 加速后端 + 类型检查 + 打包验证 |
| 版本 | v0.6.0 |

### 性能

扩散是唯一的重计算路径。同一张 5,346 节点、79,340 边的真实语料图（鲁迅小说集）实测：

| 后端 | 单次查询 | 相对速度 | 说明 |
|---|---|---|---|
| 纯 Python | ~1,250 ms | 1× | 零依赖，任何环境可跑 |
| scipy（`[fast]`） | ~12 ms | **约 100×** | 列随机 CSR + 幂迭代，矩阵按图版本缓存 |

矩阵构建约占 70 ms，只在首次查询或图结构变化时发生；之后命中缓存，单次约 12 ms。
两条路径的归一化分数差在 1e-16 量级（机器精度），排序主体一致。

## 已知限制

这些是当前实现真实的边界，不是待办清单里的猜测：

- **语料规模门槛**：每对概念至少共现两次才建边。实测 918 字的散文只能学出 12–17 条边，图太稀，跳跃会在两三个节点间往返。要得到有探索价值的图，语料至少在万字量级（相当于一个人的笔记库），而不是单篇文章。
- **概念提取有噪声**：停用词与词性过滤压不住所有泛化词。领域材料建议用 `--stopwords` 补停用词、用 `--userdict` 补术语，否则"看着""像"这类词会占据图的中心。
- **分词对古文不友好**：jieba 的词典面向现代汉语，"小桥流水"会被合并成一个地名。处理诗词或文言需自建词典。
- **跳跃的局部性**：游走按边权采样，没有"避免重复访问"的机制，在稠密三角上容易打转。这是算法当前形态的固有行为。
- **纯 Python 扩散慢**：不装 `[fast]` 时，5,000 节点以上的图单次查询需要 1 秒级。交互式使用建议装 `[fast]`。
- **跨后端不保证逐位相等**：两条实现数学等价，但浮点累加顺序不同，分数差在 1e-16 量级，同分节点可能换位。需要严格复现时固定 `backend`。
- **低频专名仍需人工补词典**：`min_cooccurrence=2` 要求一对概念至少共现两次，全篇只出现一两次的概念连边都不会有；jieba 还会把未登录的专名切碎——「眉间尺」曾被稳定切成「眉间」33 次，名字里的「尺」直接消失。补词典后这类词可以进图，但只存在于注释里的名字（如《铸剑》的「干将」「莫邪」）在注释被剥离后仍会缺席——这是正确行为，不是缺陷。
- **只剥离文末注释，不管文首**：`strip_appendix` 从文末往回找密集注释区，判据不满足即原样返回。文首的题记、独立成篇的序言与目录文件不在处理范围内，多篇文集需要调用方自行排除。实测中《呐喊》目录、《呐喊》自序、《故事新编》序言三篇都属于此类，混入后会污染主题关联（「女娲」的邻居里一度出现「题材」「试作」「弗罗特说」，全部来自鲁迅的创作自述）。

### 版本支持策略

| 项 | 策略 |
|---|---|
| 最低版本 | 3.11（支持到 2027 年 10 月） |
| 最高版本 | 3.15，CI 持续跟进新版 |
| 3.10 | **不支持**，已于 2026 年 10 月停止安全更新 |
| 版本号 | 语义化版本；0.x 期间次版本号可能含破坏性变更，会在 CHANGELOG 标注 |
| 弃用 | 先标注 `Deprecated` 并保留至少一个次版本，再移除 |

## 致谢

这个库的每一块都建在别人的工作上。

### 算法

- **PageRank**：Sergey Brin & Lawrence Page, *The Anatomy of a Large-Scale Hypertextual Web Search Engine*, 1998
- **个性化 PageRank / 重启随机游走**：Reid Andersen, Fan Chung & Kevin Lang, *Local Graph Partitioning using PageRank Vectors*, 2006
- **归一化点互信息（NPMI）**：Gerlof Bouma, *Normalized (Pointwise) Mutual Information in Collocation Extraction*, 2009
- **幂迭代求解主特征向量**：数值线性代数的标准方法

### 依赖

- [jieba](https://github.com/fxsjy/jieba)（孙君意，MIT 许可）——中文分词
- [NumPy](https://numpy.org/) 与 [SciPy](https://scipy.org/)（BSD-3-Clause）——稀疏矩阵与迭代求解
- [pytest](https://pytest.org/)、[mypy](https://mypy-lang.org/)——测试与类型检查
- [GitHub Actions](https://github.com/features/actions)——多平台多版本持续集成

### 数据

- 鲁迅作品已进入公共领域，仅用于本地的效果验证。语料与评测脚本不入库，仓库中只保留结论与复现方法。
- 默认停用词表为项目自建，只收虚词与语义空壳词，未引用外部词表。

## 许可与署名

本项目对代码与文档采用不同许可证：

- **代码**：[PolyForm Noncommercial 1.0.0](LICENSE)——允许个人与非商业使用、修改与再分发，禁止商业使用；分发源码须保留 `Required Notice` 版权行。
- **文档**：[CC BY-NC 4.0](LICENSE-DOCS)——允许非商业范围内分享与演绎，须署名，禁止用于商业目的。

第三方组件（如有）保留其原有开源许可证与版权，不受上述许可约束；当前版本无第三方运行时依赖。

版权署名：**xiaoyu-hue**。商业授权请联系版权所有者另行协商。
