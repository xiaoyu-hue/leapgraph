# LeapGraph

LeapGraph 是一个 Python 概念关联算法库。它从概念共现片段中学习无向加权图，提供相关概念排序、概率跳跃、闭环枚举、证据片段查询，以及面向个人材料的小材料模式、思维角色标注和作者反馈。

核心算法只使用 Python 标准库。中文文本摄入和稀疏矩阵加速为可选依赖。`leapgraph.mind` 是独立的可选扩展，需要用户自行配置大模型服务；核心算法不依赖该扩展。

[![CI](https://github.com/xiaoyu-hue/leapgraph/actions/workflows/ci.yml/badge.svg)](https://github.com/xiaoyu-hue/leapgraph/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/leapgraph.svg)](https://pypi.org/project/leapgraph/)
[![Python](https://img.shields.io/badge/Python-3.11--3.15-blue.svg)](https://www.python.org/)
[![Code license](https://img.shields.io/badge/code-PolyForm%20Noncommercial%201.0.0-orange.svg)](LICENSE)
[![Docs license](https://img.shields.io/badge/docs-CC%20BY--NC%204.0-orange.svg)](LICENSE-DOCS)

当前版本：`0.15.0`。

## 目录

- [适用范围](#适用范围)
- [安装](#安装)
- [快速开始](#快速开始)
- [主要功能](#主要功能)
- [Python API](#python-api)
- [命令行](#命令行)
- [数据格式](#数据格式)
- [算法说明](#算法说明)
- [评测与性能](#评测与性能)
- [项目结构](#项目结构)
- [开发](#开发)
- [限制](#限制)
- [数据与隐私边界](#数据与隐私边界)
- [文档](#文档)
- [致谢](#致谢)
- [许可](#许可)

## 适用范围

LeapGraph 处理的是材料内部的概念共现关系。输入可以是已经整理好的概念片段，也可以是需要分词的中文纯文本。输出包括概念图、相关概念排名、随机游走路径、闭环和支撑这些结果的原始片段。

它适合以下工作：

- 分析个人笔记、文档、摘录和聊天记录中的概念关联；
- 检查一组材料中反复出现的概念组合与结构；
- 为概念检索、联想探索或可视化工具提供本地算法层；
- 记录作者对概念角色、候选关系和联想结果的判断；
- 在不调用云服务的情况下复现同一批材料的关系计算。

它不提供事实判断。共现关系只表示概念在给定材料中共同出现，不表示因果关系，也不表示语义上必然相关。医疗、法律、事实核查等需要可靠结论的场景不应直接使用联想结果。

## 安装

要求 Python 3.11 或更高版本。

```bash
pip install leapgraph
```

按用途安装可选依赖：

```bash
pip install "leapgraph[ingest]"        # jieba、opencc-py：中文文本摄入
pip install "leapgraph[fast]"          # NumPy、SciPy：稀疏矩阵扩散
pip install "leapgraph[fast,ingest]"   # 同时安装两组可选依赖
pip install "leapgraph[dev]"           # 测试、覆盖率和类型检查
```

| 安装方式 | 依赖 | 用途 |
|---|---|---|
| `leapgraph` | 无第三方运行时依赖 | 建图、相关查询、跳跃、闭环、证据查询 |
| `leapgraph[ingest]` | jieba、opencc-py | 中文分词、词性过滤、简繁归一 |
| `leapgraph[fast]` | NumPy、SciPy | 使用 CSR 稀疏矩阵执行扩散 |
| `leapgraph[dev]` | pytest、pytest-cov、mypy 及上述可选依赖 | 本地开发与验证 |

未安装 `[fast]` 时，扩散自动使用纯 Python 后端。两种后端实现同一数学过程，但浮点累加顺序不同，结果不保证逐位相同。

验证安装：

```bash
leapgraph --version
```

预期输出：

```text
leapgraph 0.15.0
```

## 快速开始

运行内置示例：

```bash
leapgraph demo
```

从中文文本建图需要 `[ingest]`：

```bash
pip install "leapgraph[ingest]"

leapgraph ingest -i notes.txt -o episodes.json
leapgraph learn -i episodes.json -o graph.json
leapgraph related -g graph.json -s 月色 -k 10 --show-support
leapgraph related -g graph.json -s 系统 --exclude-source product
leapgraph walk -g graph.json -s 月色 -n 10 -t 1.0 --seed 42
leapgraph cycles -g graph.json --max-length 4
```

个人笔记、聊天记录等规模较小或主题词出现次数较少的材料，可以使用小材料模式：

```bash
leapgraph ingest -i notes.txt -o episodes.json \
  --profile small \
  --source-kind notes \
  --protected-term 边界感 \
  --protected-term 长期主义 \
  --alias 滑鼠=鼠标

leapgraph learn -i episodes.json -o graph.json --profile small
```


## 主要功能

### 文本摄入

- 按句或按段切分文本；
- 使用 jieba 分词和词性过滤；
- 默认使用 OpenCC `t2s` 将分词输入转换为简体，证据原文保留原字形；
- 支持停用词追加、自定义词典、完整概念保护和别名归一；
- 小材料模式默认启用概念质量过滤，移除功能词、碎片词和泛化动作词；
- 保留证据片段的原文、来源、字符偏移和来源类型；
- 可关闭 jieba HMM 未知词识别以提高摄入速度，但未知专名更容易被切碎；
- 对文末密集注释区进行保守剥离，普通文本不满足条件时不做处理。

### 概念图与相关查询

- 以概念共现次数和 NPMI 计算无向边权；
- 默认要求概念对至少共现两次才建边；
- 小材料模式保留单次共现，限制每个节点保留的边数，并按来源层加权统计；
- `related()` 融合个性化 PageRank 排名与一阶 NPMI 排名；
- `diffuse()` 返回全图相关度排序，支持单种子和多种子；
- `walk()` 按边权、温度和访问记忆采样路径，并记录每一步的候选概率；
- `cycles()` 枚举长度至少为 3 的简单环，并对旋转和反向等价环去重。

### 证据层

- `related_evidence()` 返回相关概念及支撑片段；
- `complete()` 根据多个线索概念补全候选概念；
- `explain()` 查询两个概念共同出现的原始片段；
- `related(use_evidence=True)` 将概念与证据片段构成的二部图作为第三路排名信号；
- 旧图文件没有证据片段时仍可加载，但证据查询会明确报错，不生成推测出处。

### 个人材料与作者反馈

- `source_kind` 区分 `notes`、`chat`、`list`、`product`、`research` 等来源层；
- 查询时来源视图：`related()`、`walk()`、`diffuse()`、`related_evidence()`、`complete()`、`explain()`、`cycles()` 与 `open_loops()` 均可传 `include_sources` / `exclude_sources`，只用指定来源层的证据片段重建子图查询，不修改原图；CLI 对应 `--include-source` / `--exclude-source`；
- 别名映射将地区词、同义词或作者自己的别称归一为规范概念；
- 概念可标注为核心、层级、原则、边界、风险、成本、行动、反馈、问题或迁移等角色；
- 关系区分 `candidate`、`confirmed`、`rejected` 和 `pending` 状态；
- 作者反馈可保存到图文件中；
- `open_loops()` 检查原则缺少行动、风险缺少边界或行动、问题缺少行动或反馈、候选关系未确认等结构；
- 作者的接受、拒绝和待验证反馈可以导入回图文件，并影响后续排序；自动预标注只能作为待验证权重导入。

### 可选的大模型扩展

`leapgraph.mind` 提供六个结构化思维算子：追问本质、发散成树、分层切面、收敛归一、闭环回起点和类比迁移。该扩展需要用户配置 OpenAI 兼容服务，输出不具有确定性，也不保证可复现。

使用 `--graph` 时，算子会读取个人图中的相关概念、证据片段、思维角色、已确认关系、候选关系、作者反馈和未闭合结构。使用 `--apply-candidates` 时，模型提出的关系只会以候选状态写入图文件；未经作者确认，不会成为已确认关系。

## Python API

### 从概念片段建图

```python
from leapgraph import LeapGraph, WalkParams

episodes = [
    ["月色", "思念", "中秋"],
    ["月色", "思念", "中秋"],
    ["大树", "木材", "房屋", "家"],
]

lg = LeapGraph.from_episodes(episodes)

print(lg.graph.neighbors("月色"))

result = lg.walk("月色", WalkParams(steps=5, temperature=1.0, seed=42))
print(" -> ".join(result.path))

for step in result.steps:
    print(step.source, step.candidates, "->", step.chosen)
```

### 相关概念与全图扩散

```python
from leapgraph import DiffusionParams

related = lg.related("月色")
for concept, score in related.top(10):
    print(concept, score)

diffusion = lg.diffuse(["月色", "思念"], DiffusionParams(damping=0.96))
for concept, score in diffusion.top(10):
    print(concept, score)
```

`top(k)` 默认排除种子概念。相关查询结果还包含种子度数，可用于判断材料证据是否稀疏。

### 从文本建图并查询证据

```python
from pathlib import Path

from leapgraph import LeapGraph

text = Path("notes.txt").read_text(encoding="utf-8")

lg = LeapGraph.from_text(
    text,
    profile="small",
    protected_terms=["边界感", "长期主义"],
    aliases={"滑鼠": "鼠标"},
    source="notes.txt",
    source_kind="notes",
)

for item in lg.related_evidence("边界感").top(5):
    print(item.concept, item.score)
    for record in item.support:
        print(record.source_kind, record.source, record.text)

print(lg.source_summary())
print([item.concept for item in lg.complete(["边界感", "规则"]).top(5)])
print(lg.explain("边界感", "规则"))
```

`profile="small"` 是显式选择，不会根据材料长度自动改变默认行为。`recommend_material_profile(char_count)` 只返回建议配置。

### 思维角色与反馈

```python
lg.annotate_concept("边界感", ["core", "boundary", "principle"])
lg.annotate_relation("边界感", "规则", "constrains")
lg.record_feedback("边界感 -> 规则", "accept")

print(lg.open_loops())
lg.save("personal.json")
```

关系标注默认是候选。只有作者反馈接受或保存后，关系才会进入已确认状态。

### 保存与加载

```python
lg.save("graph.json")
loaded = LeapGraph.load("graph.json")
print(len(loaded.graph.nodes), len(loaded.graph.edges))
```

图文件保存概念、边、学习参数、证据片段和思维状态。加载时会校验格式主版本。

## 命令行

| 命令 | 用途 |
|---|---|
| `leapgraph demo` | 使用内置数据运行建图、跳跃和闭环检测 |
| `leapgraph ingest` | 从 UTF-8 文本提取概念片段和证据记录 |
| `leapgraph learn` | 从经验数据学习概念图并保存 |
| `leapgraph related` | 查询相关概念，可显示支撑片段 |
| `leapgraph complete` | 根据多个线索补全候选概念 |
| `leapgraph explain` | 查看两个概念的共同支撑片段 |
| `leapgraph diffuse` | 输出全图相关度排序 |
| `leapgraph walk` | 从指定概念执行概率跳跃 |
| `leapgraph cycles` | 枚举图中的闭环 |
| `leapgraph feedback-import` | 将作者反馈导入图文件 |
| `leapgraph mind` | 使用大模型运行六个思维算子 |

查看参数：

```bash
leapgraph --help
leapgraph ingest --help
leapgraph related --help
leapgraph mind --help
```

常用退出码：

| 退出码 | 含义 |
|---:|---|
| 0 | 成功 |
| 1 | 未预期错误 |
| 2 | 输入数据或参数错误 |
| 3 | 图文件版本不兼容 |
| 4 | 起点或种子不在图中 |
| 5 | 环境或配置缺失 |

### 反馈导入

将作者反馈 JSON 导入图文件：

```bash
leapgraph feedback-import \
  -g personal.json \
  -i feedback.json
```

### `mind` 命令

`mind` 需要同时配置密钥和服务端点：

```bash
export LEAPGRAPH_MIND_KEY="..."
export LEAPGRAPH_MIND_BASE_URL="https://example.com/v1"

leapgraph mind 边界感
leapgraph mind 边界感 --graph personal.json
leapgraph mind 边界感 --graph personal.json --apply-candidates
```

项目不提供默认大模型端点。未配置时命令直接失败，不会把概念或证据发送到第三方服务。配置后，发送内容由所选服务处理；使用个人材料前应先确认该服务的隐私和数据保留政策。

## 数据格式

### 经验数据

最简单的输入格式是概念片段数组：

```json
{
  "episodes": [
    ["月色", "思念", "中秋"],
    ["月色", "思念", "中秋"],
    ["大树", "木材", "房屋", "家"]
  ]
}
```

带证据的片段使用对象格式：

```json
{
  "episodes": [
    {
      "concepts": ["月色", "思念", "中秋"],
      "text": "月色下想起中秋与思念。",
      "source": "notes.txt",
      "offset": 0,
      "source_kind": "notes"
    }
  ]
}
```

加载时去除空片段、片段内重复概念和概念首尾空白。`text`、`source`、`offset` 与 `source_kind` 均为可选字段。

### 图文件

图文件为 JSON，主要字段如下：

```json
{
  "version": "0.2",
  "nodes": ["中秋", "思念", "月色"],
  "edges": [
    {
      "a": "中秋",
      "b": "思念",
      "weight": 0.7248,
      "cooccurrence": 3
    }
  ],
  "params": {
    "smoothing": true,
    "min_weight": 0.0,
    "min_cooccurrence": 2,
    "max_neighbors_per_node": null
  },
  "episodes": [],
  "thinking": {}
}
```

边为无向边，`a` 与 `b` 的顺序不影响语义。旧版本图文件缺少证据或思维状态字段时，加载器使用空状态兼容读取；格式主版本不兼容时抛出 `VersionMismatchError`。

## 算法说明

### 权重学习

每个片段被视为一组共同出现的概念。系统统计概念出现次数和概念对共现次数，使用 NPMI（Normalized Pointwise Mutual Information，归一化点互信息）计算边权，并将权重限制在 `[0, 1]`。

默认参数：

- `min_cooccurrence=2`：概念对至少共现两次才建边；
- `smoothing=True`：使用加一平滑；
- `min_weight=0.0`：不额外按权重过滤；
- `max_neighbors_per_node=None`：不限制每节点边数。

小材料模式使用：

- 段落切分；
- 单片段最多 12 个概念；
- 概念质量过滤；
- `min_cooccurrence=1`；
- 每节点最多保留 30 条边；
- 来源权重：笔记 1.0、调研 0.9、产品 0.65、清单 0.5、聊天 0.45。

边稀疏化采用对称并集：一条边只要进入任一端点的前 K 名就保留，避免单向截断破坏无向图语义。

### 相关概念排序

`related()` 合并两路排名：

1. 个性化 PageRank 扩散排名；
2. 种子直连邻居的一阶 NPMI 排名。

融合分数为：

```text
1 / (60 + rank_ppr) + 0.2 / (60 + rank_npmi)
```

非直连概念只有扩散项。分数归一化到最大值为 1，种子本身被排除；同分时按概念名称排序。

默认扩散阻尼为 `0.96`，收敛阈值为 `1e-6`，最大迭代次数为 200。

### 证据二部图

证据层将概念和原始片段构成二部图。概念到片段的边权与概念的 IDF（Inverse Document Frequency，逆文档频率）和片段概念数有关。启用证据信号后，该排名作为 `related()` 的第三路信号。

多线索补全同时使用证据二部图和 Hopfield 式片段匹配。枢纽概念压制默认关闭，因为现有评测中启用后会降低共现真值下的排序指标。

### 概率跳跃

从当前节点选择邻居时，采样分数为：

```text
score(v | u) = w(u, v) / T - repeat_penalty * memory(v)
P(v | u) = exp(score(v | u)) / sum(exp(score(k | u)))
```

其中 `T` 为温度，`memory(v)` 表示近期访问记忆，默认衰减系数为 `0.85`，默认 `repeat_penalty=2.0`。

默认避免立即回到上一个节点；如果上一个节点是唯一邻居，仍允许回头。被排除的候选仍会出现在步骤记录中，概率为 `0.0`。

设置 `WalkParams(avoid_backtrack=False, repeat_penalty=0)` 可恢复纯温度采样。

### 闭环检测

闭环检测枚举长度至少为 3 的简单环，排除 `A -> B -> A` 往返。同一组节点构成的环会按旋转和反向等价关系规范化，只保留一次。

## 评测与性能

仓库包含可复现评测脚本和汇总结果，见 [benchmark/README.md](benchmark/README.md) 与 [benchmark/RESULTS.md](benchmark/RESULTS.md)。

当前公开结果包括：

- 鲁迅语料留出共现评测；
- 证据二部图、AA/RA 和 Hopfield 多线索补全消融；
- SWOW-ZH23 中文自由联想外部评测；
- 六类公共语料跨语域验证；
- 简繁归一与 jieba HMM 摄入对照；
- 随机跳跃重复率与回头率评测；
- 合成图规模压测。

这些结果的解释范围不同：

- 留出共现评测衡量找回真实共现概念的能力，不等同于人工语义相关性；
- SWOW 评测受语料覆盖率和语域差异影响，绝对分数较低；
- 公共语料原始文本不随仓库分发，仓库只保存来源清单、许可证、固定版本、哈希、脚本和汇总结果；
- 新闻样本中的合格留出种子不足，相关指标不作结论；
- 性能数据与机器、Python 版本、图规模和后端有关，不应直接外推为所有环境的结果。

在鲁迅基准图（5,172 个节点、26,924 条边）上，纯 Python 扩散的既有实测约为每次 1.5 秒。安装 `[fast]` 后，稀疏矩阵后端通常明显更快，但首次查询需要构建矩阵。实际使用时应以目标机器上的测量为准。

## 项目结构

```text
leapgraph/
├── src/leapgraph/
│   ├── __init__.py          # 公共 API 与版本号
│   ├── model.py             # 数据模型、参数与异常
│   ├── profiles.py          # 默认与小材料配置
│   ├── thinking.py          # 思维角色、关系状态与作者反馈
│   ├── service.py           # LeapGraph 应用层入口
│   ├── cli.py               # 命令行适配层
│   ├── core/
│   │   ├── learning.py      # 共现统计与 NPMI 权重学习
│   │   ├── walking.py       # 概率跳跃
│   │   ├── propagation.py   # 个性化 PageRank 扩散
│   │   ├── relevance.py     # 相关概念排序
│   │   ├── evidence.py      # 证据二部图与多线索补全
│   │   └── cycles.py        # 闭环枚举
│   ├── io/
│   │   ├── corpus.py        # 经验数据加载
│   │   ├── ingest.py        # 文本摄入
│   │   └── serialize.py     # 图文件读写
│   └── mind/
│       ├── operators.py     # 六个思维算子
│       ├── orchestrator.py  # 算子编排
│       ├── grounded.py      # 个人图与证据接地
│       ├── llm.py           # 大模型客户端
│       └── cache.py         # 结果缓存
├── tests/                   # 自动化测试
├── benchmark/               # 评测脚本、清单与汇总结果
├── docs/                    # 产品、架构、API 与数据模型文档
├── examples/                # 示例数据与脚本
├── CHANGELOG.md
├── LICENSE
└── LICENSE-DOCS
```

依赖方向为 `cli -> service -> (core, io) -> model`。核心算法不读写文件，也不依赖命令行。`mind` 为旁挂的可选子包，导入 `leapgraph` 时不会加载大模型代码。

## 开发

克隆仓库后安装开发依赖：

```bash
git clone https://github.com/xiaoyu-hue/leapgraph.git
cd leapgraph
python -m pip install -e ".[dev]"
```

运行检查：

```bash
python -m pytest -q
python -m mypy src/leapgraph
python benchmark/health.py
```

覆盖率：

```bash
python -m pytest -q --cov=leapgraph --cov-report=term-missing
```

构建分发包：

```bash
python -m build
python -m twine check dist/*
```

`build` 与 `twine` 不属于运行时依赖，执行构建前需在开发环境中另行安装。

提交代码时应同步更新相关测试、README 和 CHANGELOG。生成文件、个人材料和外部受限数据不应提交到仓库。

## 限制

- 概念提取质量决定图的质量。停用词、词性过滤和分词词典无法处理所有领域术语、古文表达和未登录专名。
- 默认模式要求概念对至少共现两次。材料过少时图会过稀；小材料模式可以保留更多主题词，但边数和噪声也会增加。
- 高频泛化词可能成为枢纽概念，出现在较多相关结果中。
- 短句、清单和聊天记录的共现结构与成段文本不同，混合摄入时应使用来源分层，并检查结果是否被某一类材料主导。
- 简繁归一只处理字形，不自动处理地区词、同义词、近形词和一词多义。需要合并时应显式提供别名映射。
- 概率跳跃只能降低重复访问概率，不保证路径无重复。
- 闭环表示图结构上的环，不自动表示逻辑闭环或因果闭环。
- 证据片段只能证明概念在材料中共同出现，不能证明作者认可该关系。
- 自动预标注和作者反馈会影响 `related()` 与 `walk()` 排序；自动预标注保持待验证状态，作者确认或拒绝优先。
- `mind` 扩展依赖外部大模型，输出可能不完整、错误或与材料不一致；候选关系需要作者确认。
- 当前没有人工语义相关性金标集。自动评测和外部自由联想评测不能替代真实用户任务验证。

## 数据与隐私边界

- 核心算法、文本摄入和证据查询均在本机运行。
- 只有显式调用 `mind` 并配置外部端点时，概念和相关上下文才会发送到用户指定的服务。
- 作者反馈通过本地 JSON 文件导入，不自动上传。
- 本仓库不包含 HTML/HTM 文件，也不提供 HTML 生成器；`.gitignore` 继续排除此类生成物。
- 个人材料、个人图和反馈文件不应提交到公开仓库。
- SWOW-ZH23 原始数据不随仓库分发；仓库只保存本地评测脚本和汇总结果。
- 公共语料原始文本不随仓库分发；仓库保存来源、许可证、固定版本、哈希和汇总结果。
- 密钥应通过环境变量或安全存储提供，不应写入代码、图文件或版本库。

## 文档

- [产品需求文档](docs/01-产品需求文档-PRD.md)
- [系统架构设计文档](docs/02-系统架构设计文档.md)
- [实施计划方案](docs/03-实施计划方案.md)
- [API 接口文档](docs/05-API接口文档.md)
- [数据模型与数据字典](docs/06-数据模型与数据字典.md)
- [评测说明](benchmark/README.md)
- [评测结果](benchmark/RESULTS.md)
- [变更日志](CHANGELOG.md)

## 致谢

LeapGraph 的实现和评测使用了以下研究、软件与数据。列出致谢不表示相关作者或机构认可本项目。

### 算法与研究

- Sergey Brin 与 Lawrence Page 的 PageRank 研究；
- Reid Andersen、Fan Chung 与 Kevin Lang 关于局部图划分和重启随机游走的研究；
- Gerlof Bouma 关于归一化点互信息的研究；
- Gordon V. Cormack、Charles L. A. Clarke 与 Stefan Büttcher 关于倒数排名融合的研究；
- Lada A. Adamic 与 Eytan Adar 关于 Adamic-Adar 指标的研究；
- Tao Zhou、Linyuan Lü 与 Yi-Cheng Zhang 关于 Resource Allocation 指标的研究；
- Hubert Ramsauer 等关于 Modern Hopfield Networks 的研究；
- Dharshan Kumaran、Demis Hassabis 与 James L. McClelland 关于互补学习系统的研究；
- HippoRAG 与 HippoRAG 2 关于海马体启发式检索、情景记忆与语义记忆结合的研究；
- SayCan 关于语言模型规划与 affordance 约束结合的研究。

主要参考文献：

1. Brin, S., & Page, L. (1998). *The anatomy of a large-scale hypertextual Web search engine*. Computer Networks and ISDN Systems, 30(1-7), 107-117. https://doi.org/10.1016/S0169-7552(98)00110-X
2. Andersen, R., Chung, F., & Lang, K. (2006). *Local graph partitioning using PageRank vectors*. Proceedings of FOCS 2006, 475-486. https://doi.org/10.1109/FOCS.2006.44
3. Bouma, G. (2009). *Normalized (pointwise) mutual information in collocation extraction*. Proceedings of GSCL 2009, 31-40.
4. Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). *Reciprocal rank fusion outperforms Condorcet and individual rank learning methods*. Proceedings of SIGIR 2009, 758-759. https://doi.org/10.1145/1571941.1572114
5. Adamic, L. A., & Adar, E. (2003). *Friends and neighbors on the Web*. Social Networks, 25(3), 211-230. https://doi.org/10.1016/S0378-8733(03)00009-1
6. Zhou, T., Lü, L., & Zhang, Y.-C. (2009). *Predicting missing links via local information*. The European Physical Journal B, 71, 623-630. https://doi.org/10.1140/epjb/e2009-00335-8
7. Ramsauer, H., et al. (2021). *Hopfield networks is all you need*. International Conference on Learning Representations. https://arxiv.org/abs/2008.02217
8. Kumaran, D., Hassabis, D., & McClelland, J. L. (2016). *What learning systems do intelligent agents need? Complementary learning systems theory updated*. Trends in Cognitive Sciences, 20(7), 512-526. https://doi.org/10.1016/j.tics.2016.05.001
9. Gutiérrez, B. J., et al. (2024). *HippoRAG: Neurobiologically inspired long-term memory for large language models*. https://arxiv.org/abs/2405.14831
10. Gutiérrez, B. J., et al. (2025). *From RAG to memory: Non-parametric continual learning for large language models*. https://arxiv.org/abs/2502.14802
11. Ahn, M., et al. (2022). *Do as I can, not as I say: Grounding language in robotic affordances*. https://arxiv.org/abs/2204.01691

### 软件与工具

- [Python](https://www.python.org/) 与 Python 标准库；
- [jieba](https://github.com/fxsjy/jieba)：中文分词与词性标注，MIT License；
- [OpenCC](https://github.com/BYVoid/OpenCC)：中文简繁转换，Apache License 2.0；
- [opencc-py](https://pypi.org/project/opencc-py/) 与 opencc-data：OpenCC 的 Python 实现与数据包，Apache License 2.0；
- [NumPy](https://numpy.org/)：数值计算，BSD-3-Clause License；
- [SciPy](https://scipy.org/)：稀疏矩阵与科学计算，BSD-3-Clause License；
- [pytest](https://pytest.org/)：自动化测试，MIT License；
- [pytest-cov](https://github.com/pytest-dev/pytest-cov)：覆盖率集成，MIT License；
- [mypy](https://mypy-lang.org/)：静态类型检查，MIT License；
- [setuptools](https://setuptools.pypa.io/)：Python 包构建，MIT License；
- [GitHub Actions](https://github.com/features/actions)：持续集成；
- [PyPI](https://pypi.org/) 与 [Trusted Publishing](https://docs.pypi.org/trusted-publishers/)：包分发与发布身份验证。

第三方组件保留各自的许可证。LeapGraph 核心包不捆绑上述可选依赖。

### 数据与语料

- 鲁迅作品已进入公共领域。基准语料快照来自 [Ac-heron/luxun](https://github.com/Ac-heron/luxun)，用于本地评测和可复现检查。
- 中文自由联想外部评测使用 Small World of Words 项目的 SWOW-ZH23 v1.0。感谢 Bing Li、Zhenzhen Ding、Simon De Deyne、Qing Cai 及所有参与者。引用如下：

  Li, B., Ding, Z., De Deyne, S., & Cai, Q. (2025). *A large-scale database of Mandarin Chinese word associations from the Small World of Words project*. Behavior Research Methods, 57, 34. https://doi.org/10.3758/s13428-024-02513-1

  SWOW 数据采用 CC BY-NC-ND 3.0。本项目仅在本地将其用于非商业研究评测，原始数据不随仓库分发。
- 公共语料验证使用以下来源的固定快照：
  - 中文维基百科与中文维基文库，CC BY-SA 4.0；维基文库所载古典作品本身为公共领域文本；
  - 中文维基新闻，CC BY 4.0；
  - MDN 中文文档，正文为 CC BY-SA 2.5 或后续版本，代码示例为 CC0；
  - Vue 中文文档，CC BY 4.0；
  - Tatoeba 普通话例句，CC BY 2.0 FR；
  - ACL Anthology 论文，CC BY 4.0。

  每份材料的来源、固定修订版或提交、许可证和 SHA-256 哈希见 [benchmark/public_corpus_manifest.json](benchmark/public_corpus_manifest.json)。原始文本不随仓库分发。
- 默认停用词表由本项目维护，未直接复制外部停用词表。

### 项目贡献

感谢所有提交问题、复现结果、评测反馈和代码审查意见的人。贡献者名单以 GitHub 仓库记录为准。

## 许可

代码与文档使用不同许可证：

- 源代码：[PolyForm Noncommercial License 1.0.0](LICENSE)。允许非商业目的的使用、修改和再分发；商业使用需要另行取得授权。分发时须保留许可证和 `Required Notice`。
- 文档：[Creative Commons Attribution-NonCommercial 4.0 International](LICENSE-DOCS)，即 CC BY-NC 4.0。允许非商业分享和改编，须署名并说明修改。

本项目为 source-available（源码可见）项目，不应将 PolyForm Noncommercial 描述为 OSI 认可的开源许可证。

第三方软件、研究成果和数据保留各自的权利与许可证，不受上述项目许可替代。版权所有者：xiaoyu-hue。
