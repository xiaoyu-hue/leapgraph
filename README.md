# LeapGraph

> 从经验数据中学习概念关联、执行带温度的随机跳跃、并检测闭环的 Python 算法库。核心零依赖，扩散可选加速。

![Python](https://img.shields.io/badge/Python-3.11%20to%203.15-blue)
![版本](https://img.shields.io/badge/version-0.13.0-green)
![测试](https://img.shields.io/badge/tests-326%20passed-brightgreen)
![依赖](https://img.shields.io/badge/core%20deps-none-brightgreen)
![CI](https://github.com/xiaoyu-hue/leapgraph/actions/workflows/ci.yml/badge.svg)
![代码许可](https://img.shields.io/badge/code-PolyForm%20NC%201.0.0-orange)
![文档许可](https://img.shields.io/badge/docs-CC%20BY--NC%204.0-orange)

## 它做什么

给一批"哪些概念曾一起出现"的经验数据，LeapGraph 自动学出一张带权重的关联图，在图上模拟"跳跃式联想"，并找出首尾相接的闭环。

它不预设任何概念之间的关系——所有边权都由数据算出来。同一批数据必然得到同一张图，换一批数据图随之改变。连接是学出来的，不是编出来的。

用途：概念联想建模、语义网络的探索性分析、关联规则的可视化前处理，以及作为"网状 / 跳跃 / 闭环"这类思维模型的算法研究基座。

**它不做什么**：产出联想，不产出事实。需要确定性答案的场景（医疗、法律、事实核查）不适合用它。

## 快速开始

需 Python 3.11 及以上。

```bash
pip install leapgraph          # 零依赖版本
leapgraph demo                 # 用内置数据跑一遍全流程
```

要从自己的纯文本提取概念，加 `[ingest]`：

```bash
pip install "leapgraph[ingest]"
leapgraph ingest -i 我的笔记.txt -o episodes.json
leapgraph learn  -i episodes.json -o graph.json
leapgraph walk   -g graph.json -s 月色 -n 5 -t 1.0 --seed 42
leapgraph cycles -g graph.json --max-length 3
```

`leapgraph demo` 的真实输出：

```text
学习结果：7 个节点，9 条边

月色的邻居：
  思念: 1.000
  中秋: 1.000

从月色跳跃 5 步（种子 42）：
  月色 → 中秋 → 思念 → 月色 → 中秋 → 思念

闭环：8 个
  中秋 → 思念 → 月色 → 中秋
  大树 → 家 → 房屋 → 大树
  ...
```

## 核心能力

- **文本摄入**（`ingest`）：把纯文本切成概念片段——文末注释自动剥离、按句或按段切分、OpenCC 简繁归一、jieba 词性分词、停用词与词性双过滤、片段内去重。分词器可替换，核心库仍零依赖。
- **权重学习**：共现统计 + NPMI（归一化点互信息）计算边权，权重落在 [0,1]；默认只同框一次的偶然搭配不建边。
- **小材料模式**（0.13.0 新增）：`profile="small"` 面向个人笔记、聊天记录与手写概念图转录，段落切分、单片段最多 12 个概念、保留单次共现，并以每节点最多 30 条边抑制边爆炸；`protected_terms` 由材料所有者显式声明必须完整保留的短语，库不内置个人词表。
- **带温度的跳跃**：按边权与温度采样下一步，默认避免立即回头，并对近期访问过的概念施加衰减惩罚，减少小范围反复打转。温度越低越接近确定性（近似"逻辑"），越高越随机（近似"跳跃"）。可用 `WalkParams(avoid_backtrack=False, repeat_penalty=0)` 恢复旧版纯温度采样。
- **可解释的每一步**：游走记录每一步所有候选节点的采样概率与实际选择。
- **全图相关度排序**：个性化 PageRank（PPR）扩散，给出全图每个节点的相关度与稳定排序；无随机源，同输入必同输出。
- **相关概念查询**（`related()`）：PPR 扩散排名与一阶 NPMI 排名融合；可选证据二部图第三路信号。
- **证据层**（`related_evidence()` / `complete()` / `explain()`）：保留原始片段、来源与偏移，联想结果可回到支撑原文；多线索补全融合证据图与 Hopfield 模式补全。
- **闭环检测**：枚举简单环（长度 ≥ 3，排除 A→B→A 的往返），规范化去重。
- **思维外化内核**（0.13.0 新增）：概念可标注核心、原则、边界、风险、行动、反馈等思维角色；关系区分候选与作者已确认；作者反馈可持久化；`open_loops()` 确定性检测原则无行动、风险无对策、问题无反馈、候选未确认等未闭合结构。
- **可选的结构化联想**（`leapgraph.mind`，0.7.0 新增，0.8.0 起有命令行）：把发散、收敛、分层、闭环、类比、追问本质六种思维操作编排成可展开的思维网络，`leapgraph mind 概念` 一条命令跑完（详见[结构化联想](#结构化联想可选)）。
- **核心零依赖**：默认安装只用 Python 标准库；`[fast]` 与 `[ingest]` 是可选加速/摄入层。
- **双入口**：Python API 与命令行共享同一套应用层逻辑，行为一致。
- **可复现**：随机种子外部注入，固定种子后游走结果完全一致。

## 安装

```bash
pip install leapgraph                  # 零依赖，任何环境都能装
pip install "leapgraph[fast]"          # + numpy/scipy，扩散快约 45 倍
pip install "leapgraph[ingest]"        # + jieba/opencc-py，从纯文本建图
pip install "leapgraph[fast,ingest]"   # 两者都要
pip install "leapgraph[dev]"           # 开发：测试、覆盖率、类型检查
```

| 组合 | 装了什么 | 扩散后端 | 适用场景 |
|---|---|---|---|
| 默认 | 仅标准库 | 纯 Python | 嵌入式、审计环境、PyPy、Alpine |
| `[fast]` | numpy + scipy | CSR 稀疏矩阵 | 服务端、批量查询、大图 |
| `[ingest]` | jieba + opencc-py | 取决于是否另装 `[fast]` | 从中文文本建图 |

扩展层是**可选加速**，不是功能前置：没装 numpy/scipy 时 `diffuse()` 自动退回纯 Python，结果一致（归一化分数差在 1e-16 量级），只是慢。返回值的 `backend` 字段会告诉你实际走了哪条路。

环境要求：Python 3.11 – 3.15。核心零运行时依赖。

验证安装：

```bash
leapgraph --version    # 预期：leapgraph 0.13.0
```

`leapgraph` 命令由 `[project.scripts]` 注册；若不在 PATH 中，可用 `python -m leapgraph.cli` 等价调用。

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

print(lg.graph.neighbors("月色"))          # 邻居及权重，由数据学出
result = lg.walk("月色", WalkParams(steps=5, temperature=1.0, seed=42))
print(" → ".join(result.path))
for step in result.steps:
    print(step.source, step.candidates, "→", step.chosen)
```

从文件加载与保存：

```python
from leapgraph import LeapGraph, LearningParams

lg = LeapGraph.from_file("examples/episodes.json", LearningParams(smoothing=True))
lg.save("graph.json")
lg2 = LeapGraph.load("graph.json")          # 可追加数据、换参数重新跳跃
print(len(lg2.graph.nodes), "节点", len(lg2.graph.edges), "边")
```

闭环与全图相关度：

```python
from leapgraph import DiffusionParams

for cycle in lg.cycles(max_length=3)[:5]:
    print(" → ".join(cycle) + " → " + cycle[0])

result = lg.diffuse("月色", DiffusionParams(damping=0.96))
for node, score in result.top(5):
    print(f"{node}: {score:.6f}")

result = lg.diffuse(["月色", "思念"])        # 支持多个种子
print(result.ranking[:10])
```

`top(k)` 默认剔除种子本身——种子恒为第一名，不参与命中统计，这是检索评测的常规做法。

相关概念查询（推荐入口）：

```python
r = lg.related("闰土")
print(r.seed_degree)   # 种子连接度：1–2 说明语料证据稀薄
for node, score in r.top(10):
    print(f"{node}: {score:.4f}")
```

`related()` 把两路排名融合成一个分数：一路是以种子为质量源跑个性化 PageRank 得到的扩散排名，一路是种子直连邻居按边权（NPMI）排的一阶排名，两者按 `1/(60+名次)` 与 `0.2/(60+名次)` 相加。分数归一化到最大值为 1、剔除种子自身，再按 (分数降序, 名称升序) 排序。阻尼默认 0.96，收敛阈值 1e-6。

> **评测依据**：448 个留出种子、全自动评测（不依赖人工标注）。融合在整体 P@10 上比纯 PPR 高 0.040（95% 置信区间 +0.030–+0.049，67 胜 / 5 负），提升集中在度 9–15 与 16+ 两档，度 1–8 打平。参数在半数种子上调、另半数上验，两半增益分别为 +0.0402 / +0.0393。阻尼 0.96 比 0.85 高 0.0090（+0.0064–+0.0116，115 胜 / 34 负）。v0.4.1 的「按度数路由」已在 v0.9.0 移除。完整数据见 [benchmark/RESULTS.md](benchmark/RESULTS.md)。

### 证据层

```python
lg = LeapGraph.from_text(open("notes.txt", encoding="utf-8").read(), source="notes.txt")
for item in lg.related_evidence("月色").top(5):
    print(item.concept, item.score)
    for record in item.support:
        print(" ", record.source, record.text)

print([item.concept for item in lg.complete(["月色", "中秋"]).top(5)])
print(lg.explain("月色", "中秋"))
```

`related(use_evidence=True)` 只改变排序；`related_evidence()` 同时返回支撑片段。旧图文件没有证据片段时仍可加载和查询默认 `related()`，证据查询会明确报错。

小规模个人材料可显式使用小材料模式，并声明必须完整保留的概念：

```python
lg = LeapGraph.from_text(
    open("notes.txt", encoding="utf-8").read(),
    profile="small",
    protected_terms=["边界感", "长期主义"],
    source="notes.txt",
)
```

`recommend_material_profile(len(text))` 只给出建议，不自动改变参数。默认行为保持不变。

思维角色、作者反馈与未闭合检测：

```python
lg.annotate_concept("边界感", ["core", "boundary", "principle"])
lg.annotate_relation("边界感", "规则", "constrains")  # 默认只是候选
lg.record_feedback("边界感 -> 规则", "accept")       # 作者确认后才成立
print(lg.open_loops())
```

六算子接地到个人图与证据：

```bash
leapgraph mind 边界感 --graph personal.json
leapgraph mind 边界感 --graph personal.json --apply-candidates
```

本地思维探索器：

```bash
leapgraph explore --graph personal.json --out explorer.html
```

生成单文件离线 HTML，不需要服务器、不加载外部资源。所有探索器、自动标注与探索生成的 HTML 均已通过 `.gitignore` 排除，一律不入库。支持搜索概念、查看思维角色与原始证据、点击展开相关概念、随机跳跃、查看候选关系与未闭合结构，并把页面中的接受/拒绝/待验证反馈导出为 JSON。反馈不会自动上传，也不会静默改写个人图。

`--graph` 会把个人图相关概念、原始证据、思维角色、已确认关系、作者反馈与未闭合结构注入六算子，并自动选择包含种子的最短闭环。`--apply-candidates` 只把结果写成候选关系，等待作者确认，不会自动成为已确认判断。

### 命令行

| 子命令 | 作用 | 主要参数 |
|---|---|---|
| `ingest` | 从纯文本提取概念片段 | `-i` 输入，`-o` 输出，`--unit` 切分单位，`--no-pos` 关闭词性过滤，`--min-length` 词长下限，`--max-terms` 单片段词数上限，`--keep-appendix` 保留注释，`--stopwords` 追加停用词，`--userdict` 自定义词典，`--profile default/small` 材料配置，`--protected-term` 完整概念保护，`--script simplified/none` 简繁归一，`--no-hmm` 快速摄入 |
| `learn` | 学习并保存图 | `-i` 输入，`-o` 输出，`--profile default/small`，`--no-smoothing`，`--min-cooccurrence` 共现下限，`--max-neighbors` 每节点边数上限 |
| `walk` | 带温度跳跃 | `-g` 图，`-s` 起点，`-n` 步数，`-t` 温度，`--seed` 种子，`--repeat-penalty` 重复惩罚，`--allow-backtrack` 允许立即回头 |
| `cycles` | 枚举闭环 | `-g` 图，`--max-length` 最大环长 |
| `diffuse` | 全图相关度排序 | `-g` 图，`-s` 种子（可重复），`-k` 前 k 名，`--damping`，`--include-seeds` |
| `related` | 查询最相关概念 | `-g` 图，`-s` 种子，`-k` 前 k 名，`--damping`，`--evidence`，`--show-support` |
| `complete` | 多线索联想补全 | `-g` 图，`-s` 线索（可重复），`-k` 前 k 名，`--show-support` |
| `explain` | 查看两个概念的支撑片段 | `-g` 图，`-s` 种子，`-c` 候选概念 |
| `demo` | 用内置数据跑通全流程 | 无 |
| `mind` | 六种思维算子跑成思维网络 | `种子`（位置参数），`--cycle`，`--depth`，`--branches`，`--workers`，`-o` 输出目录，`--format`，`-q` |
| `--version` | 打印版本号 | 无 |

前七个命令是确定性的，不联网、不需要密钥；`mind` 需要大模型密钥，见[结构化联想](#结构化联想可选)。

用 `examples/episodes.json` 的真实输出：

```text
$ leapgraph learn -i examples/episodes.json -o graph.json
学习完成：7 个节点，9 条边 → graph.json

$ leapgraph walk -g graph.json -s 月色 -n 5 -t 1.0 --seed 42
月色 → 思念 → 中秋 → 思念 → 中秋 → 月色
  第1步 月色: [中秋=0.432, 思念=0.568] → 选 思念
  ...

$ leapgraph cycles -g graph.json --max-length 3
发现 5 个闭环：
  中秋 → 思念 → 月色 → 中秋
  大树 → 家 → 房屋 → 大树
  ...
```

**退出码**：0 成功；1 未预期错误；2 输入数据或参数错误；3 图文件版本不兼容；4 起点不在图中；5 环境或配置缺失（如 `mind` 没有密钥）。脚本可直接依赖退出码做自动化判断。

## 结构化联想（可选）

0.7.0 新增 `leapgraph.mind` 子包，把六种思维操作固化为算子并编排成一张可展开的思维网络（0.7.1 起改为结构化输出并支持有限并发）：

| 算子 | 作用 |
|---|---|
| `diverge` | 发散：上位 / 部分 / 同类 / 共现四组 |
| `converge` | 收敛：多个概念的共同上位与归纳中心 |
| `layer` | 分层：可切换的观察切面（如形态 / 生态 / 文化） |
| `cycle` | 闭环：结构由 `find_cycles` 保证，语义由大模型补全 |
| `analogy` | 类比：跨领域类比 + 相似点 + 方法迁移 |
| `essence` | 追问本质：第一性原理回答 |

编排器 `think()` 串起六步，实现上下文传递（后续算子接着前面的结论往下想）、网状跳跃（发散节点可继续展开）、残缺可见（输出不完整时明确标注）。

算子要求大模型返回 JSON，再按字段校验：截断的响应解析不出来，会被判为残缺并自动重试，而不是"看起来有内容"就通过。闭环与主链、跳跃分支之间互不依赖，各自并发执行，端到端耗时明显低于全串行。

### 命令行用法

0.8.0 起有 `leapgraph mind`，不用写代码就能跑：

```bash
# 两个都必须配：密钥 + 端点（0.8.1 起不再有内置默认端点）
export LEAPGRAPH_MIND_KEY="你的密钥"
export LEAPGRAPH_MIND_BASE_URL="https://你的服务/v1"

leapgraph mind 大树                     # 跑六步，结果打印到终端
leapgraph mind 大树 -o 输出/            # 同时存成 mind-大树.md 与 mind-大树.json
leapgraph mind 大树 --depth 1 -q        # 网状跳跃展开一层，不打印进度
```

进度和每步耗时走 stderr，只有结果走 stdout，所以重定向是安全的：

```bash
leapgraph mind 大树 -q > 大树.txt
```

| 参数 | 作用 | 默认 |
|---|---|---|
| `--cycle 节点串` | 给⑤闭环用的节点串，如 `"养料→树木→落叶→腐朽"` | 跳过该步 |
| `--depth N` | 网状跳跃深度，每加一层调用次数成倍增长 | 0 |
| `--branches N` | 跳跃展开的分支上限 | 3 |
| `--workers N` | 并发上限，免费端点建议不超过 3 | 3 |
| `-o 目录` | 写出 `mind-<种子>.md` 与 `.json` | 不写文件 |
| `--format` | `both` / `md` / `json`，配合 `-o` | `both` |
| `-q` | 只输出结果，不打印进度与计时 | 关 |

没有密钥时不会抛 Python 调用栈，而是给出可直接照做的设置步骤，退出码 5。JSON 产物含 `seed`、`steps`（每步的 op / label / content / complete / data）、`branches` 和 `meta`，可被下游程序直接消费。

### Python 用法

```python
from leapgraph.mind import LLMConfig, LLMClient, think

cfg = LLMConfig.from_env()      # 需先配 LEAPGRAPH_MIND_KEY 与 LEAPGRAPH_MIND_BASE_URL
client = LLMClient(cfg)
mm = think(client, "大树")
print(mm.render())
print("不完整步骤：", mm.incomplete or "无")
```

**必须知道的边界**：

- 该扩展由大模型生成内容，**非确定性、不可复现**，与核心库的确定性算法是两种性质。
- 需自备 OpenAI 兼容端点。key 从 `LEAPGRAPH_MIND_KEY`（兼容 `HMS_KEY`）读取，端点从 `LEAPGRAPH_MIND_BASE_URL` 读取，两者都禁止硬编码。
- **没有默认端点**（0.8.1 起）：缺任一项都会直接失败并给出设置步骤，不会把概念与文本发往任何第三方服务。旧版本内置第三方中转地址，属于不该有的默认行为。
- **慢是端点的锅，不是代码的锅**：实测常见概念约 175 秒 / 11 次调用，生僻专名约 374 秒 / 7 次调用。缓存命中后重复概念秒回，但首次必然要等。想要更快只能换端点，代码层面已用并发压到接近下限。
- 生僻专名的响应更容易被截断，可能触发重试；仍不完整时会明确标注，不会静默通过。闭环的"结构"由算法保证，"语义"由大模型生成。
- 核心库零依赖不变：必须显式 `from leapgraph.mind import ...` 或调用 `leapgraph mind` 才加载，`import leapgraph` 不触发任何大模型代码。

## 核心概念

| 概念 | 含义 | 对应实现 |
|---|---|---|
| 文本摄入 | 把纯文本切成概念片段，是 `learn` 的上游 | `ingest.py` 切分 + 分词 + 过滤 |
| 联想图 | 节点（概念）与边（关联）构成的结构 | `Graph`、`Edge` |
| 关联学习 | "一起出现"的概念间建立更强的边 | `learning.py` 共现 + NPMI |
| 跳跃 | 按边权概率从当前节点走到邻居，默认反回头并惩罚近期重复 | `walking.py` 温度采样 + 访问记忆 |
| 闭环 | 从一点出发沿边绕回自身的路径 | `cycles.py` 简单环枚举 |

**权重如何学出**：统计每对概念的经验共现次数，用 NPMI 衡量关联强度，权重落在 [0,1]——越倾向于"绑定出现"权重越高。共现次数低于 `min_cooccurrence`（默认 2）的偶然搭配不建边，权重低于 `min_weight` 的边被丢弃，加一平滑避免零概率。

**温度如何起作用**：跳转概率正比于 `exp(边权/温度)` 经 softmax 归一化。温度趋近 0 时几乎总走最强连接（确定性），升高时各邻居概率趋于均匀（随机性）。

**闭环如何去重**：同一组节点构成的环，无论从哪个节点起、顺时针还是逆时针，都归一化为同一规范序列，只计一次。长度小于 3 的往返不计为环。

**概念如何提取**：文本先按句或按段切开，分词输入默认用 OpenCC t2s 转为简体，再交给 jieba 词性分词，过三道筛——停用词表、词性白名单（名词、动词、形容词、成语、时间词、处所词、英文）、片内去重。过滤后不足两个概念的片段直接丢弃。环节可配置（`--stopwords`、`--userdict`、`--no-pos`、`--script none`、`--no-hmm`）；证据原文保留原字形。

## 数据格式

经验数据（输入）——`episodes` 是若干片段的数组，每个片段是一组共同出现的概念：

```json
{
  "episodes": [
    ["月色", "思念", "中秋", "烧烤"],
    ["月色", "思念", "中秋"],
    ["大树", "木材", "房屋", "家"]
  ]
}
```

加载时自动清洗：去除空片段、片段内重复概念、概念前后的空白。

图数据（输出 / 可再加载）：

```json
{
  "version": "0.1",
  "nodes": ["中秋", "思念", "月色", "大树", "家"],
  "edges": [
    {"a": "中秋", "b": "思念", "weight": 0.7248, "cooccurrence": 3}
  ],
  "params": {"smoothing": true, "min_weight": 0.0, "min_cooccurrence": 2}
}
```

`version` 为格式主版本号，加载时校验，主版本不兼容抛 `VersionMismatchError`（命令行退出码 3）。边以无向方式存储，`a`、`b` 顺序不影响语义。`params` 记录学习配置以便复现；`min_cooccurrence` 为 v0.2 新增字段，缺失时按 v0.1 行为（下限 1）兼容读取。

## 项目结构

```text
leapgraph/
├── src/leapgraph/
│   ├── __init__.py          # 公共 API 门面与版本号
│   ├── model.py             # 数据层：Edge/Graph/参数/结果/异常基类
│   ├── core/                # 核心算法层（纯函数，不碰文件）
│   │   ├── learning.py      # 共现 + NPMI 权重学习
│   │   ├── walking.py       # 温度采样 + 反回头/重复惩罚
│   │   ├── propagation.py   # PPR 扩散排序
│   │   ├── relevance.py     # 相关查询（PPR 排序全图）
│   │   └── cycles.py        # 环枚举 + 规范化去重
│   ├── io/                  # 输入输出层
│   │   ├── corpus.py        # 经验数据加载与清洗
│   │   ├── ingest.py        # 文本摄入
│   │   └── serialize.py     # 图 JSON 读写与版本校验
│   ├── mind/                # 可选扩展：结构化联想（非确定性）
│   │   ├── operators.py     # 六种思维算子
│   │   ├── orchestrator.py  # 思维链编排
│   │   ├── llm.py           # 可插拔大模型客户端
│   │   └── cache.py         # 结果缓存
│   ├── service.py           # 应用层：LeapGraph 门面
│   ├── cli.py               # 适配层：命令行
│   └── py.typed             # PEP 561 类型标记
├── tests/                   # 326 项单元测试（含 mind 的 47 项 mock 测试）
├── benchmark/               # 可复现基准与规模压测
├── .github/workflows/       # CI：3 平台 × 5 版本 + 打包
├── docs/                    # 项目文档
├── examples/                # 经验数据示例与端到端脚本
├── pyproject.toml           # 包元数据、依赖分层与构建配置
├── CHANGELOG.md             # 变更日志
├── LICENSE                  # 代码许可
└── LICENSE-DOCS             # 文档许可
```

依赖方向单向：`cli → service → (core, io) → model`。核心算法层只处理内存数据结构，不读写文件、不依赖命令行，可独立测试。`mind` 是旁挂的可选子包，不在顶层导入路径上。

## 开发与测试

```bash
python -m pytest -q                                          # 全部测试
python -m pytest -q --cov=leapgraph --cov-report=term-missing # 覆盖率
python -m mypy src/leapgraph                                  # 类型检查
```

当前：326 项测试通过（安装可选依赖时）（含 mind 扩展 47 项 mock 测试，不联网）。测试覆盖权重学习、温度效应、种子复现、环去重、数据清洗、序列化往返、版本校验、端到端流程、命令行退出码、全角归一、扩散收敛与双后端一致性、相关查询的归一化与排序、mind 算子的 JSON 字段校验、残缺重试、并发编排与缓存等。

## 性能

扩散是唯一的重计算路径。在当前默认图（5,172 节点、26,924 边，鲁迅小说集）上取 5 个种子实测均值：

| 后端 | 单次查询 | 相对速度 | 说明 |
|---|---|---|---|
| 纯 Python | ~1.55 s | 1× | 零依赖，任何环境可跑；扁平数组实现，95 轮收敛 |
| scipy（`[fast]`，缓存命中） | 约 12 ms | ⚠ 见下 | CSR 稀疏矩阵 + 幂迭代，按图版本缓存 |

`related()` 在扩散之上多算一次一阶排名融合，开销约 +38 ms（2.4%）。

纯 Python 的数字是当前默认参数（阻尼 0.96、收敛阈值 1e-6）实测，5 个种子的均值 1.49–1.59 s，95 轮收敛。scipy 那一行是 v0.5.0 在旧默认参数（阻尼 0.85、阈值 1e-10）下的实测，本版默认参数更松、迭代更少，理论耗时只会更低；但开发机没有 numpy/scipy，本轮未能复测，⚠ 待确认。首次 scipy 查询需构建 CSR 矩阵，额外约 177 ms，之后命中缓存。两条路径的归一化分数差在 1e-16 量级。规模压测见 `benchmark/README.md`：合成图测到 1 万 / 5 万 / 10 万节点的建图与扩散量级。

## 已知限制

这些是当前实现真实的边界：

- **语料规模门槛**：每对概念至少共现两次才建边。实测 918 字散文只能学出 12–17 条边，图太稀，跳跃会在两三个节点间往返。要有探索价值的图，语料至少万字量级。
- **精度只有相对数字，没有绝对数字**：0.9.0 起有一套零人工标注的自动评测（`benchmark/eval_auto.py`），用「留出半段语料里真实共现的词」当真值，能稳定比较两次改动谁更好，也能给出 P@10 的数值（当前默认排序 0.465）。但共现真值衡量的是「找回多少真实共现过的词」，不是「语义上有多相关」，对高频词天然有利。要回答「这个算法到底多准」，仍需一份人工标注的验收集（`benchmark/label.html` 复核 + `score.py` 计分）。
- **概念提取有噪声**：停用词与词性过滤压不住所有泛化词。领域材料建议用 `--stopwords`、`--userdict`，否则"看着""像"这类词会占据图的中心。
- **分词对古文不友好**：jieba 词典面向现代汉语，"小桥流水"会合并成一个地名。处理诗词或文言需自建词典。0.12 公共语料验证中，文学与历史类单字概念占比 29.2%，20 步跳跃重复率 0.418，是六类材料中最弱的一类。
- **短句材料会让图过稀**：0.12 的 10,000 句日常对话形成 997 个节点和 1,529 条边，叶子占比 48.3%；简繁同词已默认合并，但短句共现仍稀疏。新闻短稿也有类似问题，材料太少时联想结果不稳定。
- **跳跃仍可能重复**：默认反回头与近期重复惩罚只能降低打转概率，不保证路径无重复；小图、叶子节点和稠密三角中仍可能回到旧节点。需要严格无重复路径时，应使用专门的路径搜索，而不是随机游走。
- **纯 Python 扩散慢**：不装 `[fast]` 时，5,000 节点图单次查询约 0.5 秒；交互式使用建议装 `[fast]`。
- **跨后端不保证逐位相等**：两条实现数学等价，但浮点累加顺序不同，分数差在 1e-16 量级，同分节点可能换位。需要严格复现时固定 `backend`。
- **低频专名需人工补词典**：`min_cooccurrence=2` 要求一对概念至少共现两次；jieba 还会把未登录专名切碎（「眉间尺」曾稳定切成「眉间」）。只存在于注释里的名字在注释剥离后仍会缺席——这是正确行为。
- **只剥离文末注释，不管文首**：`strip_appendix` 从文末往回找密集注释区，判据不满足即原样返回；文首题记、序言、目录文件需调用方自行排除。
- **mind 扩展的非确定性**：见[结构化联想](#结构化联想可选)一节的边界说明。

## 文档导航

| 文档 | 内容 |
|---|---|
| [产品需求文档](docs/01-产品需求文档-PRD.md) | 需求背景、功能需求、验收标准 |
| [系统架构设计文档](docs/02-系统架构设计文档.md) | 分层架构、模块职责、算法公式 |
| [实施计划方案](docs/03-实施计划方案.md) | 阶段划分、任务拆解、里程碑 |
| [API 接口文档](docs/05-API接口文档.md) | 公共类与函数签名、参数、返回值、异常 |
| [数据模型与数据字典](docs/06-数据模型与数据字典.md) | 数据结构字段、文件格式、约束 |
| [变更日志](CHANGELOG.md) | 版本变更记录（含 0.7.1 的 mind 结构化输出说明） |

## 致谢

这个库的每一块都建在别人的工作上。

**算法与研究**：PageRank（Brin & Page, 1998）；个性化 PageRank / 重启随机游走（Andersen, Chung & Lang, 2006）；NPMI（Bouma, 2009）；倒数排名融合 Reciprocal Rank Fusion（Cormack, Clarke & Büttcher, 2009）；Adamic-Adar（Adamic & Adar, 2003）与 Resource Allocation（Zhou, Lü & Zhang, 2009）二跳信号；Modern Hopfield Networks（Ramsauer et al., 2021）多线索模式补全；互补学习系统 Complementary Learning Systems（Kumaran, Hassabis & McClelland, 2016）对情景层与语义层分离的启发。

**依赖与工具**：[jieba](https://github.com/fxsjy/jieba)（MIT，中文分词）；[OpenCC](https://github.com/BYVoid/OpenCC) 与 opencc-py（Apache-2.0，简繁转换）；[NumPy](https://numpy.org/) 与 [SciPy](https://scipy.org/)（BSD-3-Clause，稀疏矩阵与迭代求解）；[pytest](https://pytest.org/)、[mypy](https://mypy-lang.org/)（测试与类型检查）；[GitHub Actions](https://github.com/features/actions)（多平台持续集成）。

**数据**：

- 鲁迅作品已进入公共领域；基准语料快照来自 [Ac-heron/luxun](https://github.com/Ac-heron/luxun)，用于本地效果验证与可复现评测。
- 中文自由联想外部评测使用 Small World of Words 项目的 SWOW-ZH23 v1.0。感谢 Li, Ding, De Deyne & Cai 及所有参与者。引用：Li, B., Ding, Z., De Deyne, S., & Cai, Q. (2024). *A large-scale database of Mandarin Chinese word associations from the Small World of Words project*. Behavior Research Methods, 57, 34. https://doi.org/10.3758/s13428-024-02513-1。SWOW 数据采用 CC BY-NC-ND 3.0，仅在本地用于非商业研究评测，原始数据不随本仓库分发。
- 0.12 公共语料验证使用中文维基百科、中文维基文库、中文维基新闻、MDN 中文文档、Vue 中文文档、Tatoeba 普通话例句与 ACL Anthology 论文的固定快照；逐项来源、许可证与哈希见 `benchmark/public_corpus_manifest.json`，原始文本不随本仓库分发。
- 默认停用词表为项目自建，未引用外部词表。

## 许可与署名

代码与文档采用不同许可证：

- **代码**：[PolyForm Noncommercial 1.0.0](LICENSE)——允许个人与非商业使用、修改与再分发，禁止商业使用；分发源码须保留 `Required Notice` 版权行。
- **文档**：[CC BY-NC 4.0](LICENSE-DOCS)——允许非商业范围内分享与演绎，须署名，禁止商业目的。

第三方组件保留其原有开源许可证，不受上述许可约束；当前版本无第三方运行时依赖。版权署名：**xiaoyu-hue**。商业授权请联系版权所有者另行协商。
