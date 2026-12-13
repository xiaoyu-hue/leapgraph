# LeapGraph API 接口文档

| 项目 | 内容 |
|---|---|
| 文档名称 | LeapGraph API 接口文档 |
| 文档编号 | LG-API-005 |
| 版本 | v1.0 |
| 状态 | 评审稿 |
| 生效日期 | 2026-12-01 |
| 适用产品版本 | LeapGraph v0.12.0（历次修订见下） |

## 修订历史

| 版本 | 日期 | 修订人 | 说明 |
|---|---|---|---|
| v1.0 | 2026-12-01 | 架构负责人 | 首版，覆盖 Python API 与命令行 |
| v1.1 | 2026-12-02 | 架构负责人 | 对应 0.4.0：新增 DiffusionParams、DiffusionResult、`diffuse` 方法与命令 |
| v1.2 | 2026-12-02 | 架构负责人 | 对应 0.4.1：新增 RelatedParams、RelatedResult、`related` 方法与命令、`normalize_fullwidth` |
| v1.3 | 2026-12-02 | 架构负责人 | 对应 0.5.0：`diffuse` / `related` 增加 backend 参数，DiffusionResult 增加 backend 字段，新增 2.10 后端选择 |
| v1.4 | 2026-12-13 | 架构负责人 | 对应 0.9.0：`related` 取消按度数路由，改为扩散排名与一阶共现排名的 RRF 融合；`related` / `related_nodes` 增加 backend 参数；RelatedParams 只剩 damping/tol，RelatedResult 去掉 method；DiffusionParams 默认值改 0.96/1e-6 |
| v1.5 | 2026-12-13 | 架构负责人 | 对应 0.10.0：`walk` 默认反回头并惩罚近期重复；WalkParams 增加 avoid_backtrack/repeat_penalty；命令行增加 --allow-backtrack/--repeat-penalty |

## 1. 接口概览

LeapGraph 提供两类接口：

- **Python API**：面向开发者集成，主入口为 `LeapGraph` 类与若干函数。
- **命令行接口**：面向教学与快速验证，命令为 `leapgraph`。

所有公共接口均有类型标注与文档字符串。Python 3.11 及以上。

## 2. 数据类型

### 2.1 Edge

```python
@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    weight: float
    cooccurrence: int
```

不可变，表示一条无向带权边。

### 2.2 LearningParams

```python
@dataclass
class LearningParams:
    smoothing: bool = True
    min_weight: float = 0.0
    min_cooccurrence: int = 2
```

- `smoothing`：是否启用加一平滑，默认开启。
- `min_weight`：权重下限，低于此值的边被丢弃，默认 0.0。
- `min_cooccurrence`：共现次数下限，低于此值的概念对不建边，默认 2（v0.2 新增）；设为 1 可恢复 v0.1 的不过滤行为。

### 2.3 WalkParams

```python
@dataclass
class WalkParams:
    temperature: float = 1.0
    steps: int = 5
    seed: int | None = None
    avoid_backtrack: bool = True
    repeat_penalty: float = 2.0
```

- `temperature`：温度 T，必须 > 0。
- `steps`：步数，必须为正整数。
- `seed`：随机种子，`None` 表示使用系统随机源。
- `avoid_backtrack`：是否避免立即回到上一个节点，默认开启；上一个节点是唯一邻居时仍会回头。
- `repeat_penalty`：近期已访问节点的软惩罚强度，必须为非负数，默认 2.0；设为 0 关闭。惩罚随访问时间衰减，仍允许形成闭环。

### 2.4 WalkResult

```python
@dataclass
class WalkResult:
    start: str
    path: tuple[str, ...]
    steps: tuple[WalkStep, ...]
```

- `path`：从起点开始的完整路径。
- `steps`：每一步的详情。

```python
@dataclass(frozen=True)
class WalkStep:
    source: str
    chosen: str | None             # 无邻居时为 None
    candidates: dict[str, float]   # 邻居到其被选概率的映射
```

### 2.5 IngestParams

```python
@dataclass
class IngestParams:
    unit: str = "sentence"                       # sentence | paragraph
    min_length: int = 1
    use_pos: bool = True
    max_terms: int = 0                           # 0 表示不限制
    stopwords: frozenset[str] = DEFAULT_STOPWORDS
    userdict: str | None = None
    strip_appendix: bool = True
    normalize_script: str = "simplified"  # simplified | none
    hmm: bool = True
```

- `unit`：片段切分单位。`sentence` 按句末标点与换行切；`paragraph` 按空行切。
- `min_length`：词长下限。默认 1，保留"月""愁"这类单字实词。
- `use_pos`：是否按词性白名单过滤（名词、动词、形容词、成语、习用语、时间词、处所词、英文）。
- `max_terms`：单片段词数上限，超出时按 25% 重叠的窗口切分。
- `stopwords`：停用词集合，与内置表合并后生效。内置表包含简体、繁体/文言与英文功能词；英文词按大小写不敏感匹配。
- `userdict`：jieba 自定义词典路径，每行 `词 [词频] [词性]`；仅默认分词器使用，默认简繁归一时应使用简体词形。
- `strip_appendix`：是否剥离文末注释区，默认开启。
- `normalize_script`：`simplified` 默认用 OpenCC t2s 在分词前转简体，证据原文不变；`none` 保留原字形。
- `hmm`：是否启用 jieba HMM 未知词识别，默认开启；关闭更快但未知专名更易切碎，仅默认分词器使用。

### 2.6 DiffusionParams（v0.4.0 新增）

```python
@dataclass
class DiffusionParams:
    damping: float = 0.96
    tol: float = 1e-6
    max_iter: int = 200
```

- `damping`：阻尼系数，即每轮沿边继续扩散的概率，取值须在 (0, 1) 内。越小越贴近种子，越大越向全图铺开。默认 0.96 由 705 个留出种子的检索评测确定（优于教科书的 0.85 达 +0.0090）。
- `tol`：收敛阈值，相邻两轮分数的一范数差小于该值即停止迭代。默认 1e-6，与阻尼 0.96 配套。
- `max_iter`：最大迭代轮数，防止不收敛时死循环。

### 2.7 DiffusionResult（v0.4.0 新增）

```python
@dataclass(frozen=True)
class DiffusionResult:
    seeds: tuple[str, ...]
    scores: dict[str, float]
    ranking: tuple[str, ...]
    iterations: int
    converged: bool
    backend: str = "python"          # v0.5.0

    def top(self, k: int, exclude_seeds: bool = True) -> tuple[tuple[str, float], ...]: ...
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `seeds` | `tuple[str, ...]` | 种子节点，分数质量由这些节点注入 |
| `scores` | `dict[str, float]` | 全部节点的相关度分数，总和为 1 |
| `ranking` | `tuple[str, ...]` | 按分数降序排列；同分按名称升序，保证确定性 |
| `iterations` | `int` | 实际迭代轮数 |
| `converged` | `bool` | 是否在 `max_iter` 内达到 `tol` |
| `backend` | `str` | 实际计算后端：`python` 或 `scipy`（v0.5.0 新增，有默认值，按位置构造不受影响） |

`top(k, exclude_seeds=True)` 返回前 k 名 `(节点, 分数)`。默认剔除种子——种子恒为第一名，不参与命中统计。

### 2.8 RelatedParams（v0.4.1 新增，v0.9.0 精简）

```python
@dataclass(frozen=True)
class RelatedParams:
    damping: float = 0.96
    tol: float = 1e-6
```

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `damping` | `float` | `0.96` | 扩散阻尼系数，须在 (0, 1) 内；默认值来自 705 题检索评测 |
| `tol` | `float` | `1e-6` | 收敛阈值，须为正数；与阻尼 0.96 配套，更严更容易撞迭代上限 |

> v0.9.0 移除 `degree_threshold`、`hub_penalty`。按度数路由已被全量评测推翻（PPR 的优势集中在高度数档，整体仍胜一阶），枢纽惩罚实测显著变差，详见 [02-系统架构设计文档](02-系统架构设计文档.md) 与 CHANGELOG 0.9.0。`RelatedParams` 不含融合参数——`RRF_OFFSET=60`、`RRF_WEIGHT=0.2` 是模块常量，不开放调参。

### 2.9 RelatedResult（v0.4.1 新增，v0.9.0 精简）

```python
@dataclass(frozen=True)
class RelatedResult:
    seed: str
    seed_degree: int
    scores: dict[str, float]
    ranking: tuple[str, ...]

    def top(self, k: int = 10) -> tuple[tuple[str, float], ...]: ...
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `seed` | `str` | 查询的种子节点 |
| `seed_degree` | `int` | 种子的连接度；度数 1–2 说明语料证据稀薄，答案天然不可靠 |
| `scores` | `dict[str, float]` | 节点到相关度分数的映射，已剔除种子，最大值为 1 |
| `ranking` | `tuple[str, ...]` | 按 (分数降序, 名称升序) 排列 |

### 2.10 后端选择（v0.5.0 新增）

```python
from leapgraph import BACKEND_ENV, reset_backend_cache, resolve_backend

resolve_backend()            # -> "scipy" 或 "python"，按当前环境判断
resolve_backend("python")    # 强制纯 Python
reset_backend_cache()        # 清空探测缓存，动态安装依赖后使用
```

| 取值 | 来源 | 行为 |
|---|---|---|
| `"python"` | 入参或环境变量 | 强制纯 Python，不尝试导入 scipy |
| `"scipy"` | 入参或环境变量 | 强制稀疏后端；依赖缺失时抛 `DiffusionParameterError` |
| `"auto"` | 默认 | 能导入 numpy/scipy 就用 scipy，否则退回 python |

环境变量名为 `LEAPGRAPH_PPR_BACKEND`（常量 `BACKEND_ENV`）。取值非法时抛 `DiffusionParameterError`。

## 3. Python API

### 3.1 导入方式

```python
import leapgraph
from leapgraph import LeapGraph, LearningParams, WalkParams
```

`leapgraph.__all__` 包含：`LeapGraph`、`Edge`、`Graph`、`LeapGraphError`、`LearningParams`、`WalkParams`、`WalkResult`、`WalkStep`、`DiffusionParams`、`DiffusionResult`、`DiffusionParameterError`、`RelatedParams`、`RelatedResult`、`RelatedParameterError`、`UnknownNodeError`、`CorpusError`、`VersionMismatchError`、`IngestError`、`IngestParams`、`learn_weights`、`random_walk`、`diffuse`、`related_nodes`、`resolve_backend`、`reset_backend_cache`、`BACKEND_ENV`、`find_cycles`、`build_episodes`、`ingest_file`、`normalize_fullwidth`。

### 3.2 LeapGraph 类

主门面类。

#### from_episodes

```python
@classmethod
def from_episodes(
    cls,
    episodes: list[list[str]],
    params: LearningParams | None = None,
) -> LeapGraph
```

从经验数据构建图。

- 参数 `episodes`：经验片段列表，每个片段为概念标签列表。
- 参数 `params`：学习参数，缺省用默认值。
- 返回：`LeapGraph` 实例。
- 异常：数据为空时抛 `ValueError`。

示例：

```python
episodes = [
    ["天空", "云", "降水"],
    ["云", "降水", "地面"],
]
lg = LeapGraph.from_episodes(episodes)
```

#### walk

```python
def walk(self, start: str, params: WalkParams | None = None) -> WalkResult
```

从起点做多步跳跃。

- 参数 `start`：起点概念，必须已存在于图中。
- 参数 `params`：跳跃参数。
- 返回：`WalkResult`。
- 异常：起点不存在抛 `UnknownNodeError`；温度 ≤ 0 或步数非正抛 `InvalidParameterError`。

示例：

```python
result = lg.walk("天空", WalkParams(temperature=0.5, steps=5, seed=42))
print(result.path)
```

#### diffuse（v0.4.0 新增）

```python
def diffuse(
    self,
    seeds: str | list[str],
    params: DiffusionParams | None = None,
) -> DiffusionResult
```

从种子出发做个性化 PageRank，返回全图相关度排序。

- 参数 `seeds`：单个种子，或种子列表；多种子时质量均分。
- 参数 `params`：扩散参数，省略时用默认值（阻尼 0.96、收敛阈值 1e-6）。
- 返回：`DiffusionResult`，含分数、排序、迭代轮数与收敛标记。
- 异常：种子为空、种子不在图中、阻尼越界或迭代参数非法时抛 `DiffusionParameterError`。

与 `walk()` 的区别：`walk()` 给出一条有长度上限的采样路径；`diffuse()` 给出全图每个节点的分数与稳定排名。要做"最相关的 10 个概念"，用 `diffuse()`。

示例：

```python
from leapgraph import DiffusionParams

result = lg.diffuse("月色", DiffusionParams(damping=0.96))
for node, score in result.top(5):
    print(f"{node}: {score:.6f}")

# 多种子
result = lg.diffuse(["月色", "思念"])
print(result.ranking[:10])
```

#### related（v0.4.1 新增，v0.9.0 改为双路融合）

```python
def related(
    self,
    seed: str,
    params: RelatedParams | None = None,
    backend: str | None = None,
) -> RelatedResult
```

查询与种子最相关的概念。**这是面向使用者的推荐入口**，不必自己判断该用 `walk` 还是 `diffuse`。

- 参数 `seed`：单个种子节点，须存在于图中。
- 参数 `params`：扩散参数，省略时用默认值（阻尼 0.96、收敛阈值 1e-6）。
- 参数 `backend`：计算后端，`"python"` / `"scipy"` / `"auto"`，省略时按环境变量选择（v1.3 起已有）。
- 返回：`RelatedResult`，分数已归一化到最大值 1，且不含种子自身。
- 异常：阻尼越界或收敛阈值非正抛 `RelatedParameterError`；种子不在图中抛 `UnknownNodeError`；后端取值非法抛 `DiffusionParameterError`。

实现把两路排名融合成一个分数：以种子为唯一质量源跑个性化 PageRank 得到扩散排名，种子直连邻居按边权（NPMI）得到一阶排名，两者用倒数排名融合
`score = 1/(60 + rank_ppr) + 0.2/(60 + rank_npmi)` 相加（非邻居只有第一项），再归一化排序。

v0.4.1–0.8.x 按种子度数在「一阶 NPMI 排序」与「PPR 扩散」之间切换，v0.9.0 改为融合。分档评测显示 PPR 的优势集中在高度数种子（度 16+ 领先 0.075），而度 9–15 上反而输给一阶（0.374 对 0.398）——两个信号各有强项，所以合成一个分数，而不是再按度数选。全量 448 个留出种子上 P@10 从 0.425 升到 0.465（+0.040，95% 置信区间 +0.030–+0.049）。数据见 [benchmark/RESULTS.md](../benchmark/RESULTS.md)。

示例：

```python
result = lg.related("闰土")
print(result.seed_degree)   # 20——度数低说明语料证据稀薄
for node, score in result.top(5):
    print(f"{node}: {score:.6f}")
```

#### cycles

```python
def cycles(self, max_length: int = 6) -> list[tuple[str, ...]]
```

枚举简单环。

- 参数 `max_length`：环的最大长度，默认 6。
- 返回：去重排序后的环列表。
- 异常：`max_length < 3` 抛 `InvalidParameterError`。

#### save

```python
def save(self, path: str | Path) -> None
```

把图与学习参数保存为 JSON 文件。

#### load

```python
@classmethod
def load(cls, path: str | Path) -> LeapGraph
```

从 JSON 文件加载图。

- 异常：版本不兼容抛 `VersionMismatchError`；文件损坏抛 `ValueError`。

### 3.3 底层函数

底层函数面向需要精细控制的调用方，正常集成推荐使用 `LeapGraph`。

```python
def learn_weights(
    episodes: list[list[str]],
    params: LearningParams,
) -> Graph

def random_walk(
    graph: Graph,
    start: str,
    params: WalkParams,
) -> WalkResult

def find_cycles(
    graph: Graph,
    max_length: int = 6,
) -> list[tuple[str, ...]]

def diffuse(
    graph: Graph,
    seeds: str | Iterable[str],
    params: DiffusionParams | None = None,
    backend: str | None = None,
) -> DiffusionResult

def related_nodes(
    graph: Graph,
    seed: str,
    params: RelatedParams | None = None,
    backend: str | None = None,
) -> RelatedResult

def resolve_backend(choice: str | None = None) -> str
def reset_backend_cache() -> None
```

`backend` 控制扩散的计算后端（v0.5.0）：`"python"` / `"scipy"` / `"auto"`，`None` 时读环境变量
`LEAPGRAPH_PPR_BACKEND` 再缺省为 `auto`。`resolve_backend()` 返回实际会用的后端名，
`reset_backend_cache()` 清空探测缓存（运行期动态安装依赖后需要调用）。

`related_nodes()` 是 `LeapGraph.related()` 的纯函数实现：单一路径跑 PPR 并排序，不修改图状态；阻尼越界、收敛阈值非正或种子不在图中时抛 `RelatedParameterError`。

### 3.4 I/O 函数

```python
def load_episodes(path: str | Path) -> list[list[str]]

def save_graph(graph: Graph, params: LearningParams, path: str | Path) -> None
def load_graph(path: str | Path) -> tuple[Graph, LearningParams]

def build_episodes(text: str, params: IngestParams | None = None,
                   tokenizer: Tokenizer | None = None) -> list[list[str]]
def ingest_file(path: str | Path, params: IngestParams | None = None,
                tokenizer: Tokenizer | None = None) -> list[list[str]]
def split_units(text: str, unit: str = "sentence") -> list[str]
def load_stopwords(path: str | Path) -> frozenset[str]
def normalize_fullwidth(text: str) -> str
```

`normalize_fullwidth`（v0.4.1 新增）：把全角数字与拉丁字母转半角，中文全角标点保持原样。`build_episodes()` 会在切分前自动调用它——`阿Ｑ` 因此变成 `阿Q`，而 `，。：；！？` 不受影响（不使用 NFKC 的原因正在于此）。可以单独调用，用于预处理自己的文本。

`build_episodes` 与 `ingest_file`（v0.3.0 新增）：

- 返回值为经验数据片段列表，可直接作为 `LeapGraph.from_episodes()` 的输入或写入 JSON 的 `episodes` 字段。
- `tokenizer` 签名为 `(text: str) -> Iterable[tuple[str, str]]`，产出 `(词, 词性)`；词性为空串时跳过词性过滤。缺省使用 jieba，未安装抛 `IngestError`。
- 少于两个概念的片段被丢弃——单个概念不产生共现。
- 文本为空、路径为目录、非 UTF-8 编码均抛 `IngestError`。

## 4. 命令行接口

### 4.1 通用

```bash
leapgraph --version
leapgraph <子命令> --help
```

所有子命令支持 `--help`。参数错误返回退出码 2。

### 4.2 learn

从经验数据学习并保存图。

```bash
leapgraph learn -i episodes.json -o graph.json [--no-smoothing]
```

| 参数 | 说明 | 必填 |
|---|---|---|
| `-i` | 输入数据文件 | 是 |
| `-o` | 输出图文件 | 是 |
| `--no-smoothing` | 关闭加一平滑 | 否 |

### 4.3 walk

```bash
leapgraph walk -g graph.json -s 天空 -n 5 -t 0.5 --seed 42 --repeat-penalty 2.0
```

| 参数 | 说明 | 默认值 |
|---|---|---|
| `-g` | 图文件 | 必填 |
| `-s` | 起点 | 必填 |
| `-n` | 步数 | 5 |
| `-t` | 温度 | 1.0 |
| `--seed` | 随机种子 | 无 |

### 4.4 cycles

```bash
leapgraph cycles -g graph.json --max-length 6
```

### 4.5 diffuse（v0.4.0 新增）

从种子扩散，输出全图相关度排名。

```bash
leapgraph diffuse -g graph.json -s 月色 [-s 思念] [-k 10] [--damping 0.96] [--include-seeds]
```

- `-s/--seed`：种子概念，必须指定；重复给出即为多种子扩散，质量均分。
- `-k/--top`：输出前 k 名，默认 10。
- `--damping`：阻尼系数，取值 (0,1)，默认 0.96。
- `--include-seeds`：结果中包含种子本身，默认剔除。
- 排名输出到 stdout，简要统计（节点数、迭代轮数、是否收敛）输出到 stderr。
- 种子为空或不在图中时返回退出码 4。

### 4.6 related（v0.4.1 新增，v0.9.0 改为双路融合）

查询与某概念最相关的概念。

```bash
leapgraph related -g graph.json -s 闰土 [-k 10] [--damping 0.96]
```

- `-s/--seed`：种子概念，必须指定，只能一个。
- `-k/--top`：输出前 k 名，默认 10。
- `--damping`：阻尼系数，取值 (0,1)，默认 0.96。
- 排名输出到 stdout；stderr 输出一行摘要，含种子度数、候选数。
- 种子不在图中返回退出码 4；参数非法同样返回 4。

### 4.7 demo

```bash
leapgraph demo
```

使用内置示例数据依次执行学习、跳跃、闭环检测并打印结果，不需要外部文件。

### 4.8 ingest（v0.3.0 新增）

从纯文本提取概念片段。

```bash
leapgraph ingest -i notes.txt -o episodes.json \
  [--unit sentence|paragraph] [--no-pos] [--min-length 1] \
  [--max-terms 0] [--stopwords stop.txt] [--userdict dict.txt] \
  [--script simplified|none] [--no-hmm]
```

- `--unit`：切分单位，默认 `sentence`。
- `--no-pos`：关闭词性过滤，仅靠停用词。
- `--min-length`：词长下限，默认 1。
- `--max-terms`：单片段词数上限，默认 0 不限；长文建议 20。
- `--stopwords`：追加停用词文件，每行一个。
- `--userdict`：jieba 自定义词典，补充领域术语。
- `--script`：简繁归一模式，默认 `simplified`；`none` 保留原字形。
- `--no-hmm`：关闭 jieba HMM 未知词识别，快速摄入模式。
- 输出含 `episodes` 与 `meta`（`source`、`unit`、`use_pos`、`normalize_script`、`hmm`、`episode_count`、`concept_count`）；`learn` 只读 `episodes`。
- 未提取到任何片段时输出提示并返回退出码 2。

## 5. 异常类型

| 异常 | 含义 | 典型触发 |
|---|---|---|
| `CorpusError` | 经验数据格式错误 | 缺少 `episodes` 字段 |
| `IngestError` | 文本摄入错误 | 文本非 UTF-8、分词器缺失、切分单位非法 |
| `VersionMismatchError` | 图文件版本不兼容 | 主版本号不匹配 |
| `UnknownNodeError` | 起点不存在 | `walk` 传入未知节点 |
| `InvalidParameterError` | 参数取值非法 | 温度 ≤ 0、步数非正 |
| `DiffusionParameterError` | 扩散参数非法 | 种子为空或不在图中、阻尼不在 (0,1)、`max_iter` < 1；指定的后端不可用或环境变量取值非法 |
| `RelatedParameterError` | 相关查询参数非法 | 种子不在图中、阈值为负、惩罚为负、阻尼不在 (0,1) |

异常类均继承自 `LeapGraphError`（继承自 `Exception`），便于统一捕获。

## 6. 退出码

| 退出码 | 含义 |
|---|---|
| 0 | 成功 |
| 1 | 运行时错误 |
| 2 | 参数或输入错误 |
| 3 | 图文件版本不兼容 |
| 4 | 起点或种子不存在 |

## 7. 完整示例

```python
from leapgraph import LeapGraph, LearningParams, WalkParams

episodes = [
    ["天空", "云", "降水"],
    ["云", "降水", "地面"],
    ["降水", "地面", "植物"],
    ["天空", "太阳", "白昼"],
]

lg = LeapGraph.from_episodes(episodes, LearningParams(smoothing=True))
lg.save("graph.json")

result = lg.walk("天空", WalkParams(temperature=0.5, steps=5, seed=42))
for step in result.steps:
    print(step.source, "->", step.chosen, step.candidates)

for cycle in lg.cycles(max_length=6):
    print(cycle)
```


## 证据层 API（v0.11.0）

- `LeapGraph.from_text(text, params=None, ingest_params=None, tokenizer=None, source=None)`：摄入文本、学习语义图并保留片段出处。
- `LeapGraph.from_records(records, params=None)`：从 `EpisodeRecord` 列表学习。
- `LeapGraph.from_episodes(..., episode_texts=None, episode_sources=None, store_evidence=True)`：默认保留证据片段。
- `related(seed, use_evidence=False, evidence_params=None)`：默认保持双路融合；开启后加入证据二部图第三路排名。
- `related_evidence(seed, support_limit=3)`：返回 `EvidenceResult`，每项含概念、分数与支撑 `EpisodeRecord`。
- `complete(cues, support_limit=3)`：多线索证据图 + Hopfield 补全。
- `explain(seed, candidate, support_limit=3)`：返回同时包含两者的直接支撑片段。
- CLI：`related --evidence/--show-support`、`complete -s 线索1 -s 线索2`、`explain -s 种子 -c 候选`。
