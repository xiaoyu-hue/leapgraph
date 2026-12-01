# LeapGraph API 接口文档

| 项目 | 内容 |
|---|---|
| 文档名称 | LeapGraph API 接口文档 |
| 文档编号 | LG-API-005 |
| 版本 | v1.0 |
| 状态 | 评审稿 |
| 生效日期 | 2026-12-01 |
| 适用产品版本 | LeapGraph v0.1.0（设计基线）；v0.2.0 含算法修订 |

## 修订历史

| 版本 | 日期 | 修订人 | 说明 |
|---|---|---|---|
| v1.0 | 2026-12-01 | 架构负责人 | 首版，覆盖 Python API 与命令行 |

## 1. 接口概览

LeapGraph 提供两类接口：

- **Python API**：面向开发者集成，主入口为 `LeapGraph` 类与若干函数。
- **命令行接口**：面向教学与快速验证，命令为 `leapgraph`。

所有公共接口均有类型标注与文档字符串。Python 3.15 最低版本要求。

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
```

- `temperature`：温度 T，必须 > 0。
- `steps`：步数，必须为正整数。
- `seed`：随机种子，`None` 表示使用系统随机源。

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

## 3. Python API

### 3.1 导入方式

```python
import leapgraph
from leapgraph import LeapGraph, LearningParams, WalkParams
```

`leapgraph.__all__` 包含：`LeapGraph`、`Edge`、`Graph`、`LeapGraphError`、`LearningParams`、`WalkParams`、`WalkResult`、`WalkStep`、`UnknownNodeError`、`CorpusError`、`VersionMismatchError`、`learn_weights`、`random_walk`、`find_cycles`。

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
```

### 3.4 I/O 函数

```python
def load_episodes(path: str | Path) -> list[list[str]]

def save_graph(graph: Graph, params: LearningParams, path: str | Path) -> None
def load_graph(path: str | Path) -> tuple[Graph, LearningParams]
```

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
leapgraph walk -g graph.json -s 天空 -n 5 -t 0.5 --seed 42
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

### 4.5 demo

```bash
leapgraph demo
```

使用内置示例数据依次执行学习、跳跃、闭环检测并打印结果，不需要外部文件。

## 5. 异常类型

| 异常 | 含义 | 典型触发 |
|---|---|---|
| `CorpusError` | 经验数据格式错误 | 缺少 `episodes` 字段 |
| `VersionMismatchError` | 图文件版本不兼容 | 主版本号不匹配 |
| `UnknownNodeError` | 起点不存在 | `walk` 传入未知节点 |
| `InvalidParameterError` | 参数取值非法 | 温度 ≤ 0、步数非正 |

异常类均继承自 `LeapGraphError`（继承自 `Exception`），便于统一捕获。

## 6. 退出码

| 退出码 | 含义 |
|---|---|
| 0 | 成功 |
| 1 | 运行时错误 |
| 2 | 参数或输入错误 |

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
