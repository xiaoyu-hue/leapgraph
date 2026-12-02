"""全系统共享的数据结构定义。

本模块只定义数据结构与不依赖业务逻辑的基础操作，不含任何算法实现，
也不依赖文件、命令行或其他项目模块。核心层、I/O 层、应用层均依赖本模块。

设计要点：
    - Edge 为不可变值对象，保证作为字典键或集合元素时行为稳定。
    - Graph 以规范化键 (min(a,b), max(a,b)) 存储无向边，保证边唯一。
    - adjacency 同步维护双向邻接，采样时无需遍历全部边。
"""

from __future__ import annotations

from dataclasses import dataclass, field


class LeapGraphError(Exception):
    """LeapGraph 全部自定义异常的基类，便于统一捕获。"""


def _normalize_pair(a: str, b: str) -> tuple[str, str]:
    """把无向边两端按字典序规范化，使 (a,b) 与 (b,a) 得到同一把键。"""
    return (a, b) if a <= b else (b, a)


@dataclass(frozen=True, slots=True)
class Edge:
    """一条无向带权边。

    属性:
        source: 规范化后的起点（字典序较小者）。
        target: 规范化后的终点（字典序较大者）。
        weight: 关联权重，非负有限浮点数。
        cooccurrence: 两端在经验数据中共同出现的次数。
    """

    source: str
    target: str
    weight: float
    cooccurrence: int


@dataclass(slots=True)
class LearningParams:
    """权重学习参数。

    属性:
        smoothing: 是否启用加一平滑，避免零概率导致的无穷 PMI。
        min_weight: 权重下限，低于此值的边在生成图时丢弃。
        min_cooccurrence: 共现次数下限，低于此次数的概念对不建边。
            默认 2，用于过滤只同框一次的偶然搭配（v0.2 新增）。
    """

    smoothing: bool = True
    min_weight: float = 0.0
    min_cooccurrence: int = 2


@dataclass(slots=True)
class WalkParams:
    """随机游走参数。

    属性:
        temperature: 采样温度，必须为正数。越小越确定，越大越随机。
        steps: 步数，必须为正整数。
        seed: 随机种子，固定后结果可复现；None 表示不固定。
    """

    temperature: float = 1.0
    steps: int = 5
    seed: int | None = None


@dataclass(slots=True)
class DiffusionParams:
    """个性化 PageRank 扩散参数。

    属性:
        damping: 阻尼系数，即每轮沿边继续扩散的概率，取值须在 (0, 1) 内。
            经验值 0.85；越小越贴近种子，越大越向全图铺开。
        tol: 收敛阈值，相邻两轮分数的一范数差小于该值即停止迭代。
        max_iter: 最大迭代轮数，防止不收敛时死循环。
    """

    damping: float = 0.85
    tol: float = 1e-10
    max_iter: int = 200


@dataclass(frozen=True, slots=True)
class DiffusionResult:
    """一次扩散的排序结果。

    属性:
        seeds: 种子节点元组，分数质量由这些节点注入。
        scores: 全部节点的相关度分数，总和归一为 1。
        ranking: 按分数降序排列的节点元组，同分按名称升序，保证确定性。
        iterations: 实际迭代轮数。
        converged: 是否在 max_iter 内达到 tol。
        backend: 实际使用的计算后端，"python" 或 "scipy"（v0.5.0 新增）。
            两者排序结果一致，仅速度不同；暴露出来便于排查环境问题。
    """

    seeds: tuple[str, ...]
    scores: dict[str, float]
    ranking: tuple[str, ...]
    iterations: int
    converged: bool
    backend: str = "python"

    def top(
        self, k: int, exclude_seeds: bool = True
    ) -> tuple[tuple[str, float], ...]:
        """取前 k 名（默认剔除种子本身），返回 (节点, 分数) 列表。

        剔除种子是检索评测的常规做法：种子恒为第一名，不参与命中统计。
        """
        seed_set = set(self.seeds) if exclude_seeds else set()
        result: list[tuple[str, float]] = []
        for node in self.ranking:
            if node in seed_set:
                continue
            result.append((node, self.scores[node]))
            if len(result) >= k:
                break
        return tuple(result)


@dataclass(frozen=True, slots=True)
class RelatedParams:
    """相关概念查询参数。

    决定用哪种排序策略——这是离线评测得出的结论，不是拍脑袋：

        * 种子度数足够时（默认 ≥4），一阶邻居的 NPMI 权重就是最好的答案。
          图干净时把影响力扩散到全图，只会让「人」「大」「见」这类高连接
          度词占满前排。
        * 种子孤立时（度 ≤3，例如只有一两个邻居），一阶排序等于没有排序，
          此时改用扩散按多跳补全。实测孤立种子上 P@10 是一阶的 5 倍。

    属性:
        degree_threshold: 度数达到该值时走一阶排序，低于则走扩散补全。
            评测中门槛取 2–16 结果完全一致（P@10 恒为 0.230），故默认 4。
        damping: 走扩散时的阻尼系数。
        hub_penalty: 扩散分数除以「度数 ** hub_penalty」，压低枢纽词。
            实测 0.5 优于 1.0（惩罚过重会连答案里的低频词一起打下去）。
    """

    degree_threshold: int = 4
    damping: float = 0.85
    hub_penalty: float = 0.5


@dataclass(frozen=True, slots=True)
class RelatedResult:
    """一次相关概念查询的结果。

    属性:
        seed: 查询的种子节点。
        method: 实际采用的策略，``neighbors``（一阶）或 ``diffusion``（扩散）。
        seed_degree: 种子的连接度，决定策略的那项指标。
        scores: 节点到相关度分数的映射。
        ranking: 按 (分数降序, 名称升序) 排列的节点元组。
    """

    seed: str
    method: str
    seed_degree: int
    scores: dict[str, float]
    ranking: tuple[str, ...]

    def top(self, k: int = 10) -> tuple[tuple[str, float], ...]:
        """取前 k 名，返回 (节点, 分数) 列表。"""
        return tuple((n, self.scores[n]) for n in self.ranking[:k])


@dataclass(frozen=True, slots=True)
class WalkStep:
    """游走中一步的可解释记录。

    属性:
        source: 本步出发节点。
        candidates: 候选邻居到其被采样概率的映射。
        chosen: 本步实际走到的节点；无邻居时为 None。
    """

    source: str
    candidates: dict[str, float] = field(default_factory=dict)
    chosen: str | None = None


@dataclass(frozen=True, slots=True)
class WalkResult:
    """一次完整游走的可解释结果。

    属性:
        start: 起点。
        path: 依次经过的节点序列，第一个元素为起点。
        steps: 每一步的候选概率与实际选择，用于解释"为什么这样跳"。
    """

    start: str
    path: tuple[str, ...]
    steps: tuple[WalkStep, ...]


class Graph:
    """无向带权图。

    内部同时维护 edges（规范化边表）与 adjacency（双向邻接表），
    二者在 add_edge 时同步更新，保证一致性。
    """

    __slots__ = ("nodes", "edges", "adjacency", "_cooccurrence", "_version", "__weakref__")

    def __init__(self) -> None:
        self.nodes: set[str] = set()
        self.edges: dict[tuple[str, str], float] = {}
        self.adjacency: dict[str, dict[str, float]] = {}
        self._cooccurrence: dict[tuple[str, str], int] = {}
        # 每次结构变更递增。上层（如稀疏矩阵缓存）可据此判断缓存是否过期，
        # 避免每次查询都重建；__weakref__ 让缓存能在图被回收时自动释放。
        self._version: int = 0

    @property
    def version(self) -> int:
        """结构版本号，每次 add_edge 递增；只增不减，仅供缓存失效判断。"""
        return self._version

    def add_edge(self, a: str, b: str, weight: float, cooccurrence: int) -> None:
        """添加或更新一条无向边，并同步维护节点集与邻接表。

        重复添加同一条边时，后一次覆盖前一次的权重与共现次数。
        """
        key = _normalize_pair(a, b)
        self.nodes.add(a)
        self.nodes.add(b)
        self.edges[key] = weight
        self._cooccurrence[key] = cooccurrence
        self.adjacency.setdefault(a, {})[b] = weight
        self.adjacency.setdefault(b, {})[a] = weight
        self._version += 1

    def neighbors(self, node: str) -> dict[str, float]:
        """返回节点的邻接字典；节点不存在时返回空字典。"""
        return dict(self.adjacency.get(node, {}))

    def has_node(self, node: str) -> bool:
        """判断节点是否在图中。"""
        return node in self.nodes

    def cooccurrence(self, a: str, b: str) -> int:
        """返回两端共同出现次数；边不存在时返回 0。"""
        return self._cooccurrence.get(_normalize_pair(a, b), 0)

    def weight(self, a: str, b: str) -> float | None:
        """返回无向边权重；边不存在时返回 None。"""
        return self.edges.get(_normalize_pair(a, b))

    def to_edges(self) -> list[Edge]:
        """把所有边转换为 Edge 列表，按 (source, target) 排序，便于稳定输出。"""
        result = [
            Edge(source=a, target=b, weight=w, cooccurrence=self._cooccurrence[(a, b)])
            for (a, b), w in self.edges.items()
        ]
        result.sort(key=lambda e: (e.source, e.target))
        return result
