"""全系统共享的数据结构定义。

本模块只定义数据结构与不依赖业务逻辑的基础操作，不含任何算法实现，
也不依赖文件、命令行或其他项目模块。核心层、I/O 层、应用层均依赖本模块。

设计要点：
    - Edge 为不可变值对象，保证作为字典键或集合元素时行为稳定。
    - Graph 以规范化键 (min(a,b), max(a,b)) 存储无向边，保证边唯一。
    - adjacency 同步维护双向邻接，采样时无需遍历全部边。
    - Graph 的三个结构属性（nodes / edges / adjacency）对外只读。
      写入必须经 add_node / add_edge，否则 edges 与 adjacency 会分裂，
      且 version 不变会让上层缓存（如 PPR 矩阵）继续返回过期结果。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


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
        max_neighbors_per_node: 每节点最多保留的边数；None 表示不限制。
            小材料模式用它抑制单次共现造成的边爆炸。保留规则为对称并集：
            一条边只要进入任一端点的前 K 名就保留，避免单向截断破坏无向语义。
        source_weights: 按 EpisodeRecord.source_kind 设置的片段权重。
            未列出的来源权重为 1；权重必须为正数。来源权重只影响概率统计，
            边上的 cooccurrence 仍记录原始共现次数。
    """

    smoothing: bool = True
    min_weight: float = 0.0
    min_cooccurrence: int = 2
    max_neighbors_per_node: int | None = None
    source_weights: Mapping[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class WalkParams:
    """随机游走参数。

    属性:
        temperature: 采样温度，必须为正数。越小越确定，越大越随机。
        steps: 步数，必须为正整数。
        seed: 随机种子，固定后结果可复现；None 表示不固定。
        avoid_backtrack: 是否避免立即回到上一个节点。默认开启；若上一个节点
            是唯一邻居，仍会回头，不会因此提前停止。
        repeat_penalty: 对近期已访问节点的软惩罚强度，必须为非负数。默认 2.0；
            设为 0 可关闭。惩罚随访问时间衰减，因此仍允许形成闭环，只是降低
            在小范围内反复打转的概率。
    """

    temperature: float = 1.0
    steps: int = 5
    seed: int | None = None
    avoid_backtrack: bool = True
    repeat_penalty: float = 2.0


@dataclass(slots=True)
class DiffusionParams:
    """个性化 PageRank 扩散参数。

    属性:
        damping: 阻尼系数，即每轮沿边继续扩散的概率，取值须在 (0, 1) 内。
            默认 0.96；越小越贴近种子，越大越向全图铺开。该取值由
            705 个留出种子的检索评测确定（见 CHANGELOG 0.9.0）。
        tol: 收敛阈值，相邻两轮分数的一范数差小于该值即停止迭代。
            默认 1e-6，与阻尼 0.96 配套：更严的阈值（1e-8、1e-10）在实际
            图规模上更容易撞到迭代上限，却不会改变前 10 名的排序。
        max_iter: 最大迭代轮数，防止不收敛时死循环。
    """

    damping: float = 0.96
    tol: float = 1e-6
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

        边界语义与 ``RelatedResult.top`` 保持一致：
        ``k=0`` 返回空元组，``k<0`` 抛 ``ValueError``，超出可用数量时返回全部。
        """
        if k < 0:
            raise ValueError(f"k 必须为非负整数，收到 {k}")
        if k == 0:
            return ()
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

    参数取值来自离线评测，不是拍脑袋。

    v0.9.0 起 related() 用「扩散排名 + 一阶排名」的倒数排名融合排序，
    这两个参数只控制融合里的扩散那一半。详见 CHANGELOG 与 benchmark/RESULTS.md。

    属性:
        damping: 阻尼系数，即每轮沿边继续扩散的概率，须在 (0, 1) 内。
            默认 0.96——在 705 个留出种子上比 0.85 高 0.0090
            （95% 置信区间 +0.0064–+0.0116，115 胜 / 34 负）。
            再往上走（0.97–0.99）分数回落且迭代轮数暴涨，0.94–0.98 是平台区。
        tol: 收敛阈值，相邻两轮分数的一范数差小于该值即停止迭代。
            默认 1e-6：200 道题的加权 P@10 与 1e-8 逐题完全相同，耗时少
            36%，收敛率还高一点（80 个种子上 76 对 74）。放到 1e-10 反而
            会撞上迭代上限而不收敛，排序也没有更准。
    """

    damping: float = 0.96
    tol: float = 1e-6


@dataclass(frozen=True, slots=True)
class RelatedResult:
    """一次相关概念查询的结果。

    属性:
        seed: 查询的种子节点。
        seed_degree: 种子的连接度。度数极低（1–2）说明这个概念的语料证据本就
            稀薄，答案天然不可靠，调用方据此决定要不要给用户显示。
        scores: 节点到相关度分数的映射，已剔除种子，最大值为 1。
        ranking: 按 (分数降序, 名称升序) 排列的节点元组。
    """

    seed: str
    seed_degree: int
    scores: dict[str, float]
    ranking: tuple[str, ...]

    def top(self, k: int = 10) -> tuple[tuple[str, float], ...]:
        """取前 k 名，返回 (节点, 分数) 列表。

        边界语义与 ``DiffusionResult.top`` 保持一致：
        ``k=0`` 返回空元组，``k<0`` 抛 ``ValueError``，超出可用数量时返回全部。
        此前这里用切片实现，``k=-1`` 会静默返回「去掉最后一名」的结果。
        """
        if k < 0:
            raise ValueError(f"k 必须为非负整数，收到 {k}")
        if k == 0:
            return ()
        return tuple((n, self.scores[n]) for n in self.ranking[:k])


@dataclass(frozen=True, slots=True)
class EpisodeRecord:
    """一个可溯源的经验片段。

    concepts 是学习与证据索引使用的概念序列；text/source/offset 保留原文
    出处。source_kind 是来源分层，如 notes/chat/list/product/research；
    offset 是该片段在来源文本中的字符偏移，未知时为 None。
    """

    id: int
    concepts: tuple[str, ...]
    text: str | None = None
    source: str | None = None
    offset: int | None = None
    source_kind: str | None = None


@dataclass(frozen=True, slots=True)
class EvidenceParams:
    """证据层查询参数。

    weight 是证据二部图排名进入 related() RRF 的权重，0.3 来自
    2026-12-13 dev/test 消融。hopfield_weight 是多线索补全中
    Hopfield 排名的融合权重。hub_penalty 默认 0：实测压制枢纽词会
    显著降低共现真值 NDCG，因此只作显式可选的探索模式。
    """

    weight: float = 0.3
    hopfield_weight: float = 0.3
    hub_penalty: float = 0.0
    damping: float = 0.96
    tol: float = 1e-6


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    """一个带支撑片段的联想结果。"""

    concept: str
    score: float
    support: tuple[EpisodeRecord, ...] = ()


@dataclass(frozen=True, slots=True)
class EvidenceResult:
    """证据层查询结果；cues 为单线索或多线索。"""

    cues: tuple[str, ...]
    items: tuple[EvidenceItem, ...]
    ranking: tuple[str, ...]
    scores: dict[str, float]

    def top(self, k: int = 10) -> tuple[EvidenceItem, ...]:
        if k < 0:
            raise ValueError(f"k 必须为非负整数，收到 {k}")
        return self.items[:k]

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

    内部同时维护边表与双向邻接表，二者只经 add_node / add_edge 同步更新。
    对外的 nodes / edges / adjacency 都是只读视图：直接改它们既不会同步另一套
    结构，也不会递增 version，会让上层缓存（如 PPR 矩阵）继续返回过期结果。
    """

    __slots__ = (
        "_nodes", "_edges", "_adjacency", "_cooccurrence", "_version",
        "_nodes_view", "_edges_view", "_adjacency_view", "_adjacency_view_version",
        "__weakref__",
    )

    def __init__(self) -> None:
        self._nodes: set[str] = set()
        self._edges: dict[tuple[str, str], float] = {}
        self._adjacency: dict[str, dict[str, float]] = {}
        self._cooccurrence: dict[tuple[str, str], int] = {}
        # 每次结构变更递增。上层（如稀疏矩阵缓存）可据此判断缓存是否过期，
        # 避免每次查询都重建；__weakref__ 让缓存能在图被回收时自动释放。
        self._version: int = 0
        # 只读视图缓存。nodes 是快照，结构一变就要重建；edges 包的是同一个
        # dict 的活引用，增删键会自动反映，无需重建；adjacency 内层每个节点
        # 各包一层，重建代价随节点数线性增长，因此按版本号惰性重建。
        self._nodes_view: frozenset[str] | None = None
        self._edges_view: Mapping[tuple[str, str], float] | None = None
        self._adjacency_view: Mapping[str, Mapping[str, float]] | None = None
        self._adjacency_view_version: int = -1

    @property
    def version(self) -> int:
        """结构版本号，每次结构变更递增；只增不减，仅供缓存失效判断。"""
        return self._version

    @property
    def nodes(self) -> frozenset[str]:
        """全部节点（只读）。新增节点请用 add_node 或 add_edge。"""
        view = self._nodes_view
        if view is None:
            view = frozenset(self._nodes)
            self._nodes_view = view
        return view

    @property
    def edges(self) -> Mapping[tuple[str, str], float]:
        """规范化键 (min,max) 到权重的映射（只读）。"""
        view = self._edges_view
        if view is None:
            view = MappingProxyType(self._edges)
            self._edges_view = view
        return view

    @property
    def adjacency(self) -> Mapping[str, Mapping[str, float]]:
        """节点到「邻居 → 权重」的映射（只读，内层同样只读）。"""
        if self._adjacency_view is None or self._adjacency_view_version != self._version:
            self._adjacency_view = MappingProxyType({
                node: MappingProxyType(neighbors)
                for node, neighbors in self._adjacency.items()
            })
            self._adjacency_view_version = self._version
        return self._adjacency_view

    def _touch(self) -> None:
        """结构变更后统一收尾：递增版本号并让节点快照失效。"""
        self._version += 1
        self._nodes_view = None

    def add_node(self, node: str) -> None:
        """添加一个孤立节点（无边）。节点已存在时不做任何事。

        反序列化、测试与增量学习都需要在图里留一个暂未连边的节点，
        这条通路必须存在，否则调用方只能去改 nodes 属性，那会绕过版本号。
        """
        if node in self._nodes:
            return
        self._nodes.add(node)
        self._touch()

    def add_edge(self, a: str, b: str, weight: float, cooccurrence: int) -> None:
        """添加或更新一条无向边，并同步维护节点集与邻接表。

        重复添加同一条边时，后一次覆盖前一次的权重与共现次数。
        """
        key = _normalize_pair(a, b)
        self._nodes.add(a)
        self._nodes.add(b)
        self._edges[key] = weight
        self._cooccurrence[key] = cooccurrence
        self._adjacency.setdefault(a, {})[b] = weight
        self._adjacency.setdefault(b, {})[a] = weight
        self._touch()

    def neighbors(self, node: str) -> dict[str, float]:
        """返回节点的邻接字典副本；节点不存在时返回空字典。"""
        return dict(self._adjacency.get(node, {}))

    def has_node(self, node: str) -> bool:
        """判断节点是否在图中。"""
        return node in self._nodes

    def cooccurrence(self, a: str, b: str) -> int:
        """返回两端共同出现次数；边不存在时返回 0。"""
        return self._cooccurrence.get(_normalize_pair(a, b), 0)

    def weight(self, a: str, b: str) -> float | None:
        """返回无向边权重；边不存在时返回 None。"""
        return self._edges.get(_normalize_pair(a, b))

    def to_edges(self) -> list[Edge]:
        """把所有边转换为 Edge 列表，按 (source, target) 排序，便于稳定输出。"""
        result = [
            Edge(source=a, target=b, weight=w, cooccurrence=self._cooccurrence[(a, b)])
            for (a, b), w in self._edges.items()
        ]
        result.sort(key=lambda e: (e.source, e.target))
        return result
