"""应用层门面：LeapGraph 类。

只负责调用顺序与数据传递，不含算法实现，保证 CLI、Python API 共享同一套逻辑。
"""

from __future__ import annotations

from pathlib import Path

from leapgraph.core.cycles import find_cycles
from leapgraph.core.learning import learn_weights
from leapgraph.core.propagation import diffuse
from leapgraph.core.relevance import related_nodes
from leapgraph.core.walking import random_walk
from leapgraph.io.corpus import load_episodes
from leapgraph.io.serialize import load_graph, save_graph
from leapgraph.model import (
    DiffusionParams,
    DiffusionResult,
    Graph,
    LeapGraphError,
    LearningParams,
    RelatedParams,
    RelatedResult,
    WalkParams,
    WalkResult,
)


class UnknownNodeError(ValueError, LeapGraphError):
    """起点不在图中。"""


class LeapGraph:
    """联想图门面：加载、学习、跳跃、闭环、保存的统一入口。"""

    def __init__(self, graph: Graph, params: LearningParams) -> None:
        self.graph = graph
        self.params = params

    @classmethod
    def from_episodes(
        cls, episodes: list[list[str]], params: LearningParams | None = None
    ) -> LeapGraph:
        """从经验片段学习出图。"""
        if params is None:
            params = LearningParams()
        graph = learn_weights(episodes, params)
        return cls(graph, params)

    @classmethod
    def from_file(
        cls, path: str | Path, params: LearningParams | None = None
    ) -> LeapGraph:
        """从经验数据文件加载并学习。"""
        episodes = load_episodes(path)
        return cls.from_episodes(episodes, params)

    def walk(self, start: str, params: WalkParams | None = None) -> WalkResult:
        """从起点执行带温度的随机游走。"""
        if params is None:
            params = WalkParams()
        if not self.graph.has_node(start):
            available = ", ".join(sorted(self.graph.nodes)) or "（空）"
            raise UnknownNodeError(f"起点 {start!r} 不在图中；可用起点: {available}")
        return random_walk(self.graph, start, params)

    def cycles(self, max_length: int = 6) -> list[tuple[str, ...]]:
        """枚举图中的简单环。"""
        return find_cycles(self.graph, max_length)

    def diffuse(
        self,
        seeds: str | list[str],
        params: DiffusionParams | None = None,
        backend: str | None = None,
    ) -> DiffusionResult:
        """从种子出发做个性化 PageRank，返回全图相关度排序。

        与 walk() 的区别：walk() 给出一条可解释的随机路径（采样语义），
        diffuse() 给出全图每个节点的相关度分数与稳定排序（打分语义）。
        要做"最相关的 10 个概念"，用 diffuse()。

        backend 取 "python" / "scipy" / "auto"（v0.5.0 新增）：None 时按环境
        变量与可用依赖自动选择，结果中的 ``backend`` 字段会告知实际走了哪条。
        """
        if params is None:
            params = DiffusionParams()
        return diffuse(self.graph, seeds, params, backend)

    def related(
        self,
        seed: str,
        params: RelatedParams | None = None,
        backend: str | None = None,
    ) -> RelatedResult:
        """查询与某个概念最相关的概念，自动选择排序策略。

        这是面向使用者的默认入口，取代了"自己判断该用 walk 还是 diffuse"。
        种子连接度高时用一阶 NPMI 排序，孤立时用带度数惩罚的扩散补全，
        具体走了哪条路由见返回值的 ``method`` 字段。

        walk() 给路径，diffuse() 给纯扩散排序，related() 给经过评测验证的
        最佳排序——三者语义不同，不做互相替代。
        """
        if not self.graph.has_node(seed):
            available = ", ".join(sorted(self.graph.nodes)) or "（空）"
            raise UnknownNodeError(f"起点 {seed!r} 不在图中；可用起点: {available}")
        return related_nodes(self.graph, seed, params, backend)

    def save(self, path: str | Path) -> None:
        """保存图与学习参数。"""
        save_graph(self.graph, self.params, path)

    @classmethod
    def load(cls, path: str | Path) -> LeapGraph:
        """从文件加载图与学习参数。"""
        graph, params = load_graph(path)
        return cls(graph, params)
