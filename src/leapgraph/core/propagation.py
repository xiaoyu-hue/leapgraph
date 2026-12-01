"""个性化 PageRank 扩散：一次算出全图相关度排序。

为什么需要它（v0.4 变更）：
    带温度的随机游走只产出"一条路径"，路径长度有限、会在局部打转，
    且温度参数对结果的影响不稳定。要回答"跟 X 最相关的是什么"，
    系统必须给出全图排序，而不是一次采样的脚印。

算法：
    设 s 为种子分布（单种子时 s(seed)=1，其余 0），P 为按行归一化的转移矩阵，
    d 为阻尼系数，则稳态分数满足
        π = (1 - d) · s + d · Pᵀ π
    用幂迭代求解，直至相邻两轮的一范数差小于 tol。
    悬挂节点（无出边）的质量按 s 重新分配，保证分数总和恒为 1。

设计要点：
    - 每轮遍历一次边表，复杂度 O(E)，稀疏实现，不构造稠密矩阵。
    - 结果按 (分数降序, 名称升序) 排序，同分也稳定，保证可复现。
    - 不依赖随机数，同一输入永远同一输出；与 walking 的采样语义区分开。
"""

from __future__ import annotations

from collections.abc import Iterable

from leapgraph.model import (
    DiffusionParams,
    DiffusionResult,
    Graph,
    LeapGraphError,
)


class DiffusionParameterError(ValueError, LeapGraphError):
    """阻尼系数、种子或迭代参数非法。"""


def _build_seed_distribution(
    graph: Graph, seeds: Iterable[str]
) -> dict[str, float]:
    """把种子列表转成归一化的种子分布，并校验其存在性。"""
    unique: list[str] = []
    seen: set[str] = set()
    for node in seeds:
        if node not in seen:
            seen.add(node)
            unique.append(node)
    if not unique:
        raise DiffusionParameterError("seeds 不能为空")
    missing = [n for n in unique if not graph.has_node(n)]
    if missing:
        available = "、".join(sorted(graph.nodes)[:10]) or "（空）"
        raise DiffusionParameterError(
            f"种子不在图中: {'、'.join(missing)}；可用节点示例: {available}"
        )
    share = 1.0 / len(unique)
    return {node: share for node in unique}


def _transition(graph: Graph) -> dict[str, dict[str, float]]:
    """按行归一化邻接权重，得到转移概率表；零权重邻居被剔除。"""
    transition: dict[str, dict[str, float]] = {}
    for node in graph.nodes:
        neighbors = graph.neighbors(node)
        total = sum(w for w in neighbors.values() if w > 0.0)
        if total <= 0.0:
            continue
        transition[node] = {
            nbr: w / total for nbr, w in neighbors.items() if w > 0.0
        }
    return transition


def diffuse(
    graph: Graph,
    seeds: str | Iterable[str],
    params: DiffusionParams | None = None,
) -> DiffusionResult:
    """从种子节点出发做个性化 PageRank，返回全图相关度排序。

    参数:
        graph: 无向带权图。
        seeds: 单个种子节点名，或种子节点名序列。
        params: 扩散参数（阻尼、收敛阈值、最大轮数）。

    返回:
        DiffusionResult: 分数、排序、迭代轮数与是否收敛。

    异常:
        DiffusionParameterError: seeds 为空、种子不在图中，或参数越界。

    说明:
        悬空概率质量（无出边节点的分数）按种子分布回流，而非均匀回流全图，
        这使"孤岛节点"不会稀释种子附近的关联强度。
    """
    if params is None:
        params = DiffusionParams()
    if not 0.0 < params.damping < 1.0:
        raise DiffusionParameterError("damping 必须在 (0, 1) 开区间内")
    if params.max_iter < 1:
        raise DiffusionParameterError("max_iter 必须为正整数")
    if params.tol <= 0.0:
        raise DiffusionParameterError("tol 必须为正数")

    if isinstance(seeds, str):
        seed_names = [seeds]
    else:
        seed_names = list(seeds)

    seed_dist = _build_seed_distribution(graph, seed_names)
    nodes = sorted(graph.nodes)
    transition = _transition(graph)

    # 初始分布即种子分布；随后按 π = (1-d)·s + d·Pᵀπ 迭代
    pi: dict[str, float] = {node: seed_dist.get(node, 0.0) for node in nodes}
    restart = 1.0 - params.damping
    iterations = 0
    converged = False

    for _ in range(params.max_iter):
        iterations += 1
        new_pi = {node: restart * seed_dist.get(node, 0.0) for node in nodes}
        dangling_mass = 0.0

        for node, mass in pi.items():
            if mass <= 0.0:
                continue
            row = transition.get(node)
            if not row:
                dangling_mass += mass
                continue
            spread = params.damping * mass
            for nbr, prob in row.items():
                new_pi[nbr] += spread * prob

        # 悬挂质量按种子分布回流，维持总质量为 1
        if dangling_mass > 0.0:
            back = params.damping * dangling_mass
            for node, share in seed_dist.items():
                new_pi[node] += back * share

        delta = sum(abs(new_pi[n] - pi[n]) for n in nodes)
        pi = new_pi
        if delta < params.tol:
            converged = True
            break

    # 数值误差下总质量可能偏离 1，做一次归一化后再排序
    total = sum(pi.values())
    if total > 0.0:
        pi = {node: value / total for node, value in pi.items()}

    ranking = tuple(sorted(pi, key=lambda n: (-pi[n], n)))
    return DiffusionResult(
        seeds=tuple(seed_names),
        scores=pi,
        ranking=ranking,
        iterations=iterations,
        converged=converged,
    )
