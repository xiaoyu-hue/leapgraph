"""带温度的邻居采样与随机游走。

采样公式（架构文档 4.3 节）：
    P(v|u) = exp(w_uv / T) / Σ_{k∈N(u)} exp(w_uk / T)
    T → 0 趋于确定（走向最高权重邻居），T → ∞ 趋于均匀（随机跳跃）。

实现要点：
    - 用减去最大权重的方式做数值稳定化，防止 exp 溢出。
    - 随机源 rng 由外部注入，固定种子时输出可复现。
    - 每一步记录候选概率与实际选择，支撑可解释输出。
"""

from __future__ import annotations

import math
import random

from leapgraph.model import Graph, LeapGraphError, WalkParams, WalkResult, WalkStep


class InvalidParameterError(ValueError, LeapGraphError):
    """温度或步数等参数非法。"""


def _softmax_probabilities(
    neighbors: dict[str, float],
    temperature: float,
) -> dict[str, float]:
    """按温度把邻居权重转成采样概率，内部做数值稳定化。"""
    max_w = max(neighbors.values())
    scores = {node: math.exp((w - max_w) / temperature) for node, w in neighbors.items()}
    total = sum(scores.values())
    return {node: score / total for node, score in scores.items()}


def sample_next(
    graph: Graph,
    node: str,
    temperature: float,
    rng: random.Random,
) -> str | None:
    """按温度从节点的邻居中采出一个；无邻居时返回 None。

    参数:
        graph: 无向带权图。
        node: 当前节点。
        temperature: 正的温度值。
        rng: 外部注入的随机源。

    异常:
        InvalidParameterError: temperature <= 0。
    """
    if temperature <= 0:
        raise InvalidParameterError("temperature 必须为正数")

    neighbors = graph.neighbors(node)
    if not neighbors:
        return None

    probs = _softmax_probabilities(neighbors, temperature)
    nodes = list(probs)
    weights = [probs[n] for n in nodes]
    return rng.choices(nodes, weights=weights, k=1)[0]


def random_walk(
    graph: Graph,
    start: str,
    params: WalkParams,
) -> WalkResult:
    """从起点出发执行带温度的随机游走，返回可解释结果。

    参数:
        graph: 无向带权图。
        start: 起点，必须存在于图中。
        params: 游走参数（温度、步数、种子）。

    异常:
        InvalidParameterError: 温度 <= 0 或步数不是正整数。
        KeyError: 起点不在图中。
    """
    if params.temperature <= 0:
        raise InvalidParameterError("temperature 必须为正数")
    if params.steps < 1:
        raise InvalidParameterError("steps 必须为正整数")
    if not graph.has_node(start):
        raise KeyError(f"起点 {start!r} 不在图中")

    rng = random.Random(params.seed)
    path = [start]
    steps: list[WalkStep] = []
    current = start

    for _ in range(params.steps):
        neighbors = graph.neighbors(current)
        if not neighbors:
            break
        probs = _softmax_probabilities(neighbors, params.temperature)
        nodes = list(probs)
        weights = [probs[n] for n in nodes]
        chosen = rng.choices(nodes, weights=weights, k=1)[0]
        steps.append(WalkStep(source=current, candidates=probs, chosen=chosen))
        path.append(chosen)
        current = chosen

    return WalkResult(start=start, path=tuple(path), steps=tuple(steps))
