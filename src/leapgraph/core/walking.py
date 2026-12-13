"""带温度、反回头与近期重复惩罚的邻居采样与随机游走。

基础采样分数（架构文档 4.3 节）：
    score(v|u) = w_uv / T - repeat_penalty * memory(v)
    P(v|u) = exp(score(v|u)) / Σ_{k∈N(u)} exp(score(k|u))

``memory(v)`` 是候选节点在当前路径中的衰减访问记忆：越近访问过，记忆越强；
同一节点访问多次会累加。默认还避免立即回到上一个节点，除非它是唯一邻居。
这样既能减少 A→B→A 与小三角内的反复打转，又不把闭环完全禁掉。

实现要点：
    - 用减去最大分数的方式做数值稳定化，防止 exp 溢出。
    - 随机源 rng 由外部注入，固定种子时输出可复现。
    - 每一步记录全部邻居的最终概率；被反回头规则排除的邻居概率为 0。
    - ``avoid_backtrack=False`` 且 ``repeat_penalty=0`` 时，恢复旧版纯温度采样。
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from leapgraph.model import Graph, LeapGraphError, WalkParams, WalkResult, WalkStep

# 近期访问记忆的衰减系数。相隔一步的访问保留 85%，相隔两步保留约 72%，
# 以此类推。它是算法内部常数，不开放调参，避免 WalkParams 堆积弱语义参数。
_REPEAT_MEMORY_DECAY = 0.85


class InvalidParameterError(ValueError, LeapGraphError):
    """温度、步数或重复惩罚等参数非法。"""


def _validate_temperature(temperature: float) -> None:
    if not math.isfinite(temperature) or temperature <= 0:
        raise InvalidParameterError("temperature 必须为正数")


def _validate_repeat_penalty(repeat_penalty: float) -> None:
    if not math.isfinite(repeat_penalty) or repeat_penalty < 0:
        raise InvalidParameterError("repeat_penalty 必须为非负数")


def _repeat_memory(history: Sequence[str]) -> dict[str, float]:
    """计算路径中每个节点的衰减访问记忆。

    ``history`` 的最后一个元素是当前节点，记为年龄 0；上一个节点年龄为 1，
    再往前依次增加。当前节点通常不在候选集合中，但保留它可正确处理自环。
    """
    memory: dict[str, float] = {}
    last_index = len(history) - 1
    for index, node in enumerate(history):
        age = last_index - index
        memory[node] = memory.get(node, 0.0) + _REPEAT_MEMORY_DECAY**age
    return memory


def _softmax_probabilities(
    neighbors: dict[str, float],
    temperature: float,
    *,
    history: Sequence[str] = (),
    avoid_backtrack: bool = True,
    repeat_penalty: float = 2.0,
) -> dict[str, float]:
    """把邻居权重转成采样概率，并应用反回头与近期重复惩罚。"""
    previous = history[-2] if len(history) >= 2 else None
    excluded = (
        previous
        if avoid_backtrack and previous is not None and len(neighbors) > 1
        else None
    )
    memory = _repeat_memory(history) if repeat_penalty else {}

    scores: dict[str, float] = {}
    for node, weight in neighbors.items():
        if node == excluded:
            continue
        scores[node] = weight / temperature - repeat_penalty * memory.get(node, 0.0)

    max_score = max(scores.values())
    unnormalized = {
        node: math.exp(score - max_score) for node, score in scores.items()
    }
    total = sum(unnormalized.values())

    # 保持邻居原有顺序，并把被排除者显式记为 0，便于解释每一步。
    return {
        node: (unnormalized[node] / total if node in unnormalized else 0.0)
        for node in neighbors
    }


def sample_next(
    graph: Graph,
    node: str,
    temperature: float,
    rng: random.Random,
    *,
    history: Sequence[str] = (),
    avoid_backtrack: bool = True,
    repeat_penalty: float = 2.0,
) -> str | None:
    """从节点的邻居中采出一个；无邻居时返回 None。

    参数:
        graph: 无向带权图。
        node: 当前节点。
        temperature: 正的温度值。
        rng: 外部注入的随机源。
        history: 到当前节点为止的路径，最后一个元素应为 ``node``。提供后，
            才能避免立即回头并惩罚近期重复访问；不提供时只做温度采样。
        avoid_backtrack: 是否避免立即回到上一个节点。
        repeat_penalty: 近期已访问节点的软惩罚强度，必须为非负数。

    异常:
        InvalidParameterError: temperature 非正，或 repeat_penalty 为负数。
    """
    _validate_temperature(temperature)
    _validate_repeat_penalty(repeat_penalty)

    neighbors = graph.neighbors(node)
    if not neighbors:
        return None

    effective_history = history if history else (node,)
    probs = _softmax_probabilities(
        neighbors,
        temperature,
        history=effective_history,
        avoid_backtrack=avoid_backtrack,
        repeat_penalty=repeat_penalty,
    )
    nodes = list(probs)
    weights = [probs[n] for n in nodes]
    return rng.choices(nodes, weights=weights, k=1)[0]


def random_walk(
    graph: Graph,
    start: str,
    params: WalkParams,
) -> WalkResult:
    """从起点出发执行带温度的随机游走，返回可解释结果。

    默认避免立即回头，并对近期访问过的节点施加衰减惩罚，以减少小范围
    反复打转。若要恢复旧版纯温度采样，设置
    ``WalkParams(avoid_backtrack=False, repeat_penalty=0)``。

    参数:
        graph: 无向带权图。
        start: 起点，必须存在于图中。
        params: 游走参数（温度、步数、种子、反回头与重复惩罚）。

    异常:
        InvalidParameterError: 温度非正、步数不是正整数，或重复惩罚为负数。
        KeyError: 起点不在图中。
    """
    _validate_temperature(params.temperature)
    _validate_repeat_penalty(params.repeat_penalty)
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
        probs = _softmax_probabilities(
            neighbors,
            params.temperature,
            history=path,
            avoid_backtrack=params.avoid_backtrack,
            repeat_penalty=params.repeat_penalty,
        )
        nodes = list(probs)
        weights = [probs[n] for n in nodes]
        chosen = rng.choices(nodes, weights=weights, k=1)[0]
        steps.append(WalkStep(source=current, candidates=probs, chosen=chosen))
        path.append(chosen)
        current = chosen

    return WalkResult(start=start, path=tuple(path), steps=tuple(steps))
