"""关联权重学习：从经验片段统计共现，计算 NPMI 权重生成无向图。

本模块只依赖数据层 model.py，不接触文件与命令行。权重完全由输入数据决定，
代码中不含任何写死的"某概念与某概念相关"规则。

算法依据：
    设 N 为经验片段数，cnt(a) 为含 a 的片段数，cooc(a,b) 为 a、b 同框的片段数。
    P(a)   = (cnt(a) + s) / (N + s)
    P(a,b) = (cooc(a,b) + s) / (N + s)
    PMI(a,b)  = log( P(a,b) / (P(a) * P(b)) )
    NPMI(a,b) = PMI(a,b) / ( -log P(a,b) )
    NPMI 把权重压到 [-1, 1]，负值截断为 0；cooc 低于 min_cooccurrence 的概念对不建边。

v0.2 变更（修复 PPMI 稀有词虚高缺陷）：
    - v0.1 用 PPMI 且边缘概率按标签总数归一、联合概率按片段数归一，
      两个概率空间不一致，导致只同框一次的冷门对反而权重最高。
    - v0.2 改用 NPMI，边缘与联合概率统一按片段数归一，并加共现次数下限，
      使权重与共现强度正相关。经真实诗词数据验证（见 07-真实数据验证报告）。
"""

from __future__ import annotations

import math
from collections import Counter

from leapgraph.model import Graph, LearningParams


def learn_weights(
    episodes: list[list[str]],
    params: LearningParams,
    episode_weights: list[float] | None = None,
) -> Graph:
    """从经验片段学习概念间的关联权重，返回无向带权图。

    参数:
        episodes: 经验片段列表，每个片段是概念标签列表。
        params: 学习参数（平滑、权重下限、共现次数下限）。

    返回:
        Graph: 每条边带权重与共现次数；无共现或共现不足的概念对不产生边。

    说明:
        min_cooccurrence 在统计阶段生效：同框次数低于该值的概念对直接跳过，
        不参与后续计算。加一平滑作用于概率估计，避免零概率。
        NPMI 归一化分母为 -log P(a,b)；当 P(a,b)=1 该值趋零，退化为使用 PMI。
    """
    # 步骤 1-2：统计边缘计数与共现计数
    if episode_weights is not None and len(episode_weights) != len(episodes):
        raise ValueError("episode_weights 长度必须与 episodes 一致")
    if episode_weights is not None and any(
        not math.isfinite(weight) or weight <= 0 for weight in episode_weights
    ):
        raise ValueError("episode_weights 必须全部为正数")
    concept_count: Counter[str] = Counter()
    weighted_concept_count: dict[str, float] = {}
    cooc_count: Counter[tuple[str, str]] = Counter()
    weighted_cooc_count: dict[tuple[str, str], float] = {}
    n_episodes = 0
    total_weight = 0.0

    for index, episode in enumerate(episodes):
        # 同一片段内去重，避免重复标签夸大共现
        labels = list(dict.fromkeys(episode))
        if not labels:
            continue
        n_episodes += 1
        weight = episode_weights[index] if episode_weights is not None else 1.0
        total_weight += weight
        concept_count.update(labels)
        for label in labels:
            weighted_concept_count[label] = weighted_concept_count.get(label, 0.0) + weight
        # 无序对，按字典序规范化
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                a, b = labels[i], labels[j]
                if a > b:
                    a, b = b, a
                cooc_count[(a, b)] += 1
                weighted_cooc_count[(a, b)] = weighted_cooc_count.get((a, b), 0.0) + weight

    if params.min_cooccurrence < 1:
        raise ValueError("min_cooccurrence 至少为 1")
    if (
        params.max_neighbors_per_node is not None
        and params.max_neighbors_per_node < 1
    ):
        raise ValueError("max_neighbors_per_node 至少为 1，或设为 None 不限制")

    graph = Graph()
    if n_episodes == 0:
        return graph

    smooth = 1.0 if params.smoothing else 0.0
    denom = total_weight + smooth

    # 边缘概率：按片段数归一（与联合概率同一空间）
    p_a = {c: (cnt + smooth) / denom for c, cnt in weighted_concept_count.items()}

    candidates: list[tuple[str, str, float, int]] = []
    for (a, b), cooc in cooc_count.items():
        if cooc < params.min_cooccurrence:
            continue
        p_ab = (weighted_cooc_count[(a, b)] + smooth) / denom
        joint = p_a[a] * p_a[b]
        if joint <= 0:
            continue
        pmi = math.log(p_ab / joint)
        neg_log = -math.log(p_ab)
        # P(a,b)=1 表示两概念在所有片段中完全绑定（此时 p_a=p_b=1，PMI=0），
        # 是最强关联：NPMI 分母趋零，直接给上界 1.0，而非误判为 0 丢弃。
        weight = 1.0 if neg_log <= 1e-12 else max(0.0, pmi / neg_log)
        # 浮点误差可能使 NPMI 略超 1（如 1.0000000000000009），clamp 到理论值域
        weight = min(1.0, weight)
        if not math.isfinite(weight) or weight <= params.min_weight:
            continue
        candidates.append((a, b, weight, cooc))

    if params.max_neighbors_per_node is not None:
        by_node: dict[str, list[tuple[str, str, float, int]]] = {}
        for candidate in candidates:
            a, b, _weight, _cooc = candidate
            by_node.setdefault(a, []).append(candidate)
            by_node.setdefault(b, []).append(candidate)
        keep: set[tuple[str, str]] = set()
        for node, node_candidates in by_node.items():
            ranked = sorted(
                node_candidates,
                key=lambda item: (
                    -item[2],
                    -item[3],
                    item[1] if item[0] == node else item[0],
                ),
            )
            for a, b, _weight, _cooc in ranked[: params.max_neighbors_per_node]:
                keep.add((a, b))
        candidates = [item for item in candidates if (item[0], item[1]) in keep]

    for a, b, weight, cooc in sorted(candidates):
        graph.add_edge(a, b, weight, cooc)

    return graph
