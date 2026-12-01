"""关联权重学习：从经验数据统计共现，计算 PPMI 权重生成无向图。

本模块只依赖数据层 model.py，不接触文件与命令行。权重完全由输入数据决定，
代码中不含任何写死的"某概念与某概念相关"规则。

算法依据架构文档 4.2 节：
    P(a,b) = cooc(a,b) / N_episodes
    P(a)   = count(a) / N_total
    PMI(a,b) = log( P(a,b) / (P(a) * P(b)) )
    负值截断为 0（PPMI），权重为 0 的边丢弃。
"""

from __future__ import annotations

import math
from collections import Counter

from leapgraph.model import Graph, LearningParams


def learn_weights(
    episodes: list[list[str]],
    params: LearningParams,
) -> Graph:
    """从经验片段学习概念间的关联权重，返回无向带权图。

    参数:
        episodes: 经验片段列表，每个片段是概念标签列表。
        params: 学习参数（是否平滑、权重下限）。

    返回:
        Graph: 每条边带权重与共现次数；无共现的概念对不产生边。

    说明:
        加一平滑开启时，共现计数与边缘计数均加 1，避免零概率与除零。
        得到的 PMI 为负时截断为 0（PPMI）；权重低于 min_weight 的边丢弃。
    """
    # 步骤 1-2：统计边缘计数与共现计数
    concept_count: Counter[str] = Counter()
    cooc_count: Counter[tuple[str, str]] = Counter()
    n_episodes = 0

    for episode in episodes:
        # 同一片段内去重，避免重复标签夸大共现
        labels = list(dict.fromkeys(episode))
        if not labels:
            continue
        n_episodes += 1
        concept_count.update(labels)
        # 无序对，按字典序规范化
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                a, b = labels[i], labels[j]
                if a > b:
                    a, b = b, a
                cooc_count[(a, b)] += 1

    n_total = sum(concept_count.values())
    graph = Graph()

    if n_episodes == 0 or n_total == 0:
        return graph

    # 预计算边缘概率，平滑时分子加 1
    smooth = 1.0 if params.smoothing else 0.0
    vocab = len(concept_count)
    # 平滑分母：总出现次数 + 词表大小（拉普拉斯平滑）
    p_a = {
        c: (cnt + smooth) / (n_total + smooth * vocab)
        for c, cnt in concept_count.items()
    }

    for (a, b), cooc in cooc_count.items():
        # 联合概率：共现次数 / 片段数；平滑时分子加 1
        smooth_joint = smooth
        p_ab = (cooc + smooth_joint) / (n_episodes + smooth_joint)
        denom = p_a[a] * p_a[b]
        if denom <= 0:
            continue
        pmi = math.log(p_ab / denom)
        # 负 PMI 截断为 0
        weight = max(0.0, pmi)
        if not math.isfinite(weight) or weight <= params.min_weight:
            continue
        graph.add_edge(a, b, weight, cooc)

    return graph
