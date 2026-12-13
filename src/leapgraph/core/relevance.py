"""相关概念查询：扩散排名与一阶共现排名做倒数排名融合（RRF）。

为什么不是单纯的 PPR（v0.9.0 的定案）：
    v0.4.1 曾按种子度数在「一阶 NPMI 排序」和「PPR 扩散」之间切换，依据是
    10 个种子的小样本评测。动手时先把策略统一成纯 PPR，并用 448 个留出种子
    的全自动评测确认，整体上 PPR 确实优于一阶（0.425 对 0.357）。但把种子
    按度数切成四档细看，
    这个优势只存在于高度数档：

        度 1–4    融合 0.2731  纯 PPR 0.2731   打平
        度 5–8    融合 0.3823  纯 PPR 0.3815   打平
        度 9–15   融合 0.4274  纯 PPR 0.3742   +0.053
        度 16+    融合 0.6331  纯 PPR 0.5581   +0.075

    9–15 档上纯 PPR 反而输给一阶（0.374 对 0.398）。原因是这个度数的种子
    既有足够的一阶证据值得信任，又不足以让 PPR 的枢纽词偏置被摊薄。两个
    信号各有各的强项，不该二选一——但也**不该按度数选**，那等于把路由请回来。

公式（倒数排名融合，Reciprocal Rank Fusion）：
    对候选节点 n 同时算两个排名：
        rank_ppr(n)   PPR 分数降序的名次
        rank_npmi(n)  一阶边权（NPMI）降序的名次，非邻居不参与
    score = 1 / (C + rank_ppr) + W / (C + rank_npmi)

    C=60、W=0.2 取自参数网格搜索，并按种子名对半切成两份互斥数据交叉验证：
    A 半 +0.0402、B 半 +0.0393，方向与幅度一致，不是单侧过拟合。
    C 在 30–100、W 在 0.15–0.25 之间是平台区，取中间值。
    加性先验融合（ppr × (1+α·npmi)）也试过，最好只有 +0.0217，不如 RRF。

    为什么用排名而不是分数：PPR 分数跨越好几个数量级，NPMI 在 [−1,1] 内，
    直接相乘或相加都会被量级大的那一个吃掉。换成排名就把两者压到同一尺度，
    这也是 RRF 在信息检索里被广泛采用的原因。

能力边界：
    T2 场景（正例在图上是种子的非邻居，只能靠结构推断）融合略输纯 PPR
    ——一阶项给不出加分。44 个种子上的差距是 −0.0068，落在噪声内，
    且这类样本只占留出集的 10%，不足以抵消 T1/T3 上的 +0.040。

设计要点：
    * 只读图，不修改任何状态；
    * 不依赖随机数，同一输入永远同一输出；
    * 分数归一化到最大值为 1，且剔除种子自身。

曾试过但被评测否掉的方案，记在这里避免重复踩：
    * 分数除以 度数^0.5 / 度数^1.5 惩罚枢纽词：显著变差。
    * 对称归一化转移矩阵 D^-1/2·A·D^-1/2：显著变差（0.0283 对 0.0467）。
    * 把邻居 NPMI 作为先验乘进扩散分：最多 +0.0217，弱于 RRF。
    * 按种子度数分档路由（不同档用不同方法）：整体显著变差。
"""

from __future__ import annotations

from leapgraph.core.propagation import diffuse
from leapgraph.model import (
    DiffusionParams,
    Graph,
    LeapGraphError,
    RelatedParams,
    RelatedResult,
)

# RRF 的两个常量。C 是排名平滑项，抑制「第一名通吃」；W 是一阶信号的权重。
# 取值理由见模块说明，不开放调参——RelatedParams 只管扩散那一半。
RRF_OFFSET = 60
RRF_WEIGHT = 0.2


class RelatedParameterError(ValueError, LeapGraphError):
    """种子不在图内，或相关度参数取值非法。"""


def _diffusion_ranks(graph: Graph, seed: str, params: RelatedParams,
                     backend: str | None) -> dict[str, int]:
    """跑 PPR，返回「非种子节点 → 名次（从 1 起）」。"""
    result = diffuse(
        graph,
        seed,
        DiffusionParams(damping=params.damping, tol=params.tol),
        backend=backend,
    )
    ranks: dict[str, int] = {}
    for node in result.ranking:
        if node == seed:
            continue
        ranks[node] = len(ranks) + 1
    return ranks


def _first_order_ranks(graph: Graph, seed: str) -> dict[str, int]:
    """种子直连邻居按边权（NPMI）降序的名次，同权按名称升序。"""
    neighbors = graph.neighbors(seed)
    ordered = sorted(neighbors, key=lambda n: (-neighbors[n], n))
    return {node: i + 1 for i, node in enumerate(ordered)}


def related_nodes(
    graph: Graph,
    seed: str,
    params: RelatedParams | None = None,
    backend: str | None = None,
) -> RelatedResult:
    """查询与种子最相关的概念。

    参数:
        graph: 已学习好的图。
        seed: 种子节点，须存在于图中。
        params: 扩散参数，缺省使用默认值（阻尼 0.96、收敛阈值 1e-6）。
        backend: 扩散使用的计算后端，"python" / "scipy" / "auto"；
            None 时按环境变量与可用依赖自动选择（v0.5.0 新增）。

    返回:
        RelatedResult: 含种子度数、融合分数与排序。

    异常:
        RelatedParameterError: 种子不在图中，或阻尼、收敛阈值越界。
    """
    params = params or RelatedParams()

    if not 0.0 < params.damping < 1.0:
        raise RelatedParameterError("damping 须在 (0, 1) 内")
    if params.tol <= 0:
        raise RelatedParameterError("tol 须为正数")
    if not graph.has_node(seed):
        raise RelatedParameterError(f"种子 {seed!r} 不在图中")

    degree = len(graph.neighbors(seed))
    rank_ppr = _diffusion_ranks(graph, seed, params, backend)
    rank_npmi = _first_order_ranks(graph, seed)

    raw: dict[str, float] = {}
    for node, rank in rank_ppr.items():
        score = 1.0 / (RRF_OFFSET + rank)
        first = rank_npmi.get(node)
        if first is not None:
            score += RRF_WEIGHT / (RRF_OFFSET + first)
        raw[node] = score

    if not raw:
        return RelatedResult(
            seed=seed, seed_degree=degree, scores={}, ranking=(),
        )

    top = max(raw.values())
    scores = {node: value / top for node, value in raw.items()}
    ranking = tuple(sorted(scores, key=lambda n: (-scores[n], n)))
    return RelatedResult(
        seed=seed, seed_degree=degree, scores=scores, ranking=ranking,
    )
