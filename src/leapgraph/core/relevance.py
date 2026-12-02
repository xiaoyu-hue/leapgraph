"""相关概念查询：按种子度数在「一阶排序」和「扩散补全」之间路由。

为什么需要它（v0.4.1 变更）：
    v0.4.0 提供了 diffuse()，但离线评测发现它不是万能的。在干净语料上，
    一阶邻居的 NPMI 排序 P@10=0.190，PPR 只有 0.170；而在度数 ≤3 的孤立
    种子上，一阶只能拿到 0.033，PPR 除以度数平方根后能到 0.167。

    差别的原因是：图干净时，一阶邻居本身就是最相关的答案，把影响力扩散到
    全图只会让「人」「大」「见」这类高连接度词占满前排；而种子孤立时只有
    一两个邻居，一阶排序等于没有排序，必须靠多跳补全。

    所以对外只暴露一个 related()，由种子度数自动决定策略：
        度 ≥ degree_threshold  →  一阶 NPMI 排序
        度 <  degree_threshold  →  PPR 扩散，分数除以 度数^hub_penalty

    实测整体 P@10 从 0.190 提到 0.230，MRR 从 0.574 提到 0.677。

设计要点：
    * 两种策略都只读图，不修改任何状态；
    * 排序键统一为 (分数降序, 名称升序)，同分也稳定，保证可复现；
    * 一阶策略只返回邻居，扩散策略返回全图——这一点在 method 字段中显式标出，
      调用方不必猜。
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


class RelatedParameterError(ValueError, LeapGraphError):
    """种子不在图内，或路由参数取值非法。"""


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
        params: 路由参数，缺省使用默认值。
        backend: 扩散分支使用的计算后端，"python" / "scipy" / "auto"；
            None 时按环境变量与可用依赖自动选择（v0.5.0 新增）。

    返回:
        RelatedResult: 含策略名、种子度数、分数与排序。

    异常:
        RelatedParameterError: 种子不在图中，或阈值、阻尼、惩罚系数越界。
    """
    params = params or RelatedParams()

    if params.degree_threshold < 0:
        raise RelatedParameterError("degree_threshold 不能为负")
    if params.hub_penalty < 0:
        raise RelatedParameterError("hub_penalty 不能为负")
    if not 0.0 < params.damping < 1.0:
        raise RelatedParameterError("damping 须在 (0, 1) 内")
    if not graph.has_node(seed):
        raise RelatedParameterError(f"种子 {seed!r} 不在图中")

    degree = len(graph.neighbors(seed))

    if degree >= params.degree_threshold:
        scores = dict(graph.neighbors(seed))
        ranking = tuple(sorted(scores, key=lambda n: (-scores[n], n)))
        return RelatedResult(
            seed=seed,
            method="neighbors",
            seed_degree=degree,
            scores=scores,
            ranking=ranking,
        )

    result = diffuse(
        graph, seed, DiffusionParams(damping=params.damping), backend=backend
    )
    scores = {}
    for node, score in result.scores.items():
        if node == seed:
            continue
        node_degree = len(graph.neighbors(node)) or 1
        scores[node] = score / (node_degree ** params.hub_penalty)
    ranking = tuple(sorted(scores, key=lambda n: (-scores[n], n)))
    return RelatedResult(
        seed=seed,
        method="diffusion",
        seed_degree=degree,
        scores=scores,
        ranking=ranking,
    )
