"""relevance.py 单元测试：路由分支、排序语义、确定性、参数校验。

路由规则来自离线评测：
    度 ≥ 阈值 → 一阶 NPMI 排序（method="neighbors"）
    度 <  阈值 → PPR 扩散，分数除以 度数^hub_penalty（method="diffusion"）
"""

import pytest

from leapgraph.core.relevance import RelatedParameterError, related_nodes
from leapgraph.model import Graph, RelatedParams


def dense_graph() -> Graph:
    """月色连三个邻居，度数 3：低于默认阈值 4，应走扩散。"""
    g = Graph()
    g.add_edge("月色", "思念", 5.0, 10)
    g.add_edge("月色", "中秋", 1.0, 2)
    g.add_edge("月色", "烧烤", 1.0, 2)
    return g


def hub_graph() -> Graph:
    """月色有四个邻居，度数 4：达到默认阈值，应走一阶。"""
    g = Graph()
    for i, (node, w) in enumerate([("思念", 5.0), ("中秋", 3.0), ("烧烤", 1.0), ("月饼", 2.0)]):
        g.add_edge("月色", node, w, i + 1)
    return g


class TestRouting:
    def test_high_degree_uses_neighbors(self):
        result = related_nodes(hub_graph(), "月色")
        assert result.method == "neighbors"
        assert result.seed_degree == 4

    def test_low_degree_uses_diffusion(self):
        result = related_nodes(dense_graph(), "月色")
        assert result.method == "diffusion"
        assert result.seed_degree == 3

    def test_threshold_is_configurable(self):
        # 阈值降到 3，度数 3 的种子改走一阶
        result = related_nodes(dense_graph(), "月色", RelatedParams(degree_threshold=3))
        assert result.method == "neighbors"

    def test_threshold_zero_always_neighbors(self):
        result = related_nodes(dense_graph(), "月色", RelatedParams(degree_threshold=0))
        assert result.method == "neighbors"


class TestRanking:
    def test_neighbors_sorted_by_weight_desc(self):
        result = related_nodes(hub_graph(), "月色")
        weights = [result.scores[n] for n in result.ranking]
        assert weights == sorted(weights, reverse=True)
        assert result.ranking[0] == "思念"

    def test_ties_broken_by_name(self):
        g = Graph()
        for node in ("丙", "甲", "乙"):
            g.add_edge("种子", node, 1.0, 1)
        g.add_edge("种子", "丁", 1.0, 1)
        g.add_edge("种子", "戊", 1.0, 1)  # 度数 5，走一阶
        result = related_nodes(g, "种子")
        # 同权重时按名称升序，中文按码位比较
        assert list(result.ranking) == sorted(["丙", "甲", "乙", "丁", "戊"])

    def test_diffusion_excludes_seed(self):
        result = related_nodes(dense_graph(), "月色")
        assert "月色" not in result.scores
        assert "月色" not in result.ranking

    def test_top_returns_k_items(self):
        result = related_nodes(dense_graph(), "月色")
        assert len(result.top(2)) == 2
        assert len(result.top(100)) == len(result.ranking)

    def test_deterministic(self):
        a = related_nodes(dense_graph(), "月色")
        b = related_nodes(dense_graph(), "月色")
        assert a.ranking == b.ranking
        assert a.scores == b.scores


class TestValidation:
    def test_unknown_seed_raises(self):
        with pytest.raises(RelatedParameterError, match="不在图中"):
            related_nodes(dense_graph(), "不存在")

    def test_negative_threshold_raises(self):
        with pytest.raises(RelatedParameterError, match="degree_threshold"):
            related_nodes(dense_graph(), "月色", RelatedParams(degree_threshold=-1))

    def test_negative_penalty_raises(self):
        with pytest.raises(RelatedParameterError, match="hub_penalty"):
            related_nodes(dense_graph(), "月色", RelatedParams(hub_penalty=-0.1))

    @pytest.mark.parametrize("damping", [0.0, 1.0, -0.5, 1.5])
    def test_damping_out_of_range_raises(self, damping):
        with pytest.raises(RelatedParameterError, match="damping"):
            related_nodes(dense_graph(), "月色", RelatedParams(damping=damping))


class TestServiceIntegration:
    def test_leapgraph_related(self):
        from leapgraph import LeapGraph, LearningParams

        lg = LeapGraph(hub_graph(), LearningParams())
        result = lg.related("月色")
        assert result.seed == "月色"
        assert result.ranking[0] == "思念"

    def test_leapgraph_related_unknown_seed(self):
        from leapgraph import LeapGraph, LearningParams, UnknownNodeError

        lg = LeapGraph(hub_graph(), LearningParams())
        with pytest.raises(UnknownNodeError):
            lg.related("不存在")
