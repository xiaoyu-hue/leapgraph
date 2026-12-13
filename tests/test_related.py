"""relevance.py 单元测试：排序语义、归一化、确定性、参数校验。

v0.9.0 起 related_nodes 只有一条路径：从种子跑 PPR，归一化、剔种子、排序。
原本的「按度数路由」测试组随之删除——那套规则已被 705 题评测推翻。
"""

import pytest

from leapgraph.core.relevance import RelatedParameterError, related_nodes
from leapgraph.model import Graph, RelatedParams


def dense_graph() -> Graph:
    """月色连三个邻居：思念最强，中秋、烧烤较弱。"""
    g = Graph()
    g.add_edge("月色", "思念", 5.0, 10)
    g.add_edge("月色", "中秋", 1.0, 2)
    g.add_edge("月色", "烧烤", 1.0, 2)
    return g


def hub_graph() -> Graph:
    """月色连四个邻居，度数 4。"""
    g = Graph()
    for i, (node, w) in enumerate([("思念", 5.0), ("中秋", 3.0), ("烧烤", 1.0), ("月饼", 2.0)]):
        g.add_edge("月色", node, w, i + 1)
    return g


def path_graph() -> Graph:
    """一条链 甲—乙—丙—丁，丙是种子：甲要靠两跳才够得着。"""
    g = Graph()
    g.add_edge("甲", "乙", 1.0, 1)
    g.add_edge("乙", "丙", 1.0, 1)
    g.add_edge("丙", "丁", 1.0, 1)
    return g


class TestSinglePath:
    def test_seed_degree_reported(self):
        assert related_nodes(hub_graph(), "月色").seed_degree == 4
        assert related_nodes(dense_graph(), "月色").seed_degree == 3

    def test_island_seed_still_works(self):
        """度数 1 的种子也要给出结果，不再有单独的分支去处理它。"""
        g = Graph()
        g.add_edge("独苗", "月色", 1.0, 1)
        result = related_nodes(g, "独苗")
        assert result.seed_degree == 1
        assert result.ranking[0] == "月色"

    def test_reaches_beyond_one_hop(self):
        """链式图上两跳外的节点必须出现在结果里——这是一阶排序做不到的。"""
        result = related_nodes(path_graph(), "丙")
        assert "甲" in result.ranking
        assert result.ranking.index("乙") < result.ranking.index("甲")


class TestRanking:
    def test_scores_sorted_desc(self):
        result = related_nodes(hub_graph(), "月色")
        values = [result.scores[n] for n in result.ranking]
        assert values == sorted(values, reverse=True)

    def test_stronger_neighbor_ranks_higher(self):
        result = related_nodes(hub_graph(), "月色")
        assert result.ranking[0] == "思念"

    def test_ties_broken_by_name(self):
        g = Graph()
        for node in ("丙", "甲", "乙", "丁", "戊"):
            g.add_edge("种子", node, 1.0, 1)
        result = related_nodes(g, "种子")
        assert list(result.ranking) == sorted(["丙", "甲", "乙", "丁", "戊"])

    def test_seed_excluded(self):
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


class TestNormalization:
    def test_top_score_is_one(self):
        """第一名归一化为 1，调用方不必关心 PPR 的绝对量级。"""
        result = related_nodes(hub_graph(), "月色")
        assert result.top(1)[0][1] == pytest.approx(1.0)

    def test_scores_within_unit_interval(self):
        result = related_nodes(dense_graph(), "月色")
        assert all(0.0 <= v <= 1.0 for v in result.scores.values())


class TestValidation:
    def test_unknown_seed_raises(self):
        with pytest.raises(RelatedParameterError, match="不在图中"):
            related_nodes(dense_graph(), "不存在")

    @pytest.mark.parametrize("damping", [0.0, 1.0, -0.5, 1.5])
    def test_damping_out_of_range_raises(self, damping):
        with pytest.raises(RelatedParameterError, match="damping"):
            related_nodes(dense_graph(), "月色", RelatedParams(damping=damping))

    @pytest.mark.parametrize("tol", [0.0, -1e-7])
    def test_tol_must_be_positive(self, tol):
        with pytest.raises(RelatedParameterError, match="tol"):
            related_nodes(dense_graph(), "月色", RelatedParams(tol=tol))

    def test_default_damping_is_tuned_value(self):
        """默认阻尼是评测调出来的 0.96，不是随口写的。"""
        assert RelatedParams().damping == pytest.approx(0.96)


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
