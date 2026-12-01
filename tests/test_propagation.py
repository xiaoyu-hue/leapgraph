"""propagation.py 单元测试：收敛、归一、确定性、排序语义与参数校验。"""

import pytest

from leapgraph.core.propagation import DiffusionParameterError, diffuse
from leapgraph.model import DiffusionParams, Graph


def make_graph() -> Graph:
    """月色连三个邻居：思念最强，中秋次之，烧烤最弱。"""
    g = Graph()
    g.add_edge("月色", "思念", 5.0, 10)
    g.add_edge("月色", "中秋", 1.0, 2)
    g.add_edge("月色", "烧烤", 1.0, 2)
    return g


class TestConvergence:
    def test_two_node_graph_matches_closed_form(self):
        """A—B 等权，种子 A，阻尼 0.5 时稳态应为 (2/3, 1/3)。"""
        g = Graph()
        g.add_edge("A", "B", 1.0, 1)
        result = diffuse(g, "A", DiffusionParams(damping=0.5))
        assert result.scores["A"] == pytest.approx(2 / 3, abs=1e-6)
        assert result.scores["B"] == pytest.approx(1 / 3, abs=1e-6)
        assert result.converged is True

    def test_scores_sum_to_one(self):
        """分数总和恒为 1，迭代不丢质量。"""
        result = diffuse(make_graph(), "月色")
        total = sum(result.scores.values())
        assert total == pytest.approx(1.0, abs=1e-9)

    def test_dangling_node_keeps_mass(self):
        """孤立节点（无出边）不应让总质量流失。"""
        g = make_graph()
        g.add_edge("孤岛", "月色", 1.0, 1)
        result = diffuse(g, "孤岛")
        assert sum(result.scores.values()) == pytest.approx(1.0, abs=1e-9)
        assert "孤岛" in result.scores

    def test_max_iter_respected(self):
        """最大轮数为 1 时不应被判为收敛，且轮数为 1。"""
        result = diffuse(make_graph(), "月色", DiffusionParams(max_iter=1))
        assert result.iterations == 1
        assert result.converged is False


class TestRanking:
    def test_seed_ranks_first(self):
        result = diffuse(make_graph(), "月色")
        assert result.ranking[0] == "月色"

    def test_stronger_neighbor_scores_higher(self):
        """权重 5 的邻居应排在权重 1 的邻居之前。"""
        result = diffuse(make_graph(), "月色")
        assert result.scores["思念"] > result.scores["中秋"]
        assert result.ranking.index("思念") < result.ranking.index("中秋")

    def test_top_excludes_seeds_by_default(self):
        result = diffuse(make_graph(), "月色")
        top2 = result.top(2)
        assert [n for n, _ in top2] == ["思念", "中秋"] or [n for n, _ in top2] == [
            "思念",
            "烧烤",
        ]
        assert "月色" not in [n for n, _ in top2]

    def test_top_can_include_seeds(self):
        result = diffuse(make_graph(), "月色")
        assert result.top(1, exclude_seeds=False)[0][0] == "月色"

    def test_multi_seed_shares_mass(self):
        """双种子时两者初始质量各半，分数应接近。"""
        g = Graph()
        g.add_edge("甲", "乙", 1.0, 1)
        result = diffuse(g, ["甲", "乙"], DiffusionParams(damping=0.5))
        assert result.scores["甲"] == pytest.approx(result.scores["乙"], abs=1e-9)


class TestDeterminism:
    def test_same_input_same_output(self):
        """无随机源，两次调用结果完全一致。"""
        a = diffuse(make_graph(), "月色")
        b = diffuse(make_graph(), "月色")
        assert a.scores == b.scores
        assert a.ranking == b.ranking
        assert a.iterations == b.iterations

    def test_ties_broken_by_name(self):
        """同分节点按名称升序，保证排序稳定。"""
        g = Graph()
        g.add_edge("种子", "丙", 1.0, 1)
        g.add_edge("种子", "乙", 1.0, 1)
        g.add_edge("种子", "甲", 1.0, 1)
        result = diffuse(g, "种子")
        tied = [n for n in result.ranking if n != "种子"]
        assert tied == sorted(tied)


class TestValidation:
    def test_empty_seeds_rejected(self):
        with pytest.raises(DiffusionParameterError):
            diffuse(make_graph(), [])

    def test_missing_seed_rejected(self):
        with pytest.raises(DiffusionParameterError):
            diffuse(make_graph(), "不存在的节点")

    def test_damping_out_of_range(self):
        for bad in (0.0, 1.0, -0.5, 1.5):
            with pytest.raises(DiffusionParameterError):
                diffuse(make_graph(), "月色", DiffusionParams(damping=bad))

    def test_bad_tolerance_and_iterations(self):
        with pytest.raises(DiffusionParameterError):
            diffuse(make_graph(), "月色", DiffusionParams(tol=0.0))
        with pytest.raises(DiffusionParameterError):
            diffuse(make_graph(), "月色", DiffusionParams(max_iter=0))

    def test_empty_graph_rejected(self):
        with pytest.raises(DiffusionParameterError):
            diffuse(Graph(), "月色")


class TestServiceIntegration:
    def test_leapgraph_diffuse(self):
        from leapgraph.model import LearningParams
        from leapgraph.service import LeapGraph

        lg = LeapGraph(make_graph(), LearningParams())
        result = lg.diffuse("月色")
        assert result.ranking[0] == "月色"
        assert len(result.ranking) == len(lg.graph.nodes)
