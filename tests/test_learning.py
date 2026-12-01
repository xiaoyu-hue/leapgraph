"""learning.py 单元测试：NPMI 正确性、共现下限、换数据权重变化、平滑与无向性。"""

import math

from leapgraph.core.learning import learn_weights
from leapgraph.model import LearningParams


class TestLearnWeights:
    def test_always_cooccurring_pair_stronger(self):
        # 思念只与月色共现（专属绑定）；烧烤每次都与月色同框，但月色出现在更多片段。
        # NPMI 归一化后，专属对 P(a,b)/P(a) 更接近 1，权重更高。
        # 背景片段避免月色成为"出现在所有片段"的万能节点（PMI 固有退化）。
        episodes = [
            ["月色", "思念"], ["月色", "思念"], ["月色", "思念"],
            ["月色", "烧烤"], ["月色", "烧烤"],
            ["月色", "独处"], ["月色", "独处"],
            ["背景", "无关"],
        ]
        g = learn_weights(episodes, LearningParams())
        assert g.weight("月色", "思念") is not None
        assert g.weight("月色", "烧烤") is not None
        assert g.weight("月色", "思念") > g.weight("月色", "烧烤")

    def test_never_cooccurring_no_edge(self):
        episodes = [["甲", "乙"], ["丙", "丁"]]
        g = learn_weights(episodes, LearningParams())
        assert g.weight("甲", "丙") is None

    def test_weights_change_with_data(self):
        """AC-02-3：换数据后同一概念的邻居排序变化，证明权重来自数据。"""
        # 各加一个背景片段，避免月色 P(a)=1 的 PMI 退化
        data_a = [["月色", "思念"]] * 5 + [["月色", "烧烤"]] * 2 + [["无关", "背景"]]
        data_b = [["月色", "烧烤"]] * 5 + [["月色", "思念"]] * 2 + [["无关", "背景"]]
        ga = learn_weights(data_a, LearningParams())
        gb = learn_weights(data_b, LearningParams())
        # 数据 A 中思念排第一，数据 B 中烧烤排第一
        top_a = max(ga.neighbors("月色"), key=ga.neighbors("月色").get)
        top_b = max(gb.neighbors("月色"), key=gb.neighbors("月色").get)
        assert top_a == "思念"
        assert top_b == "烧烤"
        assert top_a != top_b

    def test_smoothing_gives_finite_weights(self):
        """AC-02-4：开启平滑后所有权重为有限数值。"""
        episodes = [["甲", "乙", "丙"], ["甲"]]
        g = learn_weights(episodes, LearningParams(smoothing=True))
        for edge in g.to_edges():
            assert math.isfinite(edge.weight)

    def test_graph_is_undirected(self):
        """AC-02-5：边 (a,b) 与 (b,a) 权重一致。"""
        episodes = [["甲", "乙"], ["甲", "乙"]]
        g = learn_weights(episodes, LearningParams())
        assert g.weight("甲", "乙") == g.weight("乙", "甲")

    def test_empty_episodes(self):
        g = learn_weights([], LearningParams())
        assert g.nodes == set()
        assert g.to_edges() == []

    def test_duplicate_labels_in_episode_deduplicated(self):
        # 两个片段，其中第一个片段内「甲」重复；去重后甲乙共现应为 2 而非 3。
        episodes = [["甲", "甲", "乙"], ["甲", "乙"]]
        g = learn_weights(episodes, LearningParams())
        assert g.cooccurrence("甲", "乙") == 2

    def test_min_weight_filters_weak_edges(self):
        episodes = [["甲", "乙"], ["丙", "丁"]]
        g = learn_weights(episodes, LearningParams(min_weight=100.0))
        assert g.to_edges() == []


class TestRareWordFix:
    """v0.2 修复回归：PPMI 稀有词虚高缺陷（见 07-真实数据验证报告）。"""

    def test_frequent_pair_outweighs_rare_pair(self):
        """回归断言：共现 10 次的关联权重必须高于共现 1 次的偶然对。"""
        episodes = [["月", "故乡"]] * 10 + [["甲", "乙"]]
        g = learn_weights(episodes, LearningParams())
        assert g.weight("甲", "乙") is None  # 偶然对被下限过滤
        assert g.weight("月", "故乡") is not None

    def test_min_cooccurrence_filters_one_timers(self):
        """共现 1 次的边在默认下限 2 下不建边。"""
        episodes = [["甲", "乙"], ["甲", "乙"], ["丙", "丁"]]
        g = learn_weights(episodes, LearningParams())
        assert g.weight("甲", "乙") is not None
        assert g.weight("丙", "丁") is None

    def test_min_cooccurrence_one_keeps_all(self):
        """下限为 1 时保留所有共现对（v0.1 行为兼容）。"""
        episodes = [["甲", "乙"], ["丙", "丁"]]
        g = learn_weights(episodes, LearningParams(min_cooccurrence=1))
        assert g.weight("甲", "乙") is not None
        assert g.weight("丙", "丁") is not None

    def test_weights_bounded_zero_to_one(self):
        """NPMI 权重稳定在 [0,1]，不再出现 PPMI 的虚高值。"""
        episodes = [["月", "故乡"]] * 10 + [["甲", "乙"]]
        g = learn_weights(episodes, LearningParams())
        for edge in g.to_edges():
            assert 0.0 <= edge.weight <= 1.0

    def test_more_cooccurrence_not_lower_weight(self):
        """回归断言：增加共现不会让一对从"有边"变成"无边"（修复 PPMI 负相关）。"""
        few = learn_weights(
            [["月", "故乡"]] * 2 + [["丙", "丁"]] * 2 + [["甲", "乙"]],
            LearningParams(),
        )
        many = learn_weights(
            [["月", "故乡"]] * 20 + [["丙", "丁"]] * 2 + [["甲", "乙"]],
            LearningParams(),
        )
        assert few.weight("月", "故乡") is not None
        assert many.weight("月", "故乡") is not None
        assert many.weight("月", "故乡") >= few.weight("月", "故乡") - 1e-9
