"""learning.py 单元测试：PMI 正确性、换数据权重变化、平滑与无向性。"""

import math

from leapgraph.core.learning import learn_weights
from leapgraph.model import LearningParams


class TestLearnWeights:
    def test_always_cooccurring_pair_stronger(self):
        # 思念专属绑定月色；烧烤同时与啤酒、帐篷泛化共现。
        # PMI 衡量"超出独立预期的关联惊喜度"，故专属对权重更高。
        # 注意：若两对都是"仅与月色共现"，仅共现次数不同不会改变 PMI，
        #       这是 PMI 的数学性质，需靠边缘概率差异体现强弱。
        episodes = [
            ["月色", "思念"], ["月色", "思念"], ["月色", "思念"],
            ["月色", "烧烤", "啤酒", "帐篷"], ["烧烤", "啤酒"], ["烧烤", "帐篷"],
        ]
        g = learn_weights(episodes, LearningParams())
        assert g.weight("月色", "思念") > g.weight("月色", "烧烤")

    def test_never_cooccurring_no_edge(self):
        episodes = [["甲", "乙"], ["丙", "丁"]]
        g = learn_weights(episodes, LearningParams())
        assert g.weight("甲", "丙") is None

    def test_weights_change_with_data(self):
        """AC-02-3：换数据后同一概念的邻居排序变化，证明权重来自数据。"""
        data_a = [["月色", "思念"]] * 5 + [["月色", "烧烤"]]
        data_b = [["月色", "烧烤"]] * 5 + [["月色", "思念"]]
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
        episodes = [["甲", "甲", "乙"]]
        g = learn_weights(episodes, LearningParams())
        assert g.cooccurrence("甲", "乙") == 1

    def test_min_weight_filters_weak_edges(self):
        episodes = [["甲", "乙"], ["丙", "丁"]]
        g = learn_weights(episodes, LearningParams(min_weight=100.0))
        assert g.to_edges() == []
