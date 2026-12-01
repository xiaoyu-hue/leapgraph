"""service.py 单元测试：端到端流程与异常传递。"""

import pytest

from leapgraph import LeapGraph, LearningParams, UnknownNodeError, WalkParams


EPISODES = [
    ["月色", "思念", "中秋"],
    ["月色", "思念", "中秋"],
    ["月色", "思念", "中秋"],
    ["大树", "木材", "房屋"],
    ["大树", "木材", "房屋"],
]


class TestEndToEnd:
    def test_from_episodes_then_walk_and_cycles(self):
        """AC-06-2：加载→学习→跳跃→闭环全流程。"""
        lg = LeapGraph.from_episodes(EPISODES)
        assert lg.graph.has_node("月色")
        result = lg.walk("月色", WalkParams(steps=3, seed=42))
        assert result.path[0] == "月色"
        cycles = lg.cycles()
        assert isinstance(cycles, list)

    def test_save_load_via_facade(self, tmp_path):
        lg = LeapGraph.from_episodes(EPISODES)
        path = tmp_path / "g.json"
        lg.save(path)
        lg2 = LeapGraph.load(path)
        assert lg2.graph.nodes == lg.graph.nodes
        assert lg2.graph.to_edges() == lg.graph.to_edges()

    def test_from_file(self, tmp_path):
        import json
        p = tmp_path / "ep.json"
        p.write_text(json.dumps({"episodes": EPISODES}, ensure_ascii=False), encoding="utf-8")
        lg = LeapGraph.from_file(p)
        assert lg.graph.has_node("月色")


class TestPublicApi:
    def test_top_level_exports(self):
        import leapgraph
        for name in ["Graph", "LeapGraph", "LearningParams", "WalkParams", "WalkResult"]:
            assert hasattr(leapgraph, name)

    def test_docstrings_present(self):
        """AC-06-3：公共类有文档字符串。"""
        assert LeapGraph.__doc__
        assert LeapGraph.walk.__doc__


class TestErrors:
    def test_unknown_start_lists_available(self):
        """AC-03-4：起点不存在给出可用列表。"""
        lg = LeapGraph.from_episodes(EPISODES)
        with pytest.raises(UnknownNodeError) as exc:
            lg.walk("不存在")
        assert "可用起点" in str(exc.value)
        assert "月色" in str(exc.value)

    def test_custom_params(self):
        lg = LeapGraph.from_episodes(EPISODES, LearningParams(smoothing=False))
        assert lg.params.smoothing is False
