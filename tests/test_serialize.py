"""serialize.py 单元测试：往返一致与版本校验。"""

import json

import pytest

from leapgraph.io.serialize import VersionMismatchError, load_graph, save_graph
from leapgraph.model import Graph, LearningParams


def make_graph() -> Graph:
    g = Graph()
    g.add_edge("甲", "乙", 2.5, 7)
    g.add_edge("乙", "丙", 1.2, 3)
    return g


class TestRoundTrip:
    def test_round_trip_preserves_everything(self, tmp_path):
        """AC-05-1：节点、边、权重、共现次数、参数完全一致。"""
        g = make_graph()
        params = LearningParams(smoothing=False, min_weight=0.1, min_cooccurrence=3)
        path = tmp_path / "graph.json"
        save_graph(g, params, path)
        g2, p2 = load_graph(path)

        assert g2.nodes == g.nodes
        assert g2.weight("甲", "乙") == g.weight("甲", "乙")
        assert g2.cooccurrence("甲", "乙") == g.cooccurrence("甲", "乙")
        assert p2.smoothing == params.smoothing
        assert p2.min_weight == params.min_weight
        assert p2.min_cooccurrence == params.min_cooccurrence
        assert g2.to_edges() == g.to_edges()

    def test_version_field_present(self, tmp_path):
        save_graph(make_graph(), LearningParams(), tmp_path / "g.json")
        data = json.loads((tmp_path / "g.json").read_text(encoding="utf-8"))
        assert data["version"] == "0.1"


class TestVersionCheck:
    def test_incompatible_version_raises(self, tmp_path):
        """AC-05-2：主版本不匹配给出明确提示。"""
        path = tmp_path / "g.json"
        path.write_text(json.dumps({"version": "9.0"}), encoding="utf-8")
        with pytest.raises(VersionMismatchError, match="不兼容"):
            load_graph(path)

    def test_compatible_minor_version_ok(self, tmp_path):
        g = make_graph()
        save_graph(g, LearningParams(), tmp_path / "g.json")
        path = tmp_path / "g.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["version"] = "0.2"
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        g2, _ = load_graph(path)
        assert g2.nodes == g.nodes


class TestCorruptFile:
    def test_bad_json_raises(self, tmp_path):
        """AC-05-3：损坏文件报错，不返回半初始化对象。"""
        path = tmp_path / "g.json"
        path.write_text("{ broken", encoding="utf-8")
        with pytest.raises(json.JSONDecodeError):
            load_graph(path)

    def test_missing_version_raises(self, tmp_path):
        path = tmp_path / "g.json"
        path.write_text(json.dumps({"nodes": []}), encoding="utf-8")
        with pytest.raises(ValueError, match="version"):
            load_graph(path)
