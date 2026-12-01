"""model.py 单元测试：验证边唯一性、邻接一致性与无向对称性。"""

import pytest

from leapgraph.model import Graph


class TestGraphEdgeStorage:
    def test_edge_stored_once_regardless_of_direction(self):
        g = Graph()
        g.add_edge("a", "b", 1.5, 3)
        g.add_edge("b", "a", 2.0, 4)
        assert len(g.edges) == 1

    def test_later_addition_overwrites_weight(self):
        g = Graph()
        g.add_edge("a", "b", 1.5, 3)
        g.add_edge("b", "a", 2.0, 4)
        assert g.weight("a", "b") == 2.0
        assert g.weight("b", "a") == 2.0

    def test_normalized_key_used(self):
        g = Graph()
        g.add_edge("b", "a", 1.0, 1)
        assert ("a", "b") in g.edges

    def test_cooccurrence_stored_symmetrically(self):
        g = Graph()
        g.add_edge("a", "b", 1.0, 7)
        assert g.cooccurrence("a", "b") == 7
        assert g.cooccurrence("b", "a") == 7

    def test_missing_edge_returns_defaults(self):
        g = Graph()
        assert g.weight("x", "y") is None
        assert g.cooccurrence("x", "y") == 0


class TestGraphAdjacency:
    def test_both_directions_present(self):
        g = Graph()
        g.add_edge("a", "b", 1.5, 3)
        assert g.neighbors("a") == {"b": 1.5}
        assert g.neighbors("b") == {"a": 1.5}

    def test_nodes_registered(self):
        g = Graph()
        g.add_edge("a", "b", 1.0, 1)
        assert g.has_node("a")
        assert g.has_node("b")

    def test_unknown_node_has_no_neighbors(self):
        g = Graph()
        assert g.neighbors("missing") == {}
        assert not g.has_node("missing")

    def test_adjacency_reflects_overwrite(self):
        g = Graph()
        g.add_edge("a", "b", 1.0, 1)
        g.add_edge("a", "b", 3.0, 2)
        assert g.neighbors("a")["b"] == 3.0
        assert g.neighbors("b")["a"] == 3.0

    def test_neighbors_returns_copy(self):
        g = Graph()
        g.add_edge("a", "b", 1.0, 1)
        snapshot = g.neighbors("a")
        snapshot["b"] = 99.0
        assert g.neighbors("a")["b"] == 1.0


class TestGraphToEdges:
    def test_to_edges_sorted(self):
        g = Graph()
        g.add_edge("c", "a", 1.0, 1)
        g.add_edge("b", "a", 2.0, 2)
        edges = g.to_edges()
        assert [(e.source, e.target) for e in edges] == [("a", "b"), ("a", "c")]

    def test_to_edges_preserves_fields(self):
        g = Graph()
        g.add_edge("a", "b", 2.5, 6)
        edge = g.to_edges()[0]
        assert edge.weight == 2.5
        assert edge.cooccurrence == 6

    def test_empty_graph(self):
        g = Graph()
        assert g.to_edges() == []
        assert g.nodes == set()
