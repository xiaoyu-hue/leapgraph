"""model.py 单元测试：验证边唯一性、邻接一致性与无向对称性。"""

import pytest

from leapgraph.model import DiffusionResult, Graph, RelatedResult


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


class TestGraphImmutability:
    """v0.8.1：结构属性对外只读，写入必须走 add_node / add_edge。

    直接改内部结构会同时造成两个后果：edges 与 adjacency 分裂、version 不变，
    后者会让 PPR 矩阵缓存继续返回与当前图不符的结果。
    """

    def test_nodes_cannot_be_mutated(self):
        g = Graph()
        g.add_edge("a", "b", 1.0, 1)
        with pytest.raises(AttributeError):
            g.nodes.add("c")  # type: ignore[attr-defined]

    def test_edges_cannot_be_mutated(self):
        g = Graph()
        g.add_edge("a", "b", 1.0, 1)
        with pytest.raises(TypeError):
            g.edges[("a", "b")] = 9.0  # type: ignore[index]

    def test_adjacency_cannot_be_mutated(self):
        g = Graph()
        g.add_edge("a", "b", 1.0, 1)
        with pytest.raises(TypeError):
            g.adjacency["a"] = {}  # type: ignore[index]

    def test_inner_adjacency_cannot_be_mutated(self):
        g = Graph()
        g.add_edge("a", "b", 1.0, 1)
        with pytest.raises((TypeError, AttributeError)):
            g.adjacency["a"].__setitem__("c", 1.0)  # type: ignore[attr-defined]

    def test_nodes_comparable_with_set(self):
        g = Graph()
        assert g.nodes == set()
        g.add_node("孤")
        assert g.nodes == {"孤"}
        assert isinstance(g.nodes, frozenset)


class TestGraphVersion:
    """版本号是上层缓存的唯一失效依据，必须覆盖全部结构变更路径。"""

    def test_add_edge_increments_version(self):
        g = Graph()
        start = g.version
        g.add_edge("a", "b", 1.0, 1)
        assert g.version == start + 1

    def test_add_node_increments_version(self):
        g = Graph()
        start = g.version
        g.add_node("孤")
        assert g.version == start + 1

    def test_add_node_is_idempotent(self):
        g = Graph()
        g.add_node("孤")
        version = g.version
        g.add_node("孤")
        assert g.version == version

    def test_add_edge_also_registers_isolated_node(self):
        g = Graph()
        g.add_node("孤")
        g.add_edge("a", "b", 1.0, 1)
        assert "孤" in g.nodes
        assert len(g.nodes) == 3


class TestGraphViewCache:
    """视图是惰性构建的缓存，必须稳定复用，且在图变化后反映新结构。"""

    def test_views_are_cached(self):
        g = Graph()
        g.add_edge("a", "b", 1.0, 1)
        assert g.nodes is g.nodes
        assert g.edges is g.edges
        assert g.adjacency is g.adjacency

    def test_adjacency_view_sees_new_node(self):
        g = Graph()
        g.add_edge("a", "b", 1.0, 1)
        before = g.adjacency
        g.add_edge("c", "d", 1.0, 1)
        after = g.adjacency
        assert "a" in before
        assert "c" not in before, "旧视图是快照，不应被后续写入影响"
        assert "c" in after, "新视图必须反映新增节点"

    def test_nodes_view_refreshes_after_add(self):
        g = Graph()
        first = g.nodes
        g.add_node("新")
        assert "新" not in first
        assert "新" in g.nodes


def make_diffusion_result() -> DiffusionResult:
    return DiffusionResult(
        seeds=("A",),
        scores={"A": 0.5, "B": 0.3, "C": 0.2},
        ranking=("A", "B", "C"),
        iterations=3,
        converged=True,
    )


def make_related_result() -> RelatedResult:
    return RelatedResult(
        seed="A",
        method="neighbors",
        seed_degree=2,
        scores={"A": 0.5, "B": 0.3, "C": 0.2},
        ranking=("A", "B", "C"),
    )


class TestTopBoundary:
    """v0.8.1：两个结果类的 top() 边界语义必须一致且不静默出错。

    修复前：DiffusionResult.top(0) 返回 1 条（循环先追加再判断），
    RelatedResult.top(-1) 返回「去掉最后一名」的 2 条（负切片）。
    两者都不会报错，调用方拿到的东西和预期不符。
    """

    @pytest.mark.parametrize("factory", [make_diffusion_result, make_related_result])
    def test_zero_returns_empty(self, factory):
        assert factory().top(0) == ()

    @pytest.mark.parametrize("factory", [make_diffusion_result, make_related_result])
    def test_negative_raises(self, factory):
        with pytest.raises(ValueError, match="非负"):
            factory().top(-1)

    @pytest.mark.parametrize("factory", [make_diffusion_result, make_related_result])
    def test_one_returns_single(self, factory):
        assert len(factory().top(1)) == 1

    def test_diffusion_over_limit_returns_all_non_seed(self):
        assert len(make_diffusion_result().top(99)) == 2

    def test_related_over_limit_returns_all(self):
        assert len(make_related_result().top(99)) == 3
