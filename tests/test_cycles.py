"""cycles.py 单元测试：三角环识别、A-B-A 排除、去重、长度限制。"""

import pytest

from leapgraph.core.cycles import find_cycles
from leapgraph.model import Graph


def graph_from_edges(edges: list[tuple[str, str]]) -> Graph:
    g = Graph()
    for a, b in edges:
        g.add_edge(a, b, 1.0, 1)
    return g


class TestFindCycles:
    def test_triangle_is_one_cycle(self):
        """AC-04-1：a-b-c-a 识别为 1 个环。"""
        g = graph_from_edges([("a", "b"), ("b", "c"), ("c", "a")])
        cycles = find_cycles(g)
        assert len(cycles) == 1
        assert set(cycles[0]) == {"a", "b", "c"}

    def test_aba_not_a_cycle(self):
        """AC-04-2：无向边来回走动 a-b-a 不算环。"""
        g = graph_from_edges([("a", "b")])
        assert find_cycles(g) == []

    def test_no_duplicate_by_start_or_direction(self):
        """AC-04-3：同一环不因起点或方向不同重复计数。"""
        g = graph_from_edges([("a", "b"), ("b", "c"), ("c", "a")])
        assert len(find_cycles(g)) == 1

    def test_acyclic_returns_empty(self):
        """AC-04-4：无环图返回空列表。"""
        g = graph_from_edges([("a", "b"), ("b", "c")])
        assert find_cycles(g) == []

    def test_max_length_respected(self):
        """AC-04-5：超长环不返回。"""
        g = graph_from_edges([
            ("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")
        ])
        assert find_cycles(g, max_length=3) == []
        assert len(find_cycles(g, max_length=4)) == 1

    def test_two_distinct_cycles(self):
        g = graph_from_edges([
            ("a", "b"), ("b", "c"), ("c", "a"),
            ("a", "d"), ("d", "e"), ("e", "a"),
        ])
        cycles = find_cycles(g)
        assert len(cycles) == 2

    def test_canonical_form_stable(self):
        g = graph_from_edges([("x", "y"), ("y", "z"), ("z", "x")])
        c = find_cycles(g)[0]
        assert c == tuple(sorted(c))

    def test_max_length_below_three(self):
        g = graph_from_edges([("a", "b"), ("b", "c"), ("c", "a")])
        assert find_cycles(g, max_length=2) == []
