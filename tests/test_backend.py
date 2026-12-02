"""双后端测试：后端选择、降级、两路径一致性与矩阵缓存失效。

这些测试的价值在于把「快路径」与「默认路径」钉死为同一套语义：
新增的 scipy 实现不允许悄悄改变任何排序结果，只允许变快。
"""

import random

import pytest

from leapgraph.core import propagation
from leapgraph.core.propagation import (
    BACKEND_ENV,
    DiffusionParameterError,
    diffuse,
    resolve_backend,
)
from leapgraph.model import DiffusionParams, Graph


def scipy_available() -> bool:
    return propagation._load_scipy() is not None


needs_scipy = pytest.mark.skipif(
    not scipy_available(), reason="未安装 numpy/scipy，跳过快路径测试"
)


def make_weighted_graph() -> Graph:
    """权重差异明显的四节点图，用于精确比较两条路径的排序。"""
    g = Graph()
    g.add_edge("A", "B", 5.0, 10)
    g.add_edge("A", "C", 1.0, 2)
    g.add_edge("B", "D", 3.0, 5)
    g.add_edge("C", "D", 1.0, 2)
    return g


def make_random_graph(nodes: int = 180, edges: int = 600, seed: int = 7) -> Graph:
    """固定随机源的稠密图，用于比较两条路径的数值一致性。"""
    rng = random.Random(seed)
    g = Graph()
    names = [f"n{i}" for i in range(nodes)]
    for _ in range(edges):
        a, b = rng.sample(names, 2)
        g.add_edge(a, b, rng.uniform(0.1, 5.0), rng.randint(1, 20))
    return g


class TestBackendSelection:
    def test_force_python(self):
        """显式指定 python 时不该尝试加载 scipy。"""
        assert resolve_backend("python") == "python"

    def test_invalid_value_rejected(self):
        with pytest.raises(DiffusionParameterError, match="只能取"):
            resolve_backend("numpy")

    def test_env_var_controls_backend(self, monkeypatch):
        monkeypatch.setenv(BACKEND_ENV, "python")
        assert resolve_backend() == "python"

    def test_force_scipy_without_modules_raises(self, monkeypatch):
        """环境缺依赖时显式要求 scipy 必须报错，而不是静默降级。"""
        monkeypatch.setattr(propagation, "_load_scipy", lambda: None)
        with pytest.raises(DiffusionParameterError, match="fast"):
            resolve_backend("scipy")


class TestFallback:
    def test_auto_falls_back_to_python(self, monkeypatch):
        """自动模式下无 scipy 应退回纯 Python，而不是失败。"""
        monkeypatch.setattr(propagation, "_load_scipy", lambda: None)
        assert resolve_backend("auto") == "python"

    def test_result_reports_actual_backend(self, monkeypatch):
        monkeypatch.setattr(propagation, "_load_scipy", lambda: None)
        result = diffuse(make_weighted_graph(), "A", backend="python")
        assert result.backend == "python"

    def test_python_backend_still_correct_without_scipy(self, monkeypatch):
        """降级路径本身必须算对：两节点等权、阻尼 0.5 时为 (2/3, 1/3)。"""
        monkeypatch.setattr(propagation, "_load_scipy", lambda: None)
        g = Graph()
        g.add_edge("A", "B", 1.0, 1)
        result = diffuse(g, "A", DiffusionParams(damping=0.5), backend="python")
        assert result.scores["A"] == pytest.approx(2 / 3, abs=1e-6)
        assert result.scores["B"] == pytest.approx(1 / 3, abs=1e-6)
        assert result.backend == "python"


@needs_scipy
class TestParity:
    def test_small_graph_same_ranking(self):
        """小图权重差异明显，两条路径排序必须完全相同。"""
        g = make_weighted_graph()
        py = diffuse(g, "A", backend="python")
        sp = diffuse(g, "A", backend="scipy")
        assert py.ranking == sp.ranking
        assert py.backend == "python"
        assert sp.backend == "scipy"

    def test_random_graph_scores_close(self):
        """180 节点随机图上，归一化分数差应在 1e-9 量级。"""
        g = make_random_graph()
        py = diffuse(g, "n0", backend="python")
        sp = diffuse(g, "n0", backend="scipy")
        diff = max(abs(py.scores[n] - sp.scores[n]) for n in g.nodes)
        assert diff < 1e-9, f"两后端分数偏差过大: {diff:.2e}"

    def test_random_graph_top10_mostly_identical(self):
        """排序主体一致；允许浮点末位导致的同分节点换位。"""
        g = make_random_graph()
        py = [n for n, _ in diffuse(g, "n0", backend="python").top(10, exclude_seeds=False)]
        sp = [n for n, _ in diffuse(g, "n0", backend="scipy").top(10, exclude_seeds=False)]
        assert len(set(py) & set(sp)) >= 9

    def test_seed_still_ranks_first_in_both(self):
        g = make_random_graph()
        for backend in ("python", "scipy"):
            result = diffuse(g, "n0", backend=backend)
            assert result.ranking[0] == "n0"

    def test_dangling_mass_preserved_in_both(self):
        """悬挂节点质量回流规则必须一致，总质量不得流失。"""
        g = make_weighted_graph()
        g.add_edge("孤岛", "A", 1.0, 1)
        for backend in ("python", "scipy"):
            result = diffuse(g, "孤岛", backend=backend)
            assert sum(result.scores.values()) == pytest.approx(1.0, abs=1e-9)


class TestMatrixCache:
    def test_graph_version_starts_at_zero(self):
        assert Graph().version == 0

    def test_version_increments_per_edge(self):
        g = Graph()
        g.add_edge("a", "b", 1.0, 1)
        assert g.version == 1
        g.add_edge("b", "c", 1.0, 1)
        assert g.version == 2

    @needs_scipy
    def test_cache_invalidated_after_weight_change(self):
        """改权重后缓存必须失效，否则会返回旧排序——这是缓存最危险的失效模式。"""
        g = Graph()
        g.add_edge("A", "B", 1.0, 1)
        g.add_edge("A", "C", 1.0, 1)
        before = diffuse(g, "A", backend="scipy")
        assert before.scores["B"] == pytest.approx(before.scores["C"], abs=1e-9)

        g.add_edge("A", "B", 100.0, 20)  # 显著加强 A—B
        after = diffuse(g, "A", backend="scipy")
        assert after.scores["B"] > after.scores["C"] * 10

    @needs_scipy
    def test_cache_still_correct_on_repeat_calls(self):
        """连续两次查询必须给出相同结果（缓存命中不得污染状态）。"""
        g = make_random_graph()
        first = diffuse(g, "n0", backend="scipy")
        second = diffuse(g, "n0", backend="scipy")
        assert first.ranking == second.ranking
        assert first.scores == second.scores
