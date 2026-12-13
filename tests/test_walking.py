"""walking.py 单元测试：温度效应、种子复现、数值稳定与参数校验。"""

import pytest

from leapgraph.core.walking import (
    InvalidParameterError,
    _softmax_probabilities,
    random_walk,
    sample_next,
)
from leapgraph.model import Graph, WalkParams
import random


def make_graph() -> Graph:
    g = Graph()
    # 月色有三个邻居，思念权重最高
    g.add_edge("月色", "思念", 5.0, 10)
    g.add_edge("月色", "烧烤", 1.0, 2)
    g.add_edge("月色", "中秋", 1.0, 2)
    return g


class TestTemperature:
    def test_tiny_temperature_goes_to_strongest(self):
        """AC-03-1：极小温度下每步走向最高权重邻居。"""
        g = make_graph()
        params = WalkParams(temperature=0.01, steps=5, seed=42)
        result = random_walk(g, "月色", params)
        # 每一步都从月色走到思念，再从思念走回月色
        assert result.path[1] == "思念"

    def test_higher_temperature_more_diverse(self):
        """AC-03-2：温度升高，多次运行的路径多样性上升。"""
        g = make_graph()
        low_paths = {
            random_walk(g, "月色", WalkParams(temperature=0.1, steps=1, seed=s)).path
            for s in range(20)
        }
        high_paths = {
            random_walk(g, "月色", WalkParams(temperature=5.0, steps=1, seed=s)).path
            for s in range(20)
        }
        assert len(high_paths) >= len(low_paths)


class TestReproducibility:
    def test_same_seed_same_output(self):
        """AC-03-3：相同数据与种子，输出完全相同。"""
        g = make_graph()
        p = WalkParams(temperature=1.0, steps=5, seed=7)
        r1 = random_walk(g, "月色", p)
        r2 = random_walk(g, "月色", p)
        assert r1 == r2
        assert r1.path == r2.path

    def test_sample_next_uses_injected_rng(self):
        g = make_graph()
        a = sample_next(g, "月色", 1.0, random.Random(1))
        b = sample_next(g, "月色", 1.0, random.Random(1))
        assert a == b


class TestWalkResult:
    def test_path_starts_with_start(self):
        g = make_graph()
        result = random_walk(g, "月色", WalkParams(steps=3, seed=1))
        assert result.path[0] == "月色"

    def test_steps_record_candidates_and_chosen(self):
        g = make_graph()
        result = random_walk(g, "月色", WalkParams(steps=1, seed=1))
        assert len(result.steps) == 1
        step = result.steps[0]
        assert step.source == "月色"
        assert set(step.candidates) == {"思念", "烧烤", "中秋"}
        assert step.chosen in step.candidates
        # 概率归一
        assert abs(sum(step.candidates.values()) - 1.0) < 1e-9

    def test_no_neighbor_stops_early(self):
        g = Graph()
        g.add_node("孤立")
        result = random_walk(g, "孤立", WalkParams(steps=5, seed=1))
        assert result.path == ("孤立",)
        assert result.steps == ()


class TestRepeatAvoidance:
    def test_default_avoids_immediate_backtrack_when_alternative_exists(self):
        g = Graph()
        g.add_edge("A", "B", 10.0, 10)
        g.add_edge("B", "C", 0.1, 1)

        result = random_walk(
            g, "A", WalkParams(temperature=0.01, steps=2, seed=42)
        )

        assert result.path == ("A", "B", "C")
        assert result.steps[1].candidates["A"] == 0.0
        assert result.steps[1].candidates["C"] == 1.0

    def test_backtrack_still_allowed_when_previous_is_only_neighbor(self):
        g = Graph()
        g.add_edge("A", "B", 1.0, 1)

        result = random_walk(g, "A", WalkParams(steps=3, seed=42))

        assert result.path == ("A", "B", "A", "B")

    def test_allow_backtrack_restores_strongest_return(self):
        g = Graph()
        g.add_edge("A", "B", 10.0, 10)
        g.add_edge("B", "C", 0.1, 1)

        result = random_walk(
            g,
            "A",
            WalkParams(
                temperature=0.01,
                steps=2,
                seed=42,
                avoid_backtrack=False,
                repeat_penalty=0.0,
            ),
        )

        assert result.path == ("A", "B", "A")

    def test_repeat_penalty_lowers_recent_node_probability(self):
        neighbors = {"A": 1.0, "B": 1.0, "D": 1.0}
        history = ("A", "B", "C")

        without_penalty = _softmax_probabilities(
            neighbors,
            1.0,
            history=history,
            avoid_backtrack=False,
            repeat_penalty=0.0,
        )
        with_penalty = _softmax_probabilities(
            neighbors,
            1.0,
            history=history,
            avoid_backtrack=False,
            repeat_penalty=2.0,
        )

        assert with_penalty["A"] < without_penalty["A"]
        assert with_penalty["D"] > without_penalty["D"]

    def test_sample_next_uses_history_for_backtrack_and_penalty(self):
        g = Graph()
        g.add_edge("A", "B", 10.0, 10)
        g.add_edge("B", "C", 0.1, 1)

        chosen = sample_next(
            g,
            "B",
            0.01,
            random.Random(42),
            history=("A", "B"),
        )

        assert chosen == "C"


class TestValidation:
    def test_unknown_start_raises(self):
        g = make_graph()
        with pytest.raises(KeyError):
            random_walk(g, "不存在", WalkParams(seed=1))

    def test_nonpositive_steps_raises(self):
        g = make_graph()
        with pytest.raises(InvalidParameterError):
            random_walk(g, "月色", WalkParams(steps=0, seed=1))

    def test_nonpositive_temperature_raises(self):
        g = make_graph()
        with pytest.raises(InvalidParameterError):
            random_walk(g, "月色", WalkParams(temperature=0, seed=1))

    def test_sample_next_bad_temperature_raises(self):
        g = make_graph()
        with pytest.raises(InvalidParameterError):
            sample_next(g, "月色", -1.0, random.Random(1))

    def test_negative_repeat_penalty_raises(self):
        g = make_graph()
        with pytest.raises(InvalidParameterError):
            random_walk(g, "月色", WalkParams(repeat_penalty=-0.1, seed=1))

    def test_nonfinite_temperature_raises(self):
        g = make_graph()
        with pytest.raises(InvalidParameterError):
            random_walk(g, "月色", WalkParams(temperature=float("inf"), seed=1))
