from __future__ import annotations

import json

import pytest

from leapgraph import (
    IngestParams,
    LeapGraph,
    LearningParams,
    build_episode_records,
    learn_weights,
    recommend_material_profile,
    small_material_profile,
)
from leapgraph.cli import main


def test_small_profile_is_explicit_and_reproducible() -> None:
    profile = small_material_profile(protected_terms=["边界感"])
    assert profile.name == "small"
    assert profile.ingest_params.unit == "paragraph"
    assert profile.ingest_params.max_terms == 12
    assert profile.ingest_params.protected_terms == frozenset({"边界感"})
    assert profile.learning_params.min_cooccurrence == 1
    assert profile.learning_params.max_neighbors_per_node == 30


def test_recommend_profile_only_recommends() -> None:
    assert recommend_material_profile(30_000) == "small"
    assert recommend_material_profile(30_001) == "default"
    with pytest.raises(ValueError):
        recommend_material_profile(-1)


def test_protected_terms_merge_custom_tokenizer_fragments() -> None:
    def tokenizer(_text: str):
        return [("边界", "n"), ("感", "n"), ("尊重", "n"), ("规则", "n")]

    records = build_episode_records(
        "边界感来自尊重与规则。",
        IngestParams(
            unit="sentence",
            normalize_script="none",
            protected_terms=frozenset({"边界感"}),
        ),
        tokenizer,
    )
    assert records[0].concepts == ("尊重", "规则", "边界感")


def test_small_profile_keeps_single_cooccurrence_theme() -> None:
    text = "真情与承诺相连。\n\n承诺与行动相连。\n\n行动与反馈相连。\n\n反馈与复盘相连。\n\n复盘与成长相连。"
    default = LeapGraph.from_text(
        text,
        ingest_params=IngestParams(unit="paragraph", max_terms=20),
    )
    small = LeapGraph.from_text(text, profile="small")
    assert "真情" not in default.graph.nodes
    assert "真情" in small.graph.nodes


def test_max_neighbors_sparsifies_symmetrically() -> None:
    episodes = [[f"概念{i}" for i in range(20)]]
    graph = learn_weights(
        episodes,
        LearningParams(min_cooccurrence=1, max_neighbors_per_node=3),
    )
    assert len(graph.edges) < 190
    for node in graph.nodes:
        assert len(graph.adjacency[node]) >= 3


def test_learning_params_validation() -> None:
    with pytest.raises(ValueError):
        learn_weights([["甲", "乙"]], LearningParams(min_cooccurrence=0))
    with pytest.raises(ValueError):
        learn_weights(
            [["甲", "乙"]],
            LearningParams(min_cooccurrence=1, max_neighbors_per_node=0),
        )


def test_small_profile_params_round_trip(tmp_path) -> None:
    lg = LeapGraph.from_text("真情与承诺相连。\n\n承诺与行动相连。\n\n行动与反馈相连。\n\n反馈与复盘相连。", profile="small")
    path = tmp_path / "graph.json"
    lg.save(path)
    loaded = LeapGraph.load(path)
    assert loaded.params.min_cooccurrence == 1
    assert loaded.params.max_neighbors_per_node == 30


def test_cli_ingest_and_learn_small_profile(tmp_path) -> None:
    source = tmp_path / "notes.txt"
    episodes = tmp_path / "episodes.json"
    graph = tmp_path / "graph.json"
    source.write_text("边界感与尊重相连。\n\n尊重与规则相连。\n\n规则与秩序相连。\n\n秩序与信任相连。", encoding="utf-8")

    assert main([
        "ingest", "-i", str(source), "-o", str(episodes),
        "--profile", "small", "--protected-term", "边界感",
    ]) == 0
    payload = json.loads(episodes.read_text(encoding="utf-8"))
    assert payload["meta"]["profile"] == "small"
    assert payload["meta"]["protected_terms"] == ["边界感"]
    assert "边界感" in payload["episodes"][0]["concepts"]

    assert main([
        "learn", "-i", str(episodes), "-o", str(graph),
        "--profile", "small",
    ]) == 0
    loaded = LeapGraph.load(graph)
    assert "边界感" in loaded.graph.nodes
    assert loaded.params.max_neighbors_per_node == 30
