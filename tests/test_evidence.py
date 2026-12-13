"""证据层正式功能测试。"""
from __future__ import annotations

import json

import pytest

from leapgraph import (
    EpisodeRecord,
    EvidenceError,
    IngestParams,
    LeapGraph,
    LearningParams,
    build_episode_records,
)
from leapgraph.cli import main

EPISODES = [
    ["月色", "中秋", "思念"],
    ["月色", "中秋", "团圆"],
    ["月色", "思念", "故乡"],
    ["大树", "木材", "房屋"],
    ["大树", "房屋", "家"],
]
TEXTS = [
    "月色与中秋寄思念",
    "月色中秋团圆",
    "月色思念故乡",
    "大树木材房屋",
    "大树房屋家",
]


def make_graph() -> LeapGraph:
    return LeapGraph.from_episodes(
        EPISODES,
        LearningParams(min_cooccurrence=1),
        episode_texts=TEXTS,
        episode_sources=["a.txt"] * len(EPISODES),
    )


def test_related_evidence_returns_support():
    result = make_graph().related_evidence("月色")
    assert result.ranking
    assert result.top(1)[0].support
    assert result.top(1)[0].support[0].text in TEXTS


def test_related_use_evidence_keeps_related_result_shape():
    result = make_graph().related("月色", use_evidence=True)
    assert result.seed == "月色"
    assert result.top(2)


def test_complete_multi_cue_excludes_cues_and_returns_support():
    result = make_graph().complete(["月色", "中秋"])
    assert "月色" not in result.ranking
    assert "中秋" not in result.ranking
    assert result.top(1)[0].support


def test_explain_returns_direct_support():
    support = make_graph().explain("月色", "中秋")
    assert [record.id for record in support] == [0, 1]


def test_save_load_preserves_evidence(tmp_path):
    path = tmp_path / "graph.json"
    make_graph().save(path)
    loaded = LeapGraph.load(path)
    assert len(loaded.records) == len(EPISODES)
    assert loaded.explain("月色", "中秋")[0].text == TEXTS[0]
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["version"] == "0.2"
    assert payload["episodes"][0]["text"] == TEXTS[0]


def test_old_graph_without_evidence_still_loads(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(
        json.dumps(
            {
                "version": "0.1",
                "nodes": ["月色", "中秋"],
                "edges": [
                    {"a": "中秋", "b": "月色", "weight": 0.8, "cooccurrence": 2}
                ],
                "params": {"min_cooccurrence": 2},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded = LeapGraph.load(path)
    assert loaded.related("月色").ranking == ("中秋",)
    with pytest.raises(EvidenceError):
        loaded.related_evidence("月色")


def test_build_episode_records_keeps_text_source_offset():
    def tokenizer(text):
        return [(word, "n") for word in text.split()]

    records = build_episode_records(
        "月色 中秋 思念。\n\n大树 木材 房屋。",
        IngestParams(unit="paragraph", strip_appendix=False),
        tokenizer,
        source="demo.txt",
    )
    assert len(records) == 2
    assert records[0].source == "demo.txt"
    assert records[0].text == "月色 中秋 思念。"
    assert records[1].offset is not None and records[1].offset > 0


def test_from_records_and_cli_evidence(tmp_path, capsys):
    records = [
        EpisodeRecord(i, tuple(episode), text=TEXTS[i], source="a.txt")
        for i, episode in enumerate(EPISODES)
    ]
    graph_path = tmp_path / "graph.json"
    LeapGraph.from_records(records, LearningParams(min_cooccurrence=1)).save(graph_path)

    assert main(
        ["related", "-g", str(graph_path), "-s", "月色", "--show-support"]
    ) == 0
    out = capsys.readouterr().out
    assert "月色与中秋寄思念" in out

    assert main(
        ["complete", "-g", str(graph_path), "-s", "月色", "-s", "中秋"]
    ) == 0
    assert main(
        ["explain", "-g", str(graph_path), "-s", "月色", "-c", "中秋"]
    ) == 0
    assert "月色中秋团圆" in capsys.readouterr().out
