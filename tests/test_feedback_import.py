from __future__ import annotations

import json

import pytest

from leapgraph import LeapGraph, LearningParams, ReviewStatus
from leapgraph.cli import main


def make_graph() -> LeapGraph:
    return LeapGraph.from_episodes(
        [
            ["边界感", "尊重", "规则"],
            ["边界感", "尊重", "规则"],
            ["学习", "反馈", "复盘"],
            ["学习", "反馈", "复盘"],
            ["故事", "人物", "情节"],
            ["故事", "人物", "情节"],
        ],
        LearningParams(min_cooccurrence=1),
    )


def test_import_feedback_updates_concept_and_relation() -> None:
    lg = make_graph()
    result = lg.import_feedback([
        {"target": "边界感", "decision": "save", "created_at": "2026-12-13T17:00:00+08:00"},
        {"target": "边界感 -> 规则", "decision": "accept"},
        {"target": "学习 -> 复盘", "decision": "reject"},
    ])
    assert result.imported == 3
    assert result.created_concepts == 1
    assert result.created_relations == 2
    assert lg.thinking.concepts["边界感"].status == ReviewStatus.CONFIRMED
    statuses = {
        (item.source, item.target): item.status
        for item in lg.thinking.relations.values()
    }
    assert statuses[("边界感", "规则")] == ReviewStatus.CONFIRMED
    assert statuses[("学习", "复盘")] == ReviewStatus.REJECTED


def test_import_feedback_skips_duplicates_and_rejects_unknown() -> None:
    lg = make_graph()
    item = {"target": "边界感", "decision": "save", "created_at": "t1"}
    assert lg.import_feedback([item]).imported == 1
    duplicate = lg.import_feedback([item])
    assert duplicate.imported == 0
    assert duplicate.skipped_duplicates == 1
    with pytest.raises(ValueError):
        lg.import_feedback([{"target": "不存在", "decision": "accept"}])


def test_cli_feedback_import_regenerates_explorer(tmp_path) -> None:
    graph_path = tmp_path / "graph.json"
    feedback_path = tmp_path / "feedback.json"
    explorer_path = tmp_path / "explorer.html"
    make_graph().save(graph_path)
    feedback_path.write_text(json.dumps({"feedback": [
        {"target": "边界感", "decision": "save"},
        {"target": "边界感 -> 规则", "decision": "accept"},
    ]}, ensure_ascii=False), encoding="utf-8")
    assert main([
        "feedback-import", "-g", str(graph_path), "-i", str(feedback_path),
        "--explorer", str(explorer_path), "--max-nodes", "6",
    ]) == 0
    loaded = LeapGraph.load(graph_path)
    assert loaded.thinking.concepts["边界感"].status == ReviewStatus.CONFIRMED
    assert explorer_path.exists()
    assert "confirmed" in explorer_path.read_text(encoding="utf-8")
