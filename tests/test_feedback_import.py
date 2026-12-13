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
