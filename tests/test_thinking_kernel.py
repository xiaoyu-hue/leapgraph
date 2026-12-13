from __future__ import annotations

from leapgraph import (
    ConceptRole,
    FeedbackDecision,
    LeapGraph,
    RelationKind,
    ReviewStatus,
)


def make_graph() -> LeapGraph:
    return LeapGraph.from_episodes(
        [
            ["边界感", "尊重", "规则"],
            ["边界感", "尊重", "规则"],
            ["风险", "成本", "行动"],
            ["风险", "成本", "行动"],
            ["问题", "反馈", "复盘"],
            ["问题", "反馈", "复盘"],
        ]
    )


def test_concept_roles_and_relation_candidate() -> None:
    lg = make_graph()
    annotation = lg.annotate_concept("边界感", [ConceptRole.BOUNDARY, "principle"])
    relation = lg.annotate_relation("边界感", "规则", RelationKind.CONSTRAINS)
    assert annotation.roles == (ConceptRole.BOUNDARY, ConceptRole.PRINCIPLE)
    assert relation.status == ReviewStatus.CANDIDATE


def test_author_feedback_confirms_candidate_relation() -> None:
    lg = make_graph()
    lg.annotate_relation("边界感", "规则", "constrains")
    lg.record_feedback("边界感 -> 规则", FeedbackDecision.ACCEPT, note="符合我的判断")
    relation = next(iter(lg.thinking.relations.values()))
    assert relation.status == ReviewStatus.CONFIRMED
    assert lg.thinking.feedback[0].note == "符合我的判断"


def test_open_loops_detect_unclosed_thinking() -> None:
    lg = make_graph()
    lg.annotate_concept("边界感", ["principle"])
    lg.annotate_concept("风险", ["risk"])
    lg.annotate_concept("问题", ["question"])
    lg.annotate_concept("行动", ["action"])
    lg.annotate_concept("反馈", ["feedback"])
    lg.annotate_relation("边界感", "规则", "constrains")
    kinds = {loop.kind for loop in lg.open_loops()}
    assert "principle_without_action" in kinds
    assert "candidate_relation_unreviewed" in kinds
    assert "risk_without_countermeasure" not in kinds
    assert "question_without_feedback" not in kinds


def test_thinking_state_round_trip(tmp_path) -> None:
    lg = make_graph()
    lg.annotate_concept("边界感", ["core", "boundary"], note="核心原则")
    lg.annotate_relation("边界感", "规则", "constrains", evidence_ids=[0])
    lg.record_feedback("边界感", "save", created_at="2026-12-13T17:00:00+08:00")
    path = tmp_path / "graph.json"
    lg.save(path)
    loaded = LeapGraph.load(path)
    assert loaded.thinking.concepts["边界感"].roles == (
        ConceptRole.CORE,
        ConceptRole.BOUNDARY,
    )
    assert loaded.thinking.concepts["边界感"].status == ReviewStatus.CONFIRMED
    assert next(iter(loaded.thinking.relations.values())).evidence_ids == (0,)
    assert loaded.thinking.feedback[0].decision == FeedbackDecision.SAVE
