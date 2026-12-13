"""思维外化内核：角色、关系状态、作者反馈与未闭合结构。

核心图只回答“哪些概念相关”；本模块回答“这些概念在作者思维中承担
什么角色、哪些判断已被作者确认、哪些结构还没有闭环”。

设计边界：
- 不调用大模型，不生成事实；
- 候选与已确认严格分离，外部模型只能提出候选；
- 所有状态可序列化、可复现、可审计；
- 作者反馈是价值排序的来源，算法不替代作者判断。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Iterable, Mapping, Sequence

from leapgraph.model import EpisodeRecord, Graph


class ConceptRole(StrEnum):
    """概念在作者思维中的角色。"""

    CONCEPT = "concept"
    CORE = "core"
    LAYER = "layer"
    PRINCIPLE = "principle"
    BOUNDARY = "boundary"
    RISK = "risk"
    COST = "cost"
    ACTION = "action"
    FEEDBACK = "feedback"
    QUESTION = "question"
    MIGRATION = "migration"


class RelationKind(StrEnum):
    """作者确认或候选提出的关系类型。"""

    RELATED = "related"
    CONTAINS = "contains"
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    CONSTRAINS = "constrains"
    CAUSES = "causes"
    PRECEDES = "precedes"
    MIGRATES_TO = "migrates_to"
    CLOSES = "closes"


class ReviewStatus(StrEnum):
    """候选结构是否经过作者确认。"""

    CANDIDATE = "candidate"
    CONFIRMED = "confirmed"
    REJECTED = "rejected"
    PENDING = "pending"


class FeedbackDecision(StrEnum):
    """作者对概念、关系或候选结构的反馈。"""

    ACCEPT = "accept"
    REJECT = "reject"
    REVISE = "revise"
    SAVE = "save"
    PENDING = "pending"


@dataclass(frozen=True, slots=True)
class ConceptAnnotation:
    """概念的思维角色标注。"""

    concept: str
    roles: tuple[ConceptRole, ...] = (ConceptRole.CONCEPT,)
    status: ReviewStatus = ReviewStatus.CANDIDATE
    note: str | None = None
    source: str | None = None


@dataclass(frozen=True, slots=True)
class RelationAnnotation:
    """关系的类型与确认状态；source/target 保留提出方向。"""

    source: str
    target: str
    kind: RelationKind = RelationKind.RELATED
    status: ReviewStatus = ReviewStatus.CANDIDATE
    note: str | None = None
    evidence_ids: tuple[int, ...] = ()
    weight: float = 1.0


@dataclass(frozen=True, slots=True)
class FeedbackRecord:
    """一次作者反馈。target 为概念名或 ``A -> B`` 关系标识。"""

    target: str
    decision: FeedbackDecision
    note: str | None = None
    created_at: str | None = None


@dataclass(frozen=True, slots=True)
class FeedbackImportResult:
    """一次反馈导入的结果；重复记录不会重复写入。"""

    imported: int
    skipped_duplicates: int
    created_concepts: int
    created_relations: int


@dataclass(frozen=True, slots=True)
class OpenLoop:
    """一个尚未闭合的思维结构。"""

    kind: str
    concept: str
    reason: str
    next_action: str


@dataclass(slots=True)
class ThinkingState:
    """可持久化的思维外化状态。"""

    concepts: dict[str, ConceptAnnotation] = field(default_factory=dict)
    relations: dict[tuple[str, str, RelationKind], RelationAnnotation] = field(
        default_factory=dict
    )
    feedback: tuple[FeedbackRecord, ...] = ()

    def annotate_concept(
        self,
        concept: str,
        roles: Iterable[ConceptRole | str],
        *,
        status: ReviewStatus | str = ReviewStatus.CONFIRMED,
        note: str | None = None,
        source: str | None = None,
    ) -> ConceptAnnotation:
        normalized_roles = tuple(dict.fromkeys(ConceptRole(role) for role in roles))
        if not normalized_roles:
            raise ValueError("概念至少需要一个思维角色")
        annotation = ConceptAnnotation(
            concept=concept,
            roles=normalized_roles,
            status=ReviewStatus(status),
            note=note,
            source=source,
        )
        self.concepts[concept] = annotation
        return annotation

    def annotate_relation(
        self,
        source: str,
        target: str,
        kind: RelationKind | str = RelationKind.RELATED,
        *,
        status: ReviewStatus | str = ReviewStatus.CANDIDATE,
        note: str | None = None,
        evidence_ids: Iterable[int] = (),
        weight: float = 1.0,
    ) -> RelationAnnotation:
        if weight <= 0:
            raise ValueError("关系权重必须为正数")
        relation_kind = RelationKind(kind)
        annotation = RelationAnnotation(
            source=source,
            target=target,
            kind=relation_kind,
            status=ReviewStatus(status),
            note=note,
            evidence_ids=tuple(evidence_ids),
            weight=weight,
        )
        self.relations[(source, target, relation_kind)] = annotation
        return annotation

    def record_feedback(
        self,
        target: str,
        decision: FeedbackDecision | str,
        *,
        note: str | None = None,
        created_at: str | None = None,
    ) -> FeedbackRecord:
        feedback_decision = FeedbackDecision(decision)
        record = FeedbackRecord(
            target=target,
            decision=feedback_decision,
            note=note,
            created_at=created_at,
        )
        self.feedback = (*self.feedback, record)

        status = {
            FeedbackDecision.ACCEPT: ReviewStatus.CONFIRMED,
            FeedbackDecision.SAVE: ReviewStatus.CONFIRMED,
            FeedbackDecision.REJECT: ReviewStatus.REJECTED,
            FeedbackDecision.PENDING: ReviewStatus.PENDING,
            FeedbackDecision.REVISE: ReviewStatus.PENDING,
        }[feedback_decision]

        if target in self.concepts:
            self.concepts[target] = replace(self.concepts[target], status=status)
        for key, relation in list(self.relations.items()):
            relation_target = f"{relation.source} -> {relation.target}"
            if target in {relation_target, f"{relation.source}->{relation.target}"}:
                self.relations[key] = replace(relation, status=status)
        return record

    def relation_weight(self, source: str, target: str) -> float:
        """返回反馈学习后的关系权重；作者确认优先于自动预标注。"""
        weights = []
        for relation in self.relations.values():
            if {relation.source, relation.target} != {source, target}:
                continue
            if relation.status == ReviewStatus.CONFIRMED:
                weights.append(1.5)
            elif relation.status == ReviewStatus.REJECTED:
                weights.append(0.25)
            else:
                weights.append(relation.weight)
        return max(weights) if weights else 1.0

    def role_of(self, concept: str) -> tuple[ConceptRole, ...]:
        annotation = self.concepts.get(concept)
        return annotation.roles if annotation else (ConceptRole.CONCEPT,)

    def open_loops(
        self,
        graph: Graph,
        records: Sequence[EpisodeRecord] = (),
    ) -> tuple[OpenLoop, ...]:
        """确定性检测未闭合结构，不调用大模型。"""
        evidence_concepts = {
            concept for record in records for concept in record.concepts
        }
        loops: list[OpenLoop] = []

        for concept, annotation in sorted(self.concepts.items()):
            if annotation.status == ReviewStatus.REJECTED:
                continue
            neighbor_roles = {
                role
                for neighbor in graph.neighbors(concept)
                for role in self.role_of(neighbor)
            }
            roles = set(annotation.roles)
            if ConceptRole.PRINCIPLE in roles and ConceptRole.ACTION not in neighbor_roles:
                loops.append(OpenLoop(
                    kind="principle_without_action",
                    concept=concept,
                    reason="原则尚未连接行动",
                    next_action="补充一个可执行行动或明确暂缓理由",
                ))
            if ConceptRole.RISK in roles and not neighbor_roles.intersection(
                {ConceptRole.BOUNDARY, ConceptRole.ACTION}
            ):
                loops.append(OpenLoop(
                    kind="risk_without_countermeasure",
                    concept=concept,
                    reason="风险尚未连接边界或行动",
                    next_action="补充边界、止损规则或应对行动",
                ))
            if ConceptRole.QUESTION in roles and not neighbor_roles.intersection(
                {ConceptRole.FEEDBACK, ConceptRole.ACTION}
            ):
                loops.append(OpenLoop(
                    kind="question_without_feedback",
                    concept=concept,
                    reason="问题尚未连接行动或反馈",
                    next_action="设计最小验证并记录反馈",
                ))
            if records and concept not in evidence_concepts:
                loops.append(OpenLoop(
                    kind="concept_without_evidence",
                    concept=concept,
                    reason="概念没有原始材料证据",
                    next_action="补充来源片段或标记为外部候选",
                ))

        for relation in sorted(
            self.relations.values(),
            key=lambda item: (item.source, item.target, item.kind),
        ):
            if relation.status == ReviewStatus.CANDIDATE:
                loops.append(OpenLoop(
                    kind="candidate_relation_unreviewed",
                    concept=f"{relation.source} -> {relation.target}",
                    reason="候选关系尚未经过作者确认",
                    next_action="接受、拒绝、修正或标记待验证",
                ))
        return tuple(loops)

    def to_dict(self) -> dict[str, object]:
        return {
            "concepts": [
                {
                    "concept": item.concept,
                    "roles": [role.value for role in item.roles],
                    "status": item.status.value,
                    "note": item.note,
                    "source": item.source,
                }
                for item in sorted(self.concepts.values(), key=lambda x: x.concept)
            ],
            "relations": [
                {
                    "source": item.source,
                    "target": item.target,
                    "kind": item.kind.value,
                    "status": item.status.value,
                    "note": item.note,
                    "evidence_ids": list(item.evidence_ids),
                    "weight": item.weight,
                }
                for item in sorted(
                    self.relations.values(),
                    key=lambda x: (x.source, x.target, x.kind),
                )
            ],
            "feedback": [
                {
                    "target": item.target,
                    "decision": item.decision.value,
                    "note": item.note,
                    "created_at": item.created_at,
                }
                for item in self.feedback
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object] | None) -> ThinkingState:
        if not data:
            return cls()
        state = cls()

        concepts = data.get("concepts", [])
        if isinstance(concepts, list):
            for item in concepts:
                if not isinstance(item, Mapping):
                    continue
                roles = item.get("roles", [ConceptRole.CONCEPT.value])
                state.annotate_concept(
                    str(item["concept"]),
                    roles if isinstance(roles, list) else [ConceptRole.CONCEPT.value],
                    status=ReviewStatus(str(item.get("status", "candidate"))),
                    note=str(item["note"]) if item.get("note") is not None else None,
                    source=str(item["source"]) if item.get("source") is not None else None,
                )

        relations = data.get("relations", [])
        if isinstance(relations, list):
            for item in relations:
                if not isinstance(item, Mapping):
                    continue
                evidence_ids = item.get("evidence_ids", [])
                state.annotate_relation(
                    str(item["source"]),
                    str(item["target"]),
                    RelationKind(str(item.get("kind", "related"))),
                    status=ReviewStatus(str(item.get("status", "candidate"))),
                    note=str(item["note"]) if item.get("note") is not None else None,
                    evidence_ids=(
                        [int(value) for value in evidence_ids]
                        if isinstance(evidence_ids, list)
                        else []
                    ),
                    weight=float(item.get("weight", 1.0)),
                )

        feedback_items = data.get("feedback", [])
        feedback: list[FeedbackRecord] = []
        if isinstance(feedback_items, list):
            for item in feedback_items:
                if not isinstance(item, Mapping):
                    continue
                feedback.append(FeedbackRecord(
                    target=str(item["target"]),
                    decision=FeedbackDecision(str(item["decision"])),
                    note=str(item["note"]) if item.get("note") is not None else None,
                    created_at=(
                        str(item["created_at"])
                        if item.get("created_at") is not None
                        else None
                    ),
                ))
        state.feedback = tuple(feedback)
        return state
