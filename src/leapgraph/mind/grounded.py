"""把六算子接地到个人图、证据层与作者反馈。

大模型在这里不是作者，也不是事实来源。它只能在作者材料、概念关系、
思维角色和已确认判断的约束下提出候选结构。候选回写时状态永远是
candidate，必须经作者反馈后才能成为 confirmed。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

from leapgraph.thinking import RelationAnnotation, RelationKind, ReviewStatus

from . import operators
from .llm import LLMClient
from .orchestrator import MindMap, think

if TYPE_CHECKING:
    from leapgraph.service import LeapGraph


@dataclass(frozen=True, slots=True)
class GroundedContext:
    """一次六算子运行所依据的个人图上下文。"""

    seed: str
    related: tuple[tuple[str, float], ...]
    evidence: tuple[tuple[int, str, str | None], ...]
    roles: tuple[str, ...]
    confirmed_relations: tuple[str, ...]
    candidate_relations: tuple[str, ...]
    feedback: tuple[str, ...]
    open_loops: tuple[str, ...]

    def render(self) -> str:
        lines = [
            "作者个人图上下文（这是约束，不是让你自由发挥的素材）：",
            f"- 种子概念：{self.seed}",
            f"- 作者标注角色：{'、'.join(self.roles) if self.roles else '未标注'}",
        ]
        if self.related:
            lines.append(
                "- 个人图相关概念："
                + "、".join(f"{name}({score:.3f})" for name, score in self.related)
            )
        if self.evidence:
            lines.append("- 原始证据片段：")
            for record_id, text, source in self.evidence:
                source_text = f" 来源={source}" if source else ""
                lines.append(f"  [证据 {record_id}{source_text}] {text}")
        if self.confirmed_relations:
            lines.append("- 作者已确认关系：" + "；".join(self.confirmed_relations))
        if self.candidate_relations:
            lines.append("- 尚未确认的候选关系：" + "；".join(self.candidate_relations))
        if self.feedback:
            lines.append("- 作者近期反馈：" + "；".join(self.feedback))
        if self.open_loops:
            lines.append("- 未闭合结构：" + "；".join(self.open_loops))
        lines.extend([
            "约束：优先使用上述作者材料与关系；没有证据时明确保持候选性质；",
            "不得把模型推测写成作者已经确认的判断；不得编造证据编号或来源。",
        ])
        return "\n".join(lines) + "\n"


def build_grounded_context(
    graph: LeapGraph,
    seed: str,
    *,
    top_k: int = 10,
    evidence_limit: int = 5,
    feedback_limit: int = 10,
) -> GroundedContext:
    """从个人图构建确定性上下文，不调用大模型。"""
    if seed not in graph.graph.nodes:
        raise ValueError(f"种子概念不在个人图中：{seed}")

    if graph.records:
        evidence_result = graph.related_evidence(
            seed, support_limit=evidence_limit
        )
        related = tuple(
            (item.concept, item.score) for item in evidence_result.top(top_k)
        )
        evidence_map: dict[int, tuple[int, str, str | None]] = {}
        for item in evidence_result.top(top_k):
            for record in item.support:
                evidence_map[record.id] = (
                    record.id,
                    record.text or "、".join(record.concepts),
                    record.source,
                )
        evidence = tuple(evidence_map[key] for key in sorted(evidence_map))[
            :evidence_limit
        ]
    else:
        related = graph.related(seed).top(top_k)
        evidence = ()

    confirmed: list[str] = []
    candidates: list[str] = []
    for relation in graph.thinking.relations.values():
        if seed not in {relation.source, relation.target}:
            continue
        label = (
            f"{relation.source} -{relation.kind.value}-> {relation.target}"
        )
        if relation.status == ReviewStatus.CONFIRMED:
            confirmed.append(label)
        elif relation.status in {ReviewStatus.CANDIDATE, ReviewStatus.PENDING}:
            candidates.append(label)

    feedback = tuple(
        f"{item.target}:{item.decision.value}"
        + (f"({item.note})" if item.note else "")
        for item in graph.thinking.feedback[-feedback_limit:]
        if seed in item.target
    )
    open_loops = tuple(
        f"{loop.concept}:{loop.reason}"
        for loop in graph.open_loops()
        if seed in loop.concept
    )
    return GroundedContext(
        seed=seed,
        related=related,
        evidence=evidence,
        roles=tuple(role.value for role in graph.thinking.role_of(seed)),
        confirmed_relations=tuple(sorted(confirmed)),
        candidate_relations=tuple(sorted(candidates)),
        feedback=feedback,
        open_loops=open_loops,
    )


def think_grounded(
    client: LLMClient,
    graph: LeapGraph,
    seed: str,
    *,
    include_cycle: str | None = None,
    expand_depth: int = 0,
    max_branches: int = 3,
    max_workers: int = 3,
    verbose: bool = False,
) -> MindMap:
    """在个人图与证据约束下运行六算子。

    未显式给闭环时，自动选择个人图中包含种子的最短闭环；没有闭环则
    跳过闭环算子，不让大模型编造环结构。
    """
    context = build_grounded_context(graph, seed)
    cycle = include_cycle
    if cycle is None:
        cycles = [item for item in graph.cycles(max_length=6) if seed in item]
        if cycles:
            shortest = min(cycles, key=lambda item: (len(item), item))
            start = shortest.index(seed)
            ordered = shortest[start:] + shortest[:start]
            cycle = "→".join(ordered)
    return think(
        client,
        seed,
        include_cycle=cycle,
        expand_depth=expand_depth,
        max_branches=max_branches,
        max_workers=max_workers,
        verbose=verbose,
        context=context.render(),
    )


def candidate_relations_from_mindmap(
    graph: LeapGraph,
    mindmap: MindMap,
) -> tuple[RelationAnnotation, ...]:
    """把六算子结果转成候选关系，不写回图。

    只保留个人图中已存在的概念，避免大模型新造词直接进入作者图。
    """
    seed = mindmap.seed
    candidates: dict[str, RelationAnnotation] = {}
    for key in ("diverge", "layer"):
        result = mindmap.results.get(key)
        if result is None or not result.complete:
            continue
        for concept in operators.collect_items(result):
            if concept == seed or concept not in graph.graph.nodes:
                continue
            candidates[concept] = RelationAnnotation(
                source=seed,
                target=concept,
                kind=RelationKind.RELATED,
                status=ReviewStatus.CANDIDATE,
                note=f"六算子 {key} 提出，等待作者确认",
            )
    return tuple(candidates[key] for key in sorted(candidates))


def apply_candidate_relations(
    graph: LeapGraph,
    mindmap: MindMap,
) -> tuple[RelationAnnotation, ...]:
    """把候选关系写入思维状态，状态严格保持 candidate。"""
    applied: list[RelationAnnotation] = []
    for candidate in candidate_relations_from_mindmap(graph, mindmap):
        existing = graph.thinking.relations.get(
            (candidate.source, candidate.target, candidate.kind)
        )
        if existing is not None and existing.status == ReviewStatus.CONFIRMED:
            continue
        applied.append(graph.annotate_relation(
            candidate.source,
            candidate.target,
            candidate.kind,
            status=ReviewStatus.CANDIDATE,
            note=candidate.note,
            evidence_ids=candidate.evidence_ids,
        ))
    return tuple(applied)
