"""应用层门面：LeapGraph 类。

只负责调用顺序与数据传递，不含算法实现，保证 CLI、Python API 共享同一套逻辑。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from leapgraph.core.cycles import find_cycles
from leapgraph.core.evidence import EvidenceError, EvidenceIndex
from leapgraph.core.learning import learn_weights
from leapgraph.core.propagation import diffuse
from leapgraph.core.relevance import related_nodes
from leapgraph.core.walking import random_walk
from leapgraph.io.corpus import load_episode_records
from leapgraph.io.ingest import (
    IngestParams,
    Tokenizer,
    build_episode_records,
    normalize_aliases,
)
from leapgraph.io.serialize import load_graph_with_evidence, save_graph
from leapgraph.profiles import MaterialProfile, ProfileName, resolve_material_profile
from leapgraph.thinking import (
    ConceptAnnotation,
    ConceptRole,
    FeedbackDecision,
    FeedbackImportResult,
    FeedbackRecord,
    OpenLoop,
    RelationAnnotation,
    RelationKind,
    ReviewStatus,
    ThinkingState,
)
from leapgraph.model import (
    DiffusionParams,
    DiffusionResult,
    EpisodeRecord,
    EvidenceParams,
    EvidenceResult,
    Graph,
    LeapGraphError,
    LearningParams,
    RelatedParams,
    RelatedResult,
    WalkParams,
    WalkResult,
)


class UnknownNodeError(ValueError, LeapGraphError):
    """起点不在图中。"""


class LeapGraph:
    """联想图门面：学习、证据查询、跳跃、闭环、保存的统一入口。"""

    def __init__(
        self,
        graph: Graph,
        params: LearningParams,
        records: Sequence[EpisodeRecord] = (),
        thinking: ThinkingState | None = None,
    ) -> None:
        self.graph = graph
        self.params = params
        self.records = tuple(records)
        self.thinking = thinking or ThinkingState()
        self._evidence: EvidenceIndex | None = None

    @property
    def evidence(self) -> EvidenceIndex:
        """证据索引；旧图文件没有片段时抛 EvidenceError。"""
        if self._evidence is None:
            if not self.records:
                raise EvidenceError(
                    "当前图没有证据片段；请用 from_episodes、from_text 或新版图文件重建"
                )
            self._evidence = EvidenceIndex(self.graph, self.records)
        return self._evidence

    @classmethod
    def from_records(
        cls,
        records: Sequence[EpisodeRecord],
        params: LearningParams | None = None,
        *,
        aliases: Mapping[str, str] | None = None,
    ) -> LeapGraph:
        """从带出处的片段记录学习语义图，并保留证据层。"""
        params = params or LearningParams()
        if aliases:
            records = tuple(
                EpisodeRecord(
                    id=record.id,
                    concepts=normalize_aliases(record.concepts, aliases),
                    text=record.text,
                    source=record.source,
                    offset=record.offset,
                    source_kind=record.source_kind,
                )
                for record in records
            )
        episodes = [list(record.concepts) for record in records]
        weights = [
            float(params.source_weights.get(record.source_kind or "", 1.0))
            for record in records
        ]
        if any(weight <= 0 for weight in weights):
            raise ValueError("source_weights 必须全部为正数")
        graph = learn_weights(episodes, params, weights)
        return cls(graph, params, tuple(records))

    @classmethod
    def from_episodes(
        cls,
        episodes: list[list[str]],
        params: LearningParams | None = None,
        *,
        episode_texts: Sequence[str | None] | None = None,
        episode_sources: Sequence[str | None] | None = None,
        store_evidence: bool = True,
    ) -> LeapGraph:
        """从经验片段学习出图；默认保留片段作为证据层。"""
        params = params or LearningParams()
        if episode_texts is not None and len(episode_texts) != len(episodes):
            raise ValueError("episode_texts 长度必须与 episodes 一致")
        if episode_sources is not None and len(episode_sources) != len(episodes):
            raise ValueError("episode_sources 长度必须与 episodes 一致")
        records: tuple[EpisodeRecord, ...] = ()
        if store_evidence:
            records = tuple(
                EpisodeRecord(
                    id=index,
                    concepts=tuple(episode),
                    text=episode_texts[index] if episode_texts else None,
                    source=episode_sources[index] if episode_sources else None,
                )
                for index, episode in enumerate(episodes)
            )
        graph = learn_weights(episodes, params)
        return cls(graph, params, records)

    @classmethod
    def from_text(
        cls,
        text: str,
        params: LearningParams | None = None,
        ingest_params: IngestParams | None = None,
        tokenizer: Tokenizer | None = None,
        source: str | None = None,
        *,
        profile: ProfileName | MaterialProfile | None = None,
        protected_terms: Sequence[str] = (),
        aliases: Mapping[str, str] | None = None,
        source_kind: str | None = None,
    ) -> LeapGraph:
        """从纯文本摄入、学习，并保留原文片段出处。

        profile 提供可复现的材料规模参数组合；显式传入的 params 与
        ingest_params 优先于 profile。protected_terms 是材料所有者声明的
        完整概念，库不内置个人词表。
        """
        resolved = resolve_material_profile(
            profile, protected_terms=protected_terms
        )
        if resolved is not None:
            ingest_params = ingest_params or resolved.ingest_params
            params = params or resolved.learning_params
            if aliases:
                ingest_params = IngestParams(
                    unit=ingest_params.unit,
                    min_length=ingest_params.min_length,
                    use_pos=ingest_params.use_pos,
                    max_terms=ingest_params.max_terms,
                    stopwords=ingest_params.stopwords,
                    userdict=ingest_params.userdict,
                    strip_appendix=ingest_params.strip_appendix,
                    normalize_script=ingest_params.normalize_script,
                    hmm=ingest_params.hmm,
                    protected_terms=ingest_params.protected_terms,
                    aliases={**ingest_params.aliases, **aliases},
                )
        elif protected_terms:
            base_ingest = ingest_params or IngestParams()
            ingest_params = IngestParams(
                unit=base_ingest.unit,
                min_length=base_ingest.min_length,
                use_pos=base_ingest.use_pos,
                max_terms=base_ingest.max_terms,
                stopwords=base_ingest.stopwords,
                userdict=base_ingest.userdict,
                strip_appendix=base_ingest.strip_appendix,
                normalize_script=base_ingest.normalize_script,
                hmm=base_ingest.hmm,
                protected_terms=base_ingest.protected_terms
                | frozenset(protected_terms),
                aliases={**base_ingest.aliases, **(aliases or {})},
            )
        elif aliases:
            base_ingest = ingest_params or IngestParams()
            ingest_params = IngestParams(
                unit=base_ingest.unit,
                min_length=base_ingest.min_length,
                use_pos=base_ingest.use_pos,
                max_terms=base_ingest.max_terms,
                stopwords=base_ingest.stopwords,
                userdict=base_ingest.userdict,
                strip_appendix=base_ingest.strip_appendix,
                normalize_script=base_ingest.normalize_script,
                hmm=base_ingest.hmm,
                protected_terms=base_ingest.protected_terms,
                aliases={**base_ingest.aliases, **aliases},
            )
        records = build_episode_records(
            text,
            ingest_params,
            tokenizer,
            source=source,
            source_kind=source_kind,
        )
        return cls.from_records(records, params)

    @classmethod
    def from_file(
        cls, path: str | Path, params: LearningParams | None = None
    ) -> LeapGraph:
        """从经验数据文件加载并学习，保留可选证据字段。"""
        records = load_episode_records(path)
        return cls.from_records(records, params)

    def source_view(
        self,
        include: Iterable[str] | None = None,
        exclude: Iterable[str] | None = None,
    ) -> LeapGraph:
        """返回只包含指定来源层的查询视图，不修改原图。

        include 与 exclude 不能同时使用。视图从原始证据片段重新学习，
        因此被排除来源独有的概念和边不会进入结果；作者反馈与思维
        标注会保留。没有证据片段的旧图不能建立来源视图。
        """
        if include is not None and exclude is not None:
            raise ValueError("include 与 exclude 不能同时使用")
        if not self.records:
            raise EvidenceError("当前图没有证据片段，不能建立来源视图")
        include_set = set(include) if include is not None else None
        exclude_set = set(exclude or ())
        records = tuple(
            record for record in self.records
            if (include_set is None or (record.source_kind or "unspecified") in include_set)
            and (record.source_kind or "unspecified") not in exclude_set
        )
        if not records:
            raise ValueError("来源视图为空：没有符合条件的证据片段")
        view = LeapGraph.from_records(records, self.params)
        view.thinking = ThinkingState.from_dict(self.thinking.to_dict())
        return view

    def _feedback_graph(self):
        if not self.thinking.relations:
            return self.graph
        from leapgraph.model import Graph
        graph = Graph()
        for node in self.graph.nodes:
            graph.add_node(node)
        for edge in self.graph.to_edges():
            weight = min(1.0, edge.weight * self.thinking.relation_weight(edge.source, edge.target))
            graph.add_edge(edge.source, edge.target, weight, edge.cooccurrence)
        return graph

    def walk(
        self,
        start: str,
        params: WalkParams | None = None,
        *,
        include_sources: Iterable[str] | None = None,
        exclude_sources: Iterable[str] | None = None,
    ) -> WalkResult:
        """从起点执行带温度的随机游走；反馈权重会影响候选概率。"""
        params = params or WalkParams()
        if include_sources is not None or exclude_sources is not None:
            return self.source_view(include_sources, exclude_sources).walk(start, params)
        self._require_node(start)
        return random_walk(self._feedback_graph(), start, params)

    def cycles(
        self,
        max_length: int = 6,
        *,
        include_sources: Iterable[str] | None = None,
        exclude_sources: Iterable[str] | None = None,
    ) -> list[tuple[str, ...]]:
        """枚举图中的简单环；可只看指定来源层构成的环。"""
        if include_sources is not None or exclude_sources is not None:
            return self.source_view(include_sources, exclude_sources).cycles(max_length)
        return find_cycles(self.graph, max_length)

    def diffuse(
        self,
        seeds: str | list[str],
        params: DiffusionParams | None = None,
        backend: str | None = None,
        *,
        include_sources: Iterable[str] | None = None,
        exclude_sources: Iterable[str] | None = None,
    ) -> DiffusionResult:
        """从种子出发做个性化 PageRank，返回全图相关度排序。"""
        if include_sources is not None or exclude_sources is not None:
            return self.source_view(include_sources, exclude_sources).diffuse(seeds, params, backend)
        params = params or DiffusionParams()
        return diffuse(self._feedback_graph(), seeds, params, backend)

    def related(
        self,
        seed: str,
        params: RelatedParams | None = None,
        backend: str | None = None,
        *,
        use_evidence: bool = False,
        evidence_params: EvidenceParams | None = None,
        include_sources: Iterable[str] | None = None,
        exclude_sources: Iterable[str] | None = None,
    ) -> RelatedResult:
        """查询与某个概念最相关的概念。

        默认保持 v0.10.0 的双路融合。use_evidence=True 时把证据二部图
        排名作为第三路信号；需要支撑片段时用 related_evidence()。
        """
        if include_sources is not None or exclude_sources is not None:
            return self.source_view(include_sources, exclude_sources).related(
                seed, params, backend,
                use_evidence=use_evidence, evidence_params=evidence_params,
            )
        self._require_node(seed)
        if not use_evidence:
            result = related_nodes(self._feedback_graph(), seed, params, backend)
            scores = {
                node: score * self.thinking.relation_weight(seed, node)
                for node, score in result.scores.items()
            }
            if scores:
                top = max(scores.values())
                scores = {node: score / top for node, score in scores.items()}
            ranking = tuple(sorted(scores, key=lambda n: (-scores[n], n)))
            return RelatedResult(seed=seed, seed_degree=result.seed_degree, scores=scores, ranking=ranking)
        evidence_result = self.related_evidence(seed, params, evidence_params, support_limit=0)
        return RelatedResult(
            seed=seed,
            seed_degree=len(self.graph.adjacency[seed]),
            scores=evidence_result.scores,
            ranking=evidence_result.ranking,
        )

    def related_evidence(
        self,
        seed: str,
        params: RelatedParams | None = None,
        evidence_params: EvidenceParams | None = None,
        support_limit: int = 3,
        *,
        include_sources: Iterable[str] | None = None,
        exclude_sources: Iterable[str] | None = None,
    ) -> EvidenceResult:
        """证据增强的相关概念查询，返回支撑片段。"""
        if include_sources is not None or exclude_sources is not None:
            return self.source_view(include_sources, exclude_sources).related_evidence(seed, params, evidence_params, support_limit)
        self._require_node(seed)
        return self.evidence.related(seed, params, evidence_params, support_limit)

    def complete(
        self,
        cues: str | Sequence[str],
        evidence_params: EvidenceParams | None = None,
        support_limit: int = 3,
        *,
        include_sources: Iterable[str] | None = None,
        exclude_sources: Iterable[str] | None = None,
    ) -> EvidenceResult:
        """多线索联想补全：证据图 + Hopfield 模式补全。"""
        if include_sources is not None or exclude_sources is not None:
            return self.source_view(include_sources, exclude_sources).complete(cues, evidence_params, support_limit)
        cue_tuple = (cues,) if isinstance(cues, str) else tuple(cues)
        for cue in cue_tuple:
            self._require_node(cue)
        return self.evidence.complete(cue_tuple, evidence_params, support_limit)

    def source_summary(self) -> dict[str, dict[str, int]]:
        """按来源分层汇总片段数与概念数，避免不同材料混成一团。"""
        counts: dict[str, int] = {}
        concepts_by_kind: dict[str, set[str]] = {}
        for record in self.records:
            kind = record.source_kind or "unspecified"
            counts[kind] = counts.get(kind, 0) + 1
            concepts_by_kind.setdefault(kind, set()).update(record.concepts)
        return {
            kind: {
                "records": counts[kind],
                "concepts": len(concepts_by_kind[kind]),
            }
            for kind in sorted(counts)
        }

    def records_by_source_kind(
        self, source_kind: str
    ) -> tuple[EpisodeRecord, ...]:
        """只取某一来源层的证据片段。"""
        return tuple(
            record for record in self.records if record.source_kind == source_kind
        )

    def explain(
        self,
        seed: str,
        candidate: str,
        support_limit: int = 3,
        *,
        include_sources: Iterable[str] | None = None,
        exclude_sources: Iterable[str] | None = None,
    ) -> tuple[EpisodeRecord, ...]:
        """返回同时包含 seed 与 candidate 的支撑片段。"""
        if include_sources is not None or exclude_sources is not None:
            return self.source_view(include_sources, exclude_sources).explain(seed, candidate, support_limit)
        self._require_node(seed)
        self._require_node(candidate)
        return self.evidence.support((seed,), candidate, support_limit)

    def annotate_concept(
        self,
        concept: str,
        roles: Iterable[ConceptRole | str],
        *,
        status: ReviewStatus | str = ReviewStatus.CONFIRMED,
        note: str | None = None,
        source: str | None = None,
    ) -> ConceptAnnotation:
        """标注概念在作者思维中的角色。"""
        self._require_node(concept)
        return self.thinking.annotate_concept(
            concept, roles, status=status, note=note, source=source
        )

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
        """标注关系类型与确认状态；候选关系不自动成为作者判断。"""
        self._require_node(source)
        self._require_node(target)
        return self.thinking.annotate_relation(
            source,
            target,
            kind,
            status=status,
            note=note,
            evidence_ids=evidence_ids,
            weight=weight,
        )

    def record_feedback(
        self,
        target: str,
        decision: FeedbackDecision | str,
        *,
        note: str | None = None,
        created_at: str | None = None,
    ) -> FeedbackRecord:
        """记录作者反馈，并同步概念或关系的确认状态。"""
        return self.thinking.record_feedback(
            target, decision, note=note, created_at=created_at
        )

    def import_feedback(
        self, items: Iterable[Mapping[str, object]]
    ) -> FeedbackImportResult:
        """导入作者反馈，更新作者确认状态。

        概念或关系尚无标注时会先建立 candidate 标注，再应用作者反馈；
        完全相同的反馈记录只导入一次。未知概念直接报错，避免外部文件
        把新词静默写进作者图。
        """
        imported = 0
        skipped = 0
        created_concepts = 0
        created_relations = 0
        existing = {
            (item.target, item.decision, item.note, item.created_at)
            for item in self.thinking.feedback
        }
        for item in items:
            target = str(item.get("target", "")).strip()
            if not target:
                raise ValueError("反馈记录缺少 target")
            decision = FeedbackDecision(str(item.get("decision", "")))
            note = str(item["note"]) if item.get("note") is not None else None
            created_at = (
                str(item["created_at"])
                if item.get("created_at") is not None
                else None
            )
            key = (target, decision, note, created_at)
            if key in existing:
                skipped += 1
                continue

            if "->" in target:
                source, relation_target = [
                    part.strip() for part in target.split("->", 1)
                ]
                self._require_node(source)
                self._require_node(relation_target)
                has_relation = any(
                    relation.source == source
                    and relation.target == relation_target
                    for relation in self.thinking.relations.values()
                )
                if not has_relation:
                    self.annotate_relation(
                        source,
                        relation_target,
                        RelationKind.RELATED,
                        status=ReviewStatus.CANDIDATE,
                        note="反馈导入时建立的候选关系",
                    )
                    created_relations += 1
                target = f"{source} -> {relation_target}"
                key = (target, decision, note, created_at)
                if key in existing:
                    skipped += 1
                    continue
            else:
                self._require_node(target)
                if target not in self.thinking.concepts:
                    self.annotate_concept(
                        target,
                        [ConceptRole.CONCEPT],
                        status=ReviewStatus.CANDIDATE,
                        note="反馈导入时建立的概念标注",
                    )
                    created_concepts += 1

            self.record_feedback(
                target, decision, note=note, created_at=created_at
            )
            existing.add(key)
            imported += 1
        return FeedbackImportResult(
            imported=imported,
            skipped_duplicates=skipped,
            created_concepts=created_concepts,
            created_relations=created_relations,
        )

    def import_feedback_file(self, path: str | Path) -> FeedbackImportResult:
        """从 JSON 文件导入作者反馈。"""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            items = data.get("feedback")
        else:
            items = data
        if not isinstance(items, list) or not all(
            isinstance(item, dict) for item in items
        ):
            raise ValueError("反馈文件格式错误：需要 feedback 数组")
        return self.import_feedback(items)

    def import_auto_labels(self, items: Iterable[Mapping[str, object]]) -> int:
        """导入自动预标注为待验证关系权重，不写成作者确认。"""
        weights = {"相关": 1.5, "相似": 1.4, "意外但有用": 1.6, "待验证": 0.85, "无用": 0.25}
        count = 0
        for item in items:
            seed = str(item.get("seed", "")).strip()
            candidate = str(item.get("candidate", "")).strip()
            label = str(item.get("auto_label") or item.get("label") or "").strip()
            if label not in weights:
                raise ValueError(f"未知自动标注标签: {label!r}")
            self._require_node(seed)
            self._require_node(candidate)
            self.annotate_relation(
                seed, candidate, RelationKind.RELATED,
                status=ReviewStatus.PENDING,
                note=f"auto_label={label}; confidence={item.get('confidence', '')}; {item.get('reasons', '')}",
                weight=weights[label],
            )
            count += 1
        return count

    def open_loops(
        self,
        *,
        include_sources: Iterable[str] | None = None,
        exclude_sources: Iterable[str] | None = None,
    ) -> tuple[OpenLoop, ...]:
        """检测原则无行动、风险无对策、问题无反馈等未闭合结构。

        指定来源层时，只用该视图的图与证据片段判断；思维标注保留，
        因此只在被排除来源中得到支撑的结构会在视图中显现为未闭合。
        """
        if include_sources is not None or exclude_sources is not None:
            return self.source_view(include_sources, exclude_sources).open_loops()
        return self.thinking.open_loops(self.graph, self.records)

    def save(self, path: str | Path) -> None:
        """保存语义图、学习参数、证据片段与思维状态。"""
        save_graph(self.graph, self.params, path, self.records, self.thinking)

    @classmethod
    def load(cls, path: str | Path) -> LeapGraph:
        """从文件加载图、学习参数、证据片段与思维状态；兼容旧图文件。"""
        graph, params, records, thinking = load_graph_with_evidence(path)
        return cls(graph, params, records, thinking)

    def _require_node(self, node: str) -> None:
        if not self.graph.has_node(node):
            available = ", ".join(sorted(self.graph.nodes)) or "（空）"
            raise UnknownNodeError(f"起点 {node!r} 不在图中；可用起点: {available}")
