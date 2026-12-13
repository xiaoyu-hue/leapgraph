"""证据层：概念-片段二部图与多线索模式补全。

语义图只保留概念间权重，证据层保留原始片段。查询时把证据二部图
PPR 排名作为第三路信号融合进 related()，并为结果附上支撑片段。

2026-12-13 消融结论：
- 证据图单独替代 related() 会降低 NDCG；
- 作为权重 0.3 的第三路 RRF 信号，test NDCG 0.754 → 0.780；
- 多线索时证据图 + Hopfield 补全优于任一单独方法；
- 强行压制 hub 会显著降低共现真值 NDCG，因此默认不压制。
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from functools import lru_cache

from leapgraph.core.propagation import diffuse
from leapgraph.core.relevance import related_nodes
from leapgraph.model import (
    DiffusionParams,
    EpisodeRecord,
    EvidenceItem,
    EvidenceParams,
    EvidenceResult,
    Graph,
    LeapGraphError,
    RelatedParams,
)

RRF_OFFSET = 60
RRF_NPMI_WEIGHT = 0.2
EPISODE_PREFIX = "\x00episode:"


class EvidenceError(ValueError, LeapGraphError):
    """证据层不可用或参数非法。"""


def _ranked(scores: dict[str, float], exclude: set[str]) -> list[str]:
    return [
        node
        for node, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        if node not in exclude
    ]


def _fuse(
    base: list[str],
    extra: list[str],
    weight: float,
    exclude: set[str],
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for rank, node in enumerate(base, start=1):
        scores[node] = scores.get(node, 0.0) + 1.0 / (RRF_OFFSET + rank)
    for rank, node in enumerate(extra, start=1):
        scores[node] = scores.get(node, 0.0) + weight / (RRF_OFFSET + rank)
    return {node: score for node, score in scores.items() if node not in exclude}


class EvidenceIndex:
    """由原始片段构建的证据索引。"""

    def __init__(self, graph: Graph, records: tuple[EpisodeRecord, ...]):
        if not records:
            raise EvidenceError("证据层没有片段")
        self.graph = graph
        self.records = records
        self.degree = {node: len(graph.adjacency[node]) for node in graph.nodes}
        self.doc_freq: Counter[str] = Counter()
        self.concept_episodes: dict[str, list[int]] = defaultdict(list)
        for position, record in enumerate(records):
            for concept in dict.fromkeys(record.concepts):
                self.doc_freq[concept] += 1
                self.concept_episodes[concept].append(position)
        total = max(1, len(records))
        self.idf = {
            concept: math.log((total + 1.0) / (freq + 1.0)) + 1.0
            for concept, freq in self.doc_freq.items()
        }
        self.evidence_graph = self._build_evidence_graph()

    def _build_evidence_graph(self) -> Graph:
        graph = Graph()
        for node in self.graph.nodes:
            graph.add_node(node)
        for position, record in enumerate(self.records):
            episode_node = f"{EPISODE_PREFIX}{position}"
            graph.add_node(episode_node)
            concepts = list(dict.fromkeys(record.concepts))
            length_factor = 1.0 / math.sqrt(max(1, len(concepts)))
            for concept in concepts:
                if concept not in self.graph.nodes:
                    continue
                weight = self.idf.get(concept, 1.0) * length_factor
                graph.add_edge(concept, episode_node, weight, 1)
        return graph

    @lru_cache(maxsize=None)
    def evidence_ranking(
        self,
        seed: str,
        damping: float = 0.96,
        tol: float = 1e-6,
    ) -> tuple[str, ...]:
        """概念-片段二部图 PPR + 一阶 NPMI 的排名。"""
        result = diffuse(
            self.evidence_graph,
            seed,
            DiffusionParams(damping=damping, tol=tol),
        )
        concept_ranking = [
            node
            for node in result.ranking
            if node != seed and not node.startswith(EPISODE_PREFIX)
        ]
        neighbors = self.graph.adjacency[seed]
        npmi_ranking = [
            node
            for node, _ in sorted(
                neighbors.items(), key=lambda item: (-item[1], item[0])
            )
            if neighbors[node] > 0
        ]
        npmi_ranks = {node: rank for rank, node in enumerate(npmi_ranking, start=1)}
        scores: dict[str, float] = {}
        for rank, node in enumerate(concept_ranking, start=1):
            score = 1.0 / (RRF_OFFSET + rank)
            if node in npmi_ranks:
                score += RRF_NPMI_WEIGHT / (RRF_OFFSET + npmi_ranks[node])
            scores[node] = score
        return tuple(_ranked(scores, {seed}))

    def hopfield_ranking(
        self,
        cues: tuple[str, ...],
        beta: float = 8.0,
        hub_penalty: float = 0.15,
    ) -> tuple[str, ...]:
        """Modern Hopfield 式片段模式补全。"""
        cue_set = {cue for cue in cues if cue in self.concept_episodes}
        if not cue_set:
            return ()
        episode_ids: set[int] = set()
        for cue in cue_set:
            episode_ids.update(self.concept_episodes[cue])

        similarities: dict[int, float] = {}
        for position in episode_ids:
            concepts = list(dict.fromkeys(self.records[position].concepts))
            shared = cue_set.intersection(concepts)
            if shared:
                similarities[position] = sum(
                    self.idf.get(cue, 1.0) for cue in shared
                ) / math.sqrt(max(1, len(concepts)))
        if not similarities:
            return ()

        peak = max(similarities.values())
        weights = {
            position: math.exp(beta * (similarity - peak))
            for position, similarity in similarities.items()
        }
        total_weight = sum(weights.values())
        scores: dict[str, float] = defaultdict(float)
        for position, weight in weights.items():
            normalized = weight / total_weight
            for concept in dict.fromkeys(self.records[position].concepts):
                if concept in cue_set or concept not in self.graph.nodes:
                    continue
                scores[concept] += normalized * self.idf.get(concept, 1.0)
        adjusted = {
            concept: score
            / (1.0 + hub_penalty * math.log1p(self.degree.get(concept, 0)))
            for concept, score in scores.items()
        }
        return tuple(_ranked(adjusted, cue_set))

    def support(
        self,
        cues: tuple[str, ...],
        candidate: str,
        limit: int = 3,
    ) -> tuple[EpisodeRecord, ...]:
        """返回同时包含任一线索与候选概念的支撑片段。"""
        if limit < 0:
            raise EvidenceError("support limit 不能为负数")
        if limit == 0:
            return ()
        candidate_positions = set(self.concept_episodes.get(candidate, []))
        cue_positions: set[int] = set()
        for cue in cues:
            cue_positions.update(self.concept_episodes.get(cue, []))
        positions = sorted(candidate_positions & cue_positions)
        # 多线索时优先展示覆盖线索最多的片段，再按原顺序。
        positions.sort(
            key=lambda position: (
                -len(set(cues).intersection(self.records[position].concepts)),
                position,
            )
        )
        return tuple(self.records[position] for position in positions[:limit])

    def _result(
        self,
        cues: tuple[str, ...],
        scores: dict[str, float],
        params: EvidenceParams,
        support_limit: int,
    ) -> EvidenceResult:
        if params.hub_penalty:
            scores = {
                node: score
                / (1.0 + params.hub_penalty * math.log1p(self.degree.get(node, 0)))
                for node, score in scores.items()
            }
        ranking = _ranked(scores, set(cues))
        if ranking:
            peak = max(scores[node] for node in ranking)
            normalized = {node: scores[node] / peak for node in ranking}
        else:
            normalized = {}
        items = tuple(
            EvidenceItem(
                concept=node,
                score=normalized[node],
                support=self.support(cues, node, support_limit),
            )
            for node in ranking
        )
        return EvidenceResult(
            cues=cues,
            items=items,
            ranking=tuple(ranking),
            scores=normalized,
        )

    def related(
        self,
        seed: str,
        related_params: RelatedParams | None = None,
        params: EvidenceParams | None = None,
        support_limit: int = 3,
    ) -> EvidenceResult:
        params = params or EvidenceParams()
        _validate_params(params)
        base = list(related_nodes(self.graph, seed, related_params).ranking)
        evidence = list(self.evidence_ranking(seed, params.damping, params.tol))
        scores = _fuse(base, evidence, params.weight, {seed})
        return self._result((seed,), scores, params, support_limit)

    def complete(
        self,
        cues: tuple[str, ...],
        params: EvidenceParams | None = None,
        support_limit: int = 3,
    ) -> EvidenceResult:
        """多线索补全：证据图合并排名 + Hopfield 排名。"""
        params = params or EvidenceParams()
        _validate_params(params)
        if not cues:
            raise EvidenceError("complete 至少需要一个线索概念")
        evidence_scores: dict[str, float] = {}
        for cue in cues:
            ranking = self.evidence_ranking(cue, params.damping, params.tol)
            for rank, node in enumerate(ranking, start=1):
                if node not in cues:
                    evidence_scores[node] = evidence_scores.get(node, 0.0) + 1.0 / (
                        RRF_OFFSET + rank
                    )
        evidence_ranking = _ranked(evidence_scores, set(cues))
        hopfield_ranking = list(self.hopfield_ranking(cues))
        scores = _fuse(
            evidence_ranking,
            hopfield_ranking,
            params.hopfield_weight,
            set(cues),
        )
        return self._result(cues, scores, params, support_limit)


def _validate_params(params: EvidenceParams) -> None:
    if params.weight < 0 or params.hopfield_weight < 0 or params.hub_penalty < 0:
        raise EvidenceError("证据层权重与 hub_penalty 不能为负数")
    if not 0.0 < params.damping < 1.0:
        raise EvidenceError("damping 须在 (0, 1) 内")
    if params.tol <= 0:
        raise EvidenceError("tol 须为正数")
