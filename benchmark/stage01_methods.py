"""阶段 0+1 最小实验的候选方法。

这里只放离线探针，不进入公开 API：
- evidence：概念-片段二部图 PPR，再与一阶 NPMI 做 RRF；
- aa / ra：度数折扣二跳信号，作为 related() 的第三路 RRF；
- hopfield：训练片段作模式，单线索或多线索 softmax 补全。

所有方法只读训练片段与训练图。留出片段只在评测脚本里生成真值，
不得传入本模块，否则会泄漏答案。
"""
from __future__ import annotations

import math
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from leapgraph import DiffusionParams, diffuse, related_nodes  # noqa: E402
from leapgraph.model import Graph  # noqa: E402

RRF_OFFSET = 60
RRF_NPMI_WEIGHT = 0.2
EPISODE_PREFIX = "\x00episode:"


def _ranked(scores: dict[str, float], exclude: set[str] | None = None) -> list[str]:
    exclude = exclude or set()
    return [
        node
        for node, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        if node not in exclude
    ]


def _ranks(ranking: list[str]) -> dict[str, int]:
    return {node: index + 1 for index, node in enumerate(ranking)}


def fuse_rankings(
    base_ranking: list[str],
    extra_ranking: list[str],
    extra_weight: float,
    exclude: set[str] | None = None,
) -> list[str]:
    """把候选信号作为第三路 RRF 加到现有 related() 排名上。"""
    scores: dict[str, float] = {}
    for rank, node in enumerate(base_ranking, start=1):
        scores[node] = scores.get(node, 0.0) + 1.0 / (RRF_OFFSET + rank)
    for rank, node in enumerate(extra_ranking, start=1):
        scores[node] = scores.get(node, 0.0) + extra_weight / (RRF_OFFSET + rank)
    return _ranked(scores, exclude)


class Stage01Methods:
    """在同一训练集上计算基线与三个候选信号。"""

    def __init__(self, graph: Graph, train_episodes: list[list[str]]):
        self.graph = graph
        self.episodes = [list(dict.fromkeys(episode)) for episode in train_episodes]
        self.degree = {node: len(graph.adjacency[node]) for node in graph.nodes}
        self.doc_freq: Counter[str] = Counter()
        self.concept_episodes: dict[str, list[int]] = defaultdict(list)
        for index, episode in enumerate(self.episodes):
            for concept in episode:
                self.doc_freq[concept] += 1
                self.concept_episodes[concept].append(index)
        total = max(1, len(self.episodes))
        self.idf = {
            concept: math.log((total + 1.0) / (freq + 1.0)) + 1.0
            for concept, freq in self.doc_freq.items()
        }
        self.evidence_graph = self._build_evidence_graph()

    def _build_evidence_graph(self) -> Graph:
        graph = Graph()
        for node in self.graph.nodes:
            graph.add_node(node)
        for index, episode in enumerate(self.episodes):
            episode_node = f"{EPISODE_PREFIX}{index}"
            graph.add_node(episode_node)
            length_factor = 1.0 / math.sqrt(max(1, len(episode)))
            for concept in episode:
                if concept not in self.graph.nodes:
                    continue
                weight = self.idf.get(concept, 1.0) * length_factor
                graph.add_edge(concept, episode_node, weight, 1)
        return graph

    @lru_cache(maxsize=None)
    def baseline(self, seed: str) -> list[str]:
        return list(related_nodes(self.graph, seed).ranking)

    @lru_cache(maxsize=None)
    def evidence_ranking(self, seed: str) -> list[str]:
        """概念-片段二部图 PPR + 一阶 NPMI 的 RRF 排名。"""
        result = diffuse(
            self.evidence_graph,
            seed,
            DiffusionParams(damping=0.96, tol=1e-6),
        )
        concept_ranking = [
            node
            for node in result.ranking
            if node != seed and not node.startswith(EPISODE_PREFIX)
        ]
        ppr_ranks = _ranks(concept_ranking)
        neighbors = self.graph.adjacency[seed]
        npmi_ranking = [
            node
            for node, _ in sorted(neighbors.items(), key=lambda item: (-item[1], item[0]))
            if neighbors[node] > 0
        ]
        npmi_ranks = _ranks(npmi_ranking)
        scores: dict[str, float] = {}
        for node, rank in ppr_ranks.items():
            score = 1.0 / (RRF_OFFSET + rank)
            if node in npmi_ranks:
                score += RRF_NPMI_WEIGHT / (RRF_OFFSET + npmi_ranks[node])
            scores[node] = score
        return _ranked(scores, {seed})

    @lru_cache(maxsize=None)
    def second_order_ranking(self, seed: str, kind: str) -> list[str]:
        """AA 或 RA 二跳排名；共同邻居贡献乘两条边权。"""
        if kind not in {"aa", "ra"}:
            raise ValueError(f"未知二跳信号：{kind}")
        scores: dict[str, float] = defaultdict(float)
        for middle, seed_weight in self.graph.adjacency[seed].items():
            degree = self.degree[middle]
            if degree <= 1:
                continue
            discount = 1.0 / math.log(degree) if kind == "aa" else 1.0 / degree
            for candidate, middle_weight in self.graph.adjacency[middle].items():
                if candidate == seed:
                    continue
                scores[candidate] += seed_weight * middle_weight * discount
        return _ranked(dict(scores), {seed})

    def hopfield_ranking(
        self,
        cues: list[str] | tuple[str, ...],
        beta: float = 8.0,
        hub_penalty: float = 0.15,
    ) -> list[str]:
        """Modern Hopfield 式片段模式补全。

        每个训练片段是一个模式。query 与片段的相似度是共享线索的
        IDF 和除以片段长度平方根；softmax(beta * similarity) 给片段
        权重，再把权重分给片段内概念。候选分数除以
        (1 + hub_penalty * log(1 + degree))，避免高频概念通吃。
        """
        cue_set = {cue for cue in cues if cue in self.concept_episodes}
        if not cue_set:
            return []
        episode_ids: set[int] = set()
        for cue in cue_set:
            episode_ids.update(self.concept_episodes[cue])

        similarities: dict[int, float] = {}
        for episode_id in episode_ids:
            episode = self.episodes[episode_id]
            shared = cue_set.intersection(episode)
            if not shared:
                continue
            similarities[episode_id] = sum(self.idf.get(cue, 1.0) for cue in shared) / math.sqrt(
                max(1, len(episode))
            )
        if not similarities:
            return []

        peak = max(similarities.values())
        episode_weights = {
            episode_id: math.exp(beta * (similarity - peak))
            for episode_id, similarity in similarities.items()
        }
        total_weight = sum(episode_weights.values())
        scores: dict[str, float] = defaultdict(float)
        for episode_id, weight in episode_weights.items():
            normalized = weight / total_weight
            for concept in self.episodes[episode_id]:
                if concept in cue_set or concept not in self.graph.nodes:
                    continue
                scores[concept] += normalized * self.idf.get(concept, 1.0)

        adjusted = {
            concept: score
            / (1.0 + hub_penalty * math.log1p(self.degree.get(concept, 0)))
            for concept, score in scores.items()
        }
        return _ranked(adjusted, cue_set)

    def support_episodes(self, seed: str, candidate: str, limit: int = 3) -> list[int]:
        """返回同时包含 seed 与 candidate 的训练片段编号。"""
        seed_episodes = set(self.concept_episodes.get(seed, []))
        candidate_episodes = set(self.concept_episodes.get(candidate, []))
        return sorted(seed_episodes & candidate_episodes)[:limit]

    def rankings(
        self,
        seed: str,
        extra_weight: float = 0.1,
        evidence_weight: float = 0.2,
    ) -> dict[str, list[str]]:
        base = self.baseline(seed)
        evidence = self.evidence_ranking(seed)
        aa = self.second_order_ranking(seed, "aa")
        ra = self.second_order_ranking(seed, "ra")
        hopfield = self.hopfield_ranking([seed])
        return {
            "baseline": base,
            "evidence": evidence,
            "evidence_fuse": fuse_rankings(base, evidence, evidence_weight, {seed}),
            "aa": fuse_rankings(base, aa, extra_weight, {seed}),
            "ra": fuse_rankings(base, ra, extra_weight, {seed}),
            "hopfield": fuse_rankings(base, hopfield, extra_weight, {seed}),
            "aa_raw": aa,
            "ra_raw": ra,
            "hopfield_raw": hopfield,
        }
