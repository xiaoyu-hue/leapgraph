"""应用层门面：LeapGraph 类。

只负责调用顺序与数据传递，不含算法实现，保证 CLI、Python API 共享同一套逻辑。
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from leapgraph.core.cycles import find_cycles
from leapgraph.core.evidence import EvidenceError, EvidenceIndex
from leapgraph.core.learning import learn_weights
from leapgraph.core.propagation import diffuse
from leapgraph.core.relevance import related_nodes
from leapgraph.core.walking import random_walk
from leapgraph.io.corpus import load_episode_records
from leapgraph.io.ingest import IngestParams, Tokenizer, build_episode_records
from leapgraph.io.serialize import load_graph_with_evidence, save_graph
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
    ) -> None:
        self.graph = graph
        self.params = params
        self.records = tuple(records)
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
    ) -> LeapGraph:
        """从带出处的片段记录学习语义图，并保留证据层。"""
        params = params or LearningParams()
        episodes = [list(record.concepts) for record in records]
        graph = learn_weights(episodes, params)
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
    ) -> LeapGraph:
        """从纯文本摄入、学习，并保留原文片段出处。"""
        records = build_episode_records(
            text,
            ingest_params,
            tokenizer,
            source=source,
        )
        return cls.from_records(records, params)

    @classmethod
    def from_file(
        cls, path: str | Path, params: LearningParams | None = None
    ) -> LeapGraph:
        """从经验数据文件加载并学习，保留可选证据字段。"""
        records = load_episode_records(path)
        return cls.from_records(records, params)

    def walk(self, start: str, params: WalkParams | None = None) -> WalkResult:
        """从起点执行带温度的随机游走。"""
        params = params or WalkParams()
        self._require_node(start)
        return random_walk(self.graph, start, params)

    def cycles(self, max_length: int = 6) -> list[tuple[str, ...]]:
        """枚举图中的简单环。"""
        return find_cycles(self.graph, max_length)

    def diffuse(
        self,
        seeds: str | list[str],
        params: DiffusionParams | None = None,
        backend: str | None = None,
    ) -> DiffusionResult:
        """从种子出发做个性化 PageRank，返回全图相关度排序。"""
        params = params or DiffusionParams()
        return diffuse(self.graph, seeds, params, backend)

    def related(
        self,
        seed: str,
        params: RelatedParams | None = None,
        backend: str | None = None,
        *,
        use_evidence: bool = False,
        evidence_params: EvidenceParams | None = None,
    ) -> RelatedResult:
        """查询与某个概念最相关的概念。

        默认保持 v0.10.0 的双路融合。use_evidence=True 时把证据二部图
        排名作为第三路信号；需要支撑片段时用 related_evidence()。
        """
        self._require_node(seed)
        if not use_evidence:
            return related_nodes(self.graph, seed, params, backend)
        result = self.related_evidence(seed, params, evidence_params, support_limit=0)
        return RelatedResult(
            seed=seed,
            seed_degree=len(self.graph.adjacency[seed]),
            scores=result.scores,
            ranking=result.ranking,
        )

    def related_evidence(
        self,
        seed: str,
        params: RelatedParams | None = None,
        evidence_params: EvidenceParams | None = None,
        support_limit: int = 3,
    ) -> EvidenceResult:
        """证据增强的相关概念查询，返回支撑片段。"""
        self._require_node(seed)
        return self.evidence.related(seed, params, evidence_params, support_limit)

    def complete(
        self,
        cues: str | Sequence[str],
        evidence_params: EvidenceParams | None = None,
        support_limit: int = 3,
    ) -> EvidenceResult:
        """多线索联想补全：证据图 + Hopfield 模式补全。"""
        cue_tuple = (cues,) if isinstance(cues, str) else tuple(cues)
        for cue in cue_tuple:
            self._require_node(cue)
        return self.evidence.complete(cue_tuple, evidence_params, support_limit)

    def explain(
        self,
        seed: str,
        candidate: str,
        support_limit: int = 3,
    ) -> tuple[EpisodeRecord, ...]:
        """返回同时包含 seed 与 candidate 的支撑片段。"""
        self._require_node(seed)
        self._require_node(candidate)
        return self.evidence.support((seed,), candidate, support_limit)

    def save(self, path: str | Path) -> None:
        """保存语义图、学习参数与证据片段。"""
        save_graph(self.graph, self.params, path, self.records)

    @classmethod
    def load(cls, path: str | Path) -> LeapGraph:
        """从文件加载图、学习参数与证据片段；兼容旧图文件。"""
        graph, params, records = load_graph_with_evidence(path)
        return cls(graph, params, records)

    def _require_node(self, node: str) -> None:
        if not self.graph.has_node(node):
            available = ", ".join(sorted(self.graph.nodes)) or "（空）"
            raise UnknownNodeError(f"起点 {node!r} 不在图中；可用起点: {available}")
