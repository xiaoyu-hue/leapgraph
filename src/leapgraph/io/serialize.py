"""图的 JSON 序列化与反序列化。

文件格式（PRD FR-05）：
    {
      "version": "0.1",
      "nodes": [...],
      "edges": [{"a": ..., "b": ..., "weight": ..., "cooccurrence": ...}],
      "params": {"smoothing": ..., "min_weight": ..., "min_cooccurrence": ...}
    }
    min_cooccurrence 为 v0.2 新增字段；旧文件缺此字段时按 1 兼容（v0.1 行为）。
"""

from __future__ import annotations

import json
from pathlib import Path

from leapgraph.model import EpisodeRecord, Graph, LeapGraphError, LearningParams
from leapgraph.thinking import ThinkingState

FORMAT_VERSION = "0.2"


class VersionMismatchError(LeapGraphError):
    """图文件主版本与当前程序不兼容。"""


def save_graph(
    graph: Graph,
    params: LearningParams,
    path: str | Path,
    records: tuple[EpisodeRecord, ...] = (),
    thinking: ThinkingState | None = None,
) -> None:
    """把图与学习参数保存为 JSON 文件。

    参数:
        graph: 待保存的图。
        params: 学习参数，一并保存以便复现。
        path: 输出文件路径。
    """
    payload = {
        "version": FORMAT_VERSION,
        "nodes": sorted(graph.nodes),
        "edges": [
            {
                "a": e.source,
                "b": e.target,
                "weight": e.weight,
                "cooccurrence": e.cooccurrence,
            }
            for e in graph.to_edges()
        ],
        "params": {
            "smoothing": params.smoothing,
            "min_weight": params.min_weight,
            "min_cooccurrence": params.min_cooccurrence,
            "max_neighbors_per_node": params.max_neighbors_per_node,
            "source_weights": dict(params.source_weights),
        },
        "episodes": [
            {
                "id": record.id,
                "concepts": list(record.concepts),
                "text": record.text,
                "source": record.source,
                "offset": record.offset,
                "source_kind": record.source_kind,
            }
            for record in records
        ],
        "thinking": thinking.to_dict() if thinking is not None else ThinkingState().to_dict(),
    }
    p = Path(path)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_graph_with_evidence(
    path: str | Path,
) -> tuple[Graph, LearningParams, tuple[EpisodeRecord, ...], ThinkingState]:
    """从 JSON 文件加载图与学习参数。

    异常:
        FileNotFoundError: 文件不存在。
        json.JSONDecodeError: 文件损坏。
        VersionMismatchError: 主版本不兼容。
        ValueError: 必需字段缺失或结构错误。
    """
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    data = json.loads(raw)

    if not isinstance(data, dict):
        raise ValueError("图文件顶层必须是对象")

    version = data.get("version")
    if not isinstance(version, str):
        raise ValueError("图文件缺少 version 字段")
    # 主版本（第一段）必须一致
    if version.split(".")[0] != FORMAT_VERSION.split(".")[0]:
        raise VersionMismatchError(
            f"图文件版本 {version} 与当前程序支持的 {FORMAT_VERSION} 不兼容"
        )

    graph = Graph()
    for node in data.get("nodes", []):
        graph.add_node(node)
    for edge in data.get("edges", []):
        graph.add_edge(
            edge["a"], edge["b"], float(edge["weight"]), int(edge["cooccurrence"])
        )

    params_data = data.get("params", {})
    params = LearningParams(
        smoothing=bool(params_data.get("smoothing", True)),
        min_weight=float(params_data.get("min_weight", 0.0)),
        # v0.1 文件无此字段；其旧行为等价于不过滤（下限 1）
        min_cooccurrence=int(params_data.get("min_cooccurrence", 1)),
        max_neighbors_per_node=(
            int(params_data["max_neighbors_per_node"])
            if params_data.get("max_neighbors_per_node") is not None
            else None
        ),
        source_weights={
            str(kind): float(weight)
            for kind, weight in params_data.get("source_weights", {}).items()
        },
    )
    records: list[EpisodeRecord] = []
    for index, item in enumerate(data.get("episodes", [])):
        if not isinstance(item, dict) or not isinstance(item.get("concepts"), list):
            raise ValueError("图文件 episodes 结构错误")
        concepts = tuple(str(concept) for concept in item["concepts"])
        if not concepts:
            continue
        records.append(
            EpisodeRecord(
                id=int(item.get("id", index)),
                concepts=concepts,
                text=item.get("text"),
                source=item.get("source"),
                offset=item.get("offset"),
                source_kind=item.get("source_kind"),
            )
        )
    thinking_data = data.get("thinking")
    thinking = ThinkingState.from_dict(
        thinking_data if isinstance(thinking_data, dict) else None
    )
    return graph, params, tuple(records), thinking


def load_graph(path: str | Path) -> tuple[Graph, LearningParams]:
    """兼容旧接口：只返回图与学习参数，忽略证据片段。"""
    graph, params, _records, _thinking = load_graph_with_evidence(path)
    return graph, params
