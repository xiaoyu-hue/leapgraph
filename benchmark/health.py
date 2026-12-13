"""图健康度体检：不需要人工标注，每次改动建图逻辑后重跑即可发现回归。

运行：python3 benchmark/health.py [图路径] [标签]
默认图路径是 benchmark/graph.json，标签「当前」。

指标含义：
  注释污染率    注释类词的度数之和 / 全部边端点数。越低越好。
  专名覆盖率    词典收录的专名中进入图的比例。反映分词与过滤是否吞词。
  度集中度      度数最高的 1% 节点占据的边端点比例。过高说明是枢纽星形图。
  叶子占比      度数为 1 的节点比例。过高说明大量词只连了一个邻居。
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from leapgraph import LeapGraph  # noqa: E402

# 只可能来自学术注释、几乎不会在小说正文自然出现的词。
NOTE_WORDS = (
    "神话", "记载", "增刊", "据", "见", "卷", "古书", "传说", "山海经",
    "淮南子", "史记", "索隐", "注", "本纪", "原文", "篇", "文集", "古",
    "据说", "相传", "出典", "校勘",
)


def load_dict_words(path: Path | None = None) -> list[str]:
    path = path or ROOT / "userdict.txt"
    return [line.split()[0] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def audit(path: Path | str, label: str) -> dict:
    graph = LeapGraph.load(str(path)).graph
    deg = {n: len(graph.neighbors(n)) for n in graph.nodes}
    edges = len(graph.to_edges())
    vals = sorted(deg.values())

    note_deg = sum(deg.get(w, 0) for w in NOTE_WORDS)
    words = load_dict_words()
    covered = [w for w in words if w in deg]

    top_n = max(1, len(vals) // 100)
    top_share = sum(vals[-top_n:]) / max(1, sum(vals))
    leaves = sum(1 for v in vals if v == 1)

    return {
        "label": label,
        "nodes": len(vals),
        "edges": edges,
        "deg_median": st.median(vals),
        "deg_mean": round(sum(vals) / len(vals), 1),
        "deg_max": vals[-1],
        "note_pollution": round(note_deg / max(1, edges * 2), 4),
        "proper_coverage": f"{len(covered)}/{len(words)}",
        "proper_rate": round(len(covered) / len(words), 3),
        "top1pct_edge_share": round(top_share, 3),
        "leaf_rate": round(leaves / len(vals), 3),
    }


def main() -> None:
    args = sys.argv[1:]
    path, label = (Path(args[0]), args[1]) if len(args) >= 2 else (ROOT / "graph.json", "当前")
    row = audit(path, label)
    keys = ["nodes", "edges", "deg_median", "deg_mean", "deg_max",
            "note_pollution", "proper_coverage", "proper_rate",
            "top1pct_edge_share", "leaf_rate"]
    for key in keys:
        print(f"{key:<22}{row[key]}")

    # 0.12 公共语料验证后记录的基准值，用于发现回归。
    expected = {
        "nodes": 5172, "edges": 26924, "deg_median": 4, "note_pollution": 0.006,
        "proper_coverage": "78/90", "leaf_rate": 0.13,
    }
    drift = {k: {"expected": v, "actual": row[k]} for k, v in expected.items() if row[k] != v}
    if drift:
        print("\n警告：以下指标与 0.12 基准不一致（建图行为可能已回归）：")
        for key, pair in drift.items():
            print(f"  {key}: 期望 {pair['expected']} · 实际 {pair['actual']}")
        sys.exit(2)
    print("\n与 0.12 基准一致。")


if __name__ == "__main__":
    main()
