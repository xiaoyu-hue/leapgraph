"""阶段 0+1 最小实验：证据图、AA/RA、Hopfield 多线索补全。

协议：
- 偶数片段训练，奇数片段留出；候选方法只看训练片段。
- T3 种子按名称哈希分 dev/test，额外信号权重只在 dev 上选。
- 主指标 NDCG@10；同时报 P@10、Recall@10、MRR、Hub@10、
  非邻居 Recall@10、覆盖率、平均词频与单查询延迟。
- 多线索任务从留出片段遮住目标概念，用其余概念补全。

用法：
    python3 benchmark/stage01_eval.py
    python3 benchmark/stage01_eval.py --json out.json --quick
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "src"))

from eval_auto import build_cases, cooccurrence, split_episodes  # noqa: E402
from stage01_methods import Stage01Methods, fuse_rankings  # noqa: E402

from leapgraph import LearningParams, learn_weights  # noqa: E402

K = 10
METHODS = ["baseline", "evidence", "evidence_fuse", "aa", "ra", "hopfield"]
NAMES = {
    "baseline": "现版 related",
    "evidence": "证据二部图",
    "evidence_fuse": "现版+证据图",
    "aa": "现版+AA",
    "ra": "现版+RA",
    "hopfield": "现版+Hopfield",
    "frequency": "词频基线",
}
BOOT = 2000
RNG = random.Random(20261213)


def ndcg(top: list[str], grades: dict[str, float]) -> float:
    dcg = sum(
        grades.get(node, 0.0) / math.log2(index + 2)
        for index, node in enumerate(top[:K])
    )
    ideal = sorted(grades.values(), reverse=True)[:K]
    idcg = sum(grade / math.log2(index + 2) for index, grade in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def score_case(
    top: list[str],
    grades: dict[str, float],
    neighbors: set[str],
    hub_set: set[str],
    frequency: Counter[str],
) -> dict[str, float]:
    top = top[:K]
    positives = set(grades)
    hits = [node in positives for node in top]
    non_neighbor_positives = positives - neighbors
    non_neighbor_hits = sum(node in non_neighbor_positives for node in top)
    return {
        "ndcg": ndcg(top, grades),
        "p10": sum(hits) / K,
        "recall10": sum(hits) / len(positives) if positives else 0.0,
        "mrr": next((1.0 / (i + 1) for i, hit in enumerate(hits) if hit), 0.0),
        "hub10": sum(node in hub_set for node in top) / K,
        "non_neighbor_recall10": (
            non_neighbor_hits / len(non_neighbor_positives)
            if non_neighbor_positives
            else 0.0
        ),
        "has_non_neighbor_positive": 1.0 if non_neighbor_positives else 0.0,
        "coverage": 1.0 if top else 0.0,
        "avg_frequency": mean([frequency[node] for node in top]) if top else 0.0,
    }


def summarize(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = [
        "ndcg", "p10", "recall10", "mrr", "hub10", "coverage", "avg_frequency",
    ]
    result = {key: mean(row[key] for row in rows) for key in keys}
    non_neighbor_rows = [row for row in rows if row["has_non_neighbor_positive"]]
    result["non_neighbor_recall10"] = (
        mean(row["non_neighbor_recall10"] for row in non_neighbor_rows)
        if non_neighbor_rows
        else 0.0
    )
    result["non_neighbor_cases"] = float(len(non_neighbor_rows))
    return result


def bootstrap_diff(values: list[float]) -> tuple[float, float]:
    if len(values) < 2:
        return (0.0, 0.0)
    means = []
    for _ in range(BOOT):
        means.append(mean(values[RNG.randrange(len(values))] for _ in values))
    means.sort()
    return means[int(BOOT * 0.025)], means[int(BOOT * 0.975)]


def split_name(seed: str) -> str:
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return "dev" if digest[0] % 2 == 0 else "test"


def evaluate_cases(
    methods: Stage01Methods,
    cases: list[dict],
    extra_weight: float,
    evidence_weight: float = 0.2,
):
    graph = methods.graph
    degree = methods.degree
    hub_set = set(sorted(degree, key=lambda n: -degree[n])[: max(1, len(degree) // 100)])
    frequency = methods.doc_freq
    frequency_ranking = sorted(graph.nodes, key=lambda n: (-frequency[n], n))

    rows: dict[str, list[dict[str, float]]] = {method: [] for method in METHODS + ["frequency"]}
    latencies: dict[str, list[float]] = {method: [] for method in METHODS}
    evidence_support: list[float] = []

    for case in cases:
        seed = case["seed"]
        positives = case["positives"]
        neighbors = set(graph.adjacency[seed])
        grades = {node: 2.0 if node in neighbors else 1.0 for node in positives}

        started = time.perf_counter()
        rankings = methods.rankings(
            seed,
            extra_weight=extra_weight,
            evidence_weight=evidence_weight,
        )
        elapsed = time.perf_counter() - started
        # rankings() 一次算全部方法；延迟只作量级参考，平均分摊到五种方法。
        for method in METHODS:
            latencies[method].append(elapsed / len(METHODS) * 1000.0)
            rows[method].append(
                score_case(rankings[method], grades, neighbors, hub_set, frequency)
            )
        rows["frequency"].append(
            score_case(
                [node for node in frequency_ranking if node != seed],
                grades,
                neighbors,
                hub_set,
                frequency,
            )
        )
        top_evidence = rankings["evidence"][:K]
        evidence_support.append(
            mean(
                1.0 if methods.support_episodes(seed, candidate) else 0.0
                for candidate in top_evidence
            )
            if top_evidence
            else 0.0
        )

    summary = {method: summarize(rows[method]) for method in rows}
    for method in METHODS:
        summary[method]["latency_ms"] = mean(latencies[method]) if latencies[method] else 0.0
    summary["evidence"]["direct_support_rate"] = (
        mean(evidence_support) if evidence_support else 0.0
    )
    return summary, rows


def choose_weights(
    methods: Stage01Methods,
    dev_cases: list[dict],
) -> tuple[float, float, dict]:
    """只在 dev 上比较第三路权重，避免用 test 调参。"""
    trials = {}
    for weight in (0.05, 0.1, 0.2):
        summary, _ = evaluate_cases(methods, dev_cases, weight)
        trials[str(weight)] = {
            method: summary[method]["ndcg"] for method in ("aa", "ra", "hopfield")
        }
    best_extra = max(
        (0.05, 0.1, 0.2),
        key=lambda weight: mean(trials[str(weight)].values()),
    )
    evidence_trials = {}
    for weight in (0.05, 0.1, 0.2, 0.3):
        summary, _ = evaluate_cases(
            methods,
            dev_cases,
            best_extra,
            evidence_weight=weight,
        )
        evidence_trials[str(weight)] = summary["evidence_fuse"]["ndcg"]
    best_evidence = max(
        (0.05, 0.1, 0.2, 0.3),
        key=lambda weight: evidence_trials[str(weight)],
    )
    trials["evidence_fuse"] = evidence_trials
    return best_extra, best_evidence, trials


def multi_cue_eval(
    methods: Stage01Methods,
    held_episodes: list[list[str]],
    limit: int,
) -> dict:
    """留出片段多线索补全；前半 dev 选 Hopfield 融合权重，后半 test 报告。"""
    graph_nodes = set(methods.graph.nodes)
    usable = []
    for episode in held_episodes:
        concepts = [node for node in dict.fromkeys(episode) if node in graph_nodes]
        if len(concepts) >= 4:
            usable.append(concepts)
    RNG.shuffle(usable)
    usable = usable[:limit]
    split = len(usable) // 2
    dev_episodes, test_episodes = usable[:split], usable[split:]
    hub_set = set(
        sorted(methods.degree, key=lambda n: -methods.degree[n])[
            : max(1, len(methods.degree) // 100)
        ]
    )

    def rows_for(episodes: list[list[str]], hopfield_weight: float):
        rows: dict[str, list[dict[str, float]]] = {
            method: []
            for method in ("baseline_union", "hopfield", "evidence", "evidence_hopfield")
        }
        for concepts in episodes:
            cues = sorted(concepts, key=lambda n: (methods.doc_freq[n], n))[:3]
            positives = [node for node in concepts if node not in cues]
            grades = {node: 1.0 for node in positives}
            neighbors: set[str] = set()
            for cue in cues:
                neighbors.update(methods.graph.adjacency[cue])

            union_ranking: list[str] = []
            evidence_ranking: list[str] = []
            for cue in cues:
                union_ranking = fuse_rankings(
                    union_ranking,
                    methods.baseline(cue),
                    1.0,
                    set(cues),
                )
                evidence_ranking = fuse_rankings(
                    evidence_ranking,
                    methods.evidence_ranking(cue),
                    1.0,
                    set(cues),
                )
            hopfield_ranking = methods.hopfield_ranking(cues)
            rankings = {
                "baseline_union": union_ranking,
                "hopfield": hopfield_ranking,
                "evidence": evidence_ranking,
                "evidence_hopfield": fuse_rankings(
                    evidence_ranking,
                    hopfield_ranking,
                    hopfield_weight,
                    set(cues),
                ),
            }
            for method, ranking in rankings.items():
                rows[method].append(
                    score_case(ranking, grades, neighbors, hub_set, methods.doc_freq)
                )
        return rows

    trials = {}
    for weight in (0.05, 0.1, 0.2, 0.3):
        dev_rows = rows_for(dev_episodes, weight)
        trials[str(weight)] = summarize(dev_rows["evidence_hopfield"])["ndcg"]
    best_weight = max((0.05, 0.1, 0.2, 0.3), key=lambda weight: trials[str(weight)])
    dev_rows = rows_for(dev_episodes, best_weight)
    test_rows = rows_for(test_episodes, best_weight)
    return {
        "episodes": len(usable),
        "dev_episodes": len(dev_episodes),
        "test_episodes": len(test_episodes),
        "hopfield_weight": best_weight,
        "weight_trials_dev_ndcg": trials,
        "dev_methods": {
            method: summarize(values) for method, values in dev_rows.items()
        },
        "methods": {
            method: summarize(values) for method, values in test_rows.items()
        },
    }


def print_table(title: str, summary: dict) -> None:
    print(f"\n## {title}\n")
    print("| 方法 | NDCG@10 | P@10 | Recall@10 | 非邻居Recall | MRR | Hub@10 | 覆盖 | 平均词频 | 延迟ms |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for method in METHODS + ["frequency"]:
        row = summary[method]
        print(
            f"| {NAMES[method]} | {row['ndcg']:.3f} | {row['p10']:.3f} | "
            f"{row['recall10']:.3f} | {row['non_neighbor_recall10']:.3f} | "
            f"{row['mrr']:.3f} | {row['hub10']:.3f} | {row['coverage']:.3f} | "
            f"{row['avg_frequency']:.1f} | {row.get('latency_ms', 0.0):.1f} |"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--quick", action="store_true", help="只跑少量种子冒烟")
    parser.add_argument("--multi-cue", type=int, default=500)
    args = parser.parse_args()

    train_episodes, held_episodes = split_episodes()
    graph = learn_weights(train_episodes, LearningParams(min_cooccurrence=2))
    train_cooc = cooccurrence(train_episodes)
    test_cooc = cooccurrence(held_episodes)
    test_freq: Counter[str] = Counter()
    for episode in held_episodes:
        test_freq.update(set(episode))
    cases = build_cases(
        graph,
        train_cooc,
        test_cooc,
        test_freq,
        len(held_episodes),
        min_positives=3,
        per_layer=0,
    )["T3"]
    if args.quick:
        cases = cases[:40]
    dev_cases = [case for case in cases if split_name(case["seed"]) == "dev"]
    test_cases = [case for case in cases if split_name(case["seed"]) == "test"]

    methods = Stage01Methods(graph, train_episodes)
    extra_weight, evidence_weight, trials = choose_weights(methods, dev_cases)
    dev_summary, _ = evaluate_cases(
        methods, dev_cases, extra_weight, evidence_weight
    )
    test_summary, test_rows = evaluate_cases(
        methods, test_cases, extra_weight, evidence_weight
    )
    multi = multi_cue_eval(
        methods,
        held_episodes,
        limit=80 if args.quick else args.multi_cue,
    )

    print("# 阶段 0+1 最小实验")
    print(
        f"\n训练片段 {len(train_episodes)}，留出片段 {len(held_episodes)}，"
        f"图 {len(graph.nodes)} 节点 / {len(graph.edges)} 边。"
    )
    print(
        f"T3 种子 dev {len(dev_cases)} / test {len(test_cases)}；"
        f"dev 选定 AA/RA/Hopfield 权重 {extra_weight}，证据图权重 {evidence_weight}。"
    )
    print(f"dev 权重试探 NDCG：{json.dumps(trials, ensure_ascii=False)}")
    print_table("dev", dev_summary)
    print_table("test（冻结口径）", test_summary)

    diffs = {}
    print("\n## test 配对差（NDCG，候选 - 现版）\n")
    for method in METHODS[1:]:
        values = [
            candidate["ndcg"] - baseline["ndcg"]
            for candidate, baseline in zip(test_rows[method], test_rows["baseline"])
        ]
        lo, hi = bootstrap_diff(values)
        diffs[method] = {"mean": mean(values), "ci": [lo, hi]}
        print(f"- {NAMES[method]}：{mean(values):+.4f}（{lo:+.4f}–{hi:+.4f}）")
    print(
        f"\n证据图 top10 直接支撑片段率："
        f"{test_summary['evidence'].get('direct_support_rate', 0.0):.3f}"
    )

    print("\n## 多线索片段补全\n")
    print(
        f"留出片段 dev {multi['dev_episodes']} / test {multi['test_episodes']} 个，"
        f"每题 3 个稀有概念作线索；dev 选定 Hopfield 融合权重 "
        f"{multi['hopfield_weight']}。\n"
    )
    print("| 方法 | NDCG@10 | P@10 | Recall@10 | Hub@10 |")
    print("|---|---:|---:|---:|---:|")
    labels = {
        "baseline_union": "现版多线索合并",
        "hopfield": "Hopfield 补全",
        "evidence": "证据图多线索合并",
        "evidence_hopfield": "证据图+Hopfield",
    }
    for method, row in multi["methods"].items():
        print(
            f"| {labels[method]} | {row['ndcg']:.3f} | {row['p10']:.3f} | "
            f"{row['recall10']:.3f} | {row['hub10']:.3f} |"
        )

    result = {
        "meta": {
            "train_episodes": len(train_episodes),
            "held_episodes": len(held_episodes),
            "nodes": len(graph.nodes),
            "edges": len(graph.edges),
            "dev_cases": len(dev_cases),
            "test_cases": len(test_cases),
            "extra_weight": extra_weight,
            "evidence_weight": evidence_weight,
            "weight_trials_dev_ndcg": trials,
        },
        "dev": dev_summary,
        "test": test_summary,
        "test_ndcg_diffs": diffs,
        "multi_cue": multi,
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\n结果已写入 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
