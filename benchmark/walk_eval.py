"""跳跃联想评测：比较旧版纯温度采样与反回头、重复惩罚的消融结果。

评测只回答“路径是否少重复打转、为此牺牲多少边权”，不回答语义质量。
使用 benchmark 固化的鲁迅小说集建图，按节点度数分层抽取种子；每个变体
使用相同的种子与随机种子配对运行。

用法：
    python3 benchmark/walk_eval.py
    python3 benchmark/walk_eval.py --quick
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from build_graph import build_corpus  # noqa: E402

from leapgraph import (  # noqa: E402
    IngestParams,
    LearningParams,
    WalkParams,
    build_episodes,
    learn_weights,
    random_walk,
)

VARIANTS = {
    "旧版纯温度": WalkParams(avoid_backtrack=False, repeat_penalty=0.0),
    "仅反回头": WalkParams(avoid_backtrack=True, repeat_penalty=0.0),
    "仅重复惩罚": WalkParams(avoid_backtrack=False, repeat_penalty=2.0),
    "默认组合": WalkParams(avoid_backtrack=True, repeat_penalty=2.0),
}


def stratified_seeds(graph, per_bucket: int) -> list[str]:
    degree = {node: len(graph.adjacency[node]) for node in graph.nodes}
    buckets: dict[str, list[str]] = defaultdict(list)
    for node in sorted(graph.nodes):
        d = degree[node]
        if d <= 2:
            bucket = "1-2"
        elif d <= 5:
            bucket = "3-5"
        elif d <= 15:
            bucket = "6-15"
        elif d <= 50:
            bucket = "16-50"
        else:
            bucket = "51+"
        buckets[bucket].append(node)

    seeds: list[str] = []
    for names in buckets.values():
        take = min(per_bucket, len(names))
        if take == 1:
            seeds.append(names[0])
            continue
        indexes = [round(i * (len(names) - 1) / (take - 1)) for i in range(take)]
        seeds.extend(names[i] for i in indexes)
    return seeds


def path_metrics(graph, path: tuple[str, ...], hub_set: set[str]) -> dict[str, float]:
    steps = len(path) - 1
    if steps <= 0:
        return {
            "unique": 1.0,
            "repeat": 0.0,
            "backtrack": 0.0,
            "within3": 0.0,
            "weight": 0.0,
            "hub": 0.0,
        }
    repeats = sum(1 for i in range(1, len(path)) if path[i] in path[:i])
    backtracks = sum(1 for i in range(2, len(path)) if path[i] == path[i - 2])
    within3 = sum(
        1 for i in range(1, len(path)) if path[i] in path[max(0, i - 3) : i]
    )
    weights = [graph.adjacency[path[i]][path[i + 1]] for i in range(steps)]
    return {
        "unique": len(set(path)) / len(path),
        "repeat": repeats / steps,
        "backtrack": backtracks / max(1, steps - 1),
        "within3": within3 / steps,
        "weight": mean(weights),
        "hub": sum(node in hub_set for node in path[1:]) / steps,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="减少种子与重复次数")
    args = parser.parse_args()

    text, _skipped = build_corpus()
    episodes = build_episodes(
        text,
        IngestParams(
            unit="paragraph",
            max_terms=20,
            userdict=str(ROOT / "userdict.txt"),
        ),
    )
    graph = learn_weights(episodes, LearningParams(min_cooccurrence=2))
    degree = {node: len(graph.adjacency[node]) for node in graph.nodes}
    hub_set = set(
        sorted(degree, key=lambda node: -degree[node])[: max(1, len(degree) // 100)]
    )
    seeds = stratified_seeds(graph, per_bucket=10 if args.quick else 40)
    configs = [(5, 5 if args.quick else 20), (20, 3 if args.quick else 10)]

    print(f"图：{len(graph.nodes)} 节点 / {len(graph.edges)} 边；种子 {len(seeds)} 个")
    for steps, reps in configs:
        print(f"\n## {steps} 步，温度 1.0，每变体 {len(seeds) * reps} 条路径")
        print("| 变体 | 唯一节点率 | 重复率 | 立即回头率 | 3步内重复率 | 平均边权 | 枢纽占比 |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for name, base_params in VARIANTS.items():
            rows = []
            for seed_index, seed in enumerate(seeds):
                for rep in range(reps):
                    params = WalkParams(
                        temperature=1.0,
                        steps=steps,
                        seed=1_000_003 * seed_index + 1009 * rep + steps,
                        avoid_backtrack=base_params.avoid_backtrack,
                        repeat_penalty=base_params.repeat_penalty,
                    )
                    result = random_walk(graph, seed, params)
                    rows.append(path_metrics(graph, result.path, hub_set))
            values = {key: mean(row[key] for row in rows) for key in rows[0]}
            print(
                f"| {name} | {values['unique']:.3f} | {values['repeat']:.3f} | "
                f"{values['backtrack']:.3f} | {values['within3']:.3f} | "
                f"{values['weight']:.3f} | {values['hub']:.3f} |"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
