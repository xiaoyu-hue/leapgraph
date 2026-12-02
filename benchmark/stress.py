"""规模压测：测量建图与扩散在 1 万 / 5 万 / 10 万节点下的表现。

运行：python3 benchmark/stress.py
产出：benchmark/stress.json

用合成语料，不用真实语料：真实语料受词汇量限制，扩不到十万节点。
合成方式是「簇」——每 20 个词构成一个簇，簇内词反复同框，簇间完全不共现。
这产生与真实图相近的平均度（约 19），但度分布是均匀的，不是真实图的幂律。
因此本表给的是**量级与可扩展性结论**，不是某个真实语料的精确延迟。

每个规模在独立子进程中运行，避免 ru_maxrss 峰值互相污染。
"""
from __future__ import annotations

import json
import os
import random
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

SCALES = (10_000, 50_000, 100_000)
CLUSTER_SIZE = 20
REPEATS = 3   # 保证簇内每对词共现至少 2 次，满足 min_cooccurrence=2


def make_episodes(n_nodes: int) -> list[list[str]]:
    n_clusters = n_nodes // CLUSTER_SIZE
    episodes: list[list[str]] = []
    for c in range(n_clusters):
        words = [f"词{c}_{i}" for i in range(CLUSTER_SIZE)]
        for r in range(REPEATS):
            shuffled = words[:]
            random.Random(c * 1009 + r).shuffle(shuffled)
            episodes.append(shuffled)
    return episodes


def run_one(n_nodes: int) -> dict:
    from leapgraph import DiffusionParams, LearningParams, LeapGraph, diffuse, learn_weights

    base_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    episodes = make_episodes(n_nodes)

    t0 = time.perf_counter()
    params = LearningParams(min_cooccurrence=2)
    graph = learn_weights(episodes, params)
    build_s = time.perf_counter() - t0
    build_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    nodes = len(list(graph.nodes))
    edges = len(graph.to_edges())
    seed = f"词0_0"

    row = {
        "target_nodes": n_nodes,
        "nodes": nodes,
        "edges": edges,
        "episodes": len(episodes),
        "build_seconds": round(build_s, 3),
        "build_rss_mb": round((build_rss - base_rss) / 1024, 1),
    }

    for backend in ("python", "scipy"):
        params_diff = DiffusionParams()
        t1 = time.perf_counter()
        try:
            lg = LeapGraph(graph, params)
            result = diffuse(lg.graph, seed, params_diff, backend=backend)
            elapsed = time.perf_counter() - t1
            row[f"{backend}_seconds"] = round(elapsed, 3)
            row[f"{backend}_iterations"] = result.iterations
            row[f"{backend}_converged"] = result.converged
        except Exception as exc:  # scipy 未安装时如实记录，不伪装成功
            row[f"{backend}_seconds"] = None
            row[f"{backend}_iterations"] = None
            row[f"{backend}_converged"] = f"失败：{type(exc).__name__}"

    row["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    return row


def main() -> None:
    if os.environ.get("_LEAPGRAPH_STRESS_CHILD"):
        print(json.dumps(run_one(int(sys.argv[1]))))
        return

    results = []
    for n in SCALES:
        print(f"压测 {n:,} 节点……", flush=True)
        env = dict(os.environ, _LEAPGRAPH_STRESS_CHILD="1")
        out = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), str(n)],
            env=env, capture_output=True, text=True, timeout=1800,
        )
        if out.returncode != 0:
            print(f"失败：{out.stderr[-500:]}", file=sys.stderr)
            sys.exit(1)
        results.append(json.loads(out.stdout.strip().splitlines()[-1]))

    (ROOT / "stress.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    cols = ["target_nodes", "nodes", "edges", "build_seconds", "build_rss_mb",
            "python_seconds", "python_iterations", "scipy_seconds", "scipy_iterations"]
    print("\n| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for row in results:
        print("| " + " | ".join(str(row[c]) for c in cols) + " |")
    print(f"\n已写入 {ROOT / 'stress.json'}")


if __name__ == "__main__":
    main()
