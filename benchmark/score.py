"""held-out 计分：给人标后的 labels.json 打分。

输入：标注页导出的 JSON，结构 {"labels": {种子: {词: 0|1}}}
输出：按方法 × 度数层的 P@10 / MRR、随机基线、bootstrap 95% CI、配对差值。

用法：python3 benchmark/score.py /path/to/heldout-labels.json
候选来源固定为同目录的 annotation_source.json（19 个种子，408 个候选）。
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
K = 10
BOOT = 4000
RNG = random.Random(7)

src = {
    x["seed"]: x
    for x in json.loads((ROOT / "annotation_source.json").read_text(encoding="utf-8"))
    if not x.get("missing")
}
if len(sys.argv) < 2:
    sys.exit("用法：python3 benchmark/score.py /path/to/heldout-labels.json")
labels = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["labels"]

METHODS = ["npmi", "ppr", "ppr_pen", "routed", "random"]
NAME = {"npmi": "NPMI 一阶", "ppr": "PPR 原始", "ppr_pen": "PPR÷deg^0.5",
        "routed": "按度数路由", "random": "随机对照"}


def topk(seed: str, m: str) -> list[str]:
    if m == "random":
        return src[seed]["random"]
    return src[seed]["truth"][m][:K]


def score(seed: str, m: str) -> tuple[float, float]:
    """返回 (P@k, reciprocal rank)。k 取实际候选数，最多 10。"""
    cand = topk(seed, m)
    if not cand:
        return 0.0, 0.0
    lab = labels.get(seed, {})
    hits = [lab.get(w, 0) for w in cand]
    p = sum(hits) / min(K, len(cand))
    rr = 0.0
    for i, h in enumerate(hits):
        if h:
            rr = 1.0 / (i + 1)
            break
    return p, rr


def boot_ci(vals: list[float], n: int = BOOT) -> tuple[float, float]:
    if len(vals) < 2:
        return (0.0, 0.0)
    means = []
    for _ in range(n):
        s = [RNG.choice(vals) for _ in vals]
        means.append(mean(s))
    means.sort()
    return means[int(n * 0.025)], means[int(n * 0.975)]


seeds = [s for s in src if s in labels]
if not seeds:
    sys.exit("没有任何种子匹配，检查导出文件")

print(f"种子 {len(seeds)} 个，标注词 {sum(len(v) for v in labels.values())} 个\n")

layer_of = {s: src[s]["layer"] for s in seeds}
groups = {"high": [], "mid": [], "low": [], "ALL": seeds}
for s in seeds:
    groups[layer_of[s]].append(s)

print("## 各方法总体表现（括号内为 bootstrap 95% CI）\n")
print("| 方法 | P@10 | MRR |")
print("|---|---|---|")
rows = {}
for m in METHODS:
    ps = [score(s, m)[0] for s in seeds]
    rs = [score(s, m)[1] for s in seeds]
    rows[m] = (mean(ps), mean(rs), ps)
    lo, hi = boot_ci(ps)
    print(f"| {NAME[m]} | **{mean(ps):.3f}** ({lo:.3f}–{hi:.3f}) | {mean(rs):.3f} |")

print("\n## 按种子度数分层\n")
print("| 方法 | 高度数(≥16) | 中(4–15) | 低(≤3) |")
print("|---|---|---|---|")
for m in METHODS:
    cells = []
    for g in ("high", "mid", "low"):
        ss = groups[g]
        cells.append(f"{mean(score(s, m)[0] for s in ss):.3f}" if ss else "—")
    print(f"| {NAME[m]} | {cells[0]} | {cells[1]} | {cells[2]} |")

print("\n## 路由 vs 单一策略（配对差值，正数表示路由更好）\n")
for other in ("npmi", "ppr_pen"):
    diffs = [score(s, "routed")[0] - score(s, other)[0] for s in seeds]
    lo, hi = boot_ci(diffs)
    better = sum(1 for d in diffs if d > 0)
    worse = sum(1 for d in diffs if d < 0)
    print(f"- 路由 − {NAME[other]}：{mean(diffs):+.3f} ({lo:+.3f}–{hi:+.3f})，"
          f"{better} 胜 / {worse} 负 / {len(diffs)-better-worse} 平")

print("\n## 逐种子明细\n")
print("| 种子 | 层 | 度 | 路由 | NPMI | PPR | 随机 |")
print("|---|---|---|---|---|---|---|")
for s in seeds:
    print(f"| {s} | {layer_of[s]} | {src[s]['degree']} | "
          + " | ".join(f"{score(s, m)[0]:.2f}" for m in ("routed", "npmi", "ppr", "random")) + " |")

r0 = rows["routed"][0]
print(f"\n结论：held-out P@10 = {r0:.3f}（训练集上报告的是 0.220）")
