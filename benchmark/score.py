"""held-out 计分：给人标后的 labels.json 打分。

输入：标注页导出的 JSON，结构 {"labels": {种子: {词: 0|1}}}
输出：按方法 × 度数层的 P@10 / MRR、随机基线、bootstrap 95% CI、配对差值。

用法：
    python3 benchmark/score.py heldout-labels.json               # 固定分母（默认，正确）
    python3 benchmark/score.py heldout-labels.json --actual      # 旧口径，仅用于对比

候选来源固定为同目录的 annotation_source.json（19 个种子，408 个候选）。

**评分口径**：P@10 的分母默认恒为 10（缺失的候选算 0 分）。旧口径用
`min(10, 实际候选数)` 做分母，候选不足 10 个的种子会被系统性抬分——
度数为 1 的种子只给出 1 个候选，猜对就是 100%。这个偏差不是小事：
在 19 个种子上，NPMI 一阶按旧口径是 0.615、按新口径是 0.458，排名从
第一掉到最末，连「哪种方法更好」的结论都会反过来。`--actual` 保留旧口径
只为和历史数字对照，不要用它下判断。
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

# 分母口径：fixed = 恒为 K；actual = min(K, 实际候选数)
DENOM = "actual" if "--actual" in sys.argv else "fixed"
_args = [a for a in sys.argv[1:] if not a.startswith("--")]

src = {
    x["seed"]: x
    for x in json.loads((ROOT / "annotation_source.json").read_text(encoding="utf-8"))
    if not x.get("missing")
}
if len(_args) < 1:
    sys.exit("用法：python3 benchmark/score.py /path/to/heldout-labels.json [--actual]")

_path = Path(_args[0]).expanduser()
if not _path.is_file():
    sys.exit(
        f"找不到标注文件：{_path}\n"
        "（请确认已从 benchmark/label.html 点「导出 labels.json」下载，并把路径写对）"
    )
try:
    _raw = json.loads(_path.read_text(encoding="utf-8"))
except json.JSONDecodeError as exc:
    sys.exit(f"标注文件不是合法 JSON：{_path}（{exc}）")
if not isinstance(_raw, dict) or "labels" not in _raw:
    sys.exit(f"标注文件缺少 labels 字段：{_path}（应来自 benchmark/label.html 的导出）")
labels = _raw["labels"]

METHODS = ["npmi", "ppr", "ppr_pen", "routed", "random"]
NAME = {"npmi": "NPMI 一阶", "ppr": "PPR 原始", "ppr_pen": "PPR÷deg^0.5",
        "routed": "按度数路由", "random": "随机对照"}


def topk(seed: str, m: str) -> list[str]:
    if m == "random":
        return src[seed]["random"][:K]
    return src[seed]["truth"][m][:K]


def score(seed: str, m: str) -> tuple[float, float]:
    """返回 (P@k, reciprocal rank)。

    分母口径见模块说明：fixed 恒为 K，actual 为 min(K, 实际候选数)。
    """
    cand = topk(seed, m)
    if not cand:
        return 0.0, 0.0
    lab = labels.get(seed, {})
    hits = [lab.get(w, 0) for w in cand]
    denom = K if DENOM == "fixed" else min(K, len(cand))
    p = sum(hits) / denom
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

print(f"种子 {len(seeds)} 个，标注词 {sum(len(v) for v in labels.values())} 个")
_denom_desc = "固定分母 k=10（缺失候选计 0，默认）" if DENOM == "fixed" else "实际候选数做分母（旧口径，仅供对比）"
print(f"评分口径：{_denom_desc}\n")

# 候选不足 K 的种子：旧口径下会被抬分，这里明示，避免读者误判
short = []
for s in seeds:
    for m in ("npmi", "ppr", "ppr_pen", "routed"):
        n = len(topk(s, m))
        if n < K:
            short.append((s, m, n))
if short:
    by_seed: dict[str, list[str]] = {}
    for s, m, n in short:
        by_seed.setdefault(s, []).append(f"{m}:{n}")
    detail = "；".join(f"{s}（{'、'.join(v)}）" for s, v in by_seed.items())
    print(f"> 注意：以下种子的某些方法返回候选不足 {K} 个，旧口径会因此抬分——{detail}\n")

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
best = max(METHODS[:4], key=lambda m: rows[m][0])
print(f"\n结论：路由策略 held-out P@10 = {r0:.3f}；表现最好的是 {NAME[best]}（{rows[best][0]:.3f}）。")
print("注：v0.5.x 曾报告 0.220，但那是 10 个种子、剥离注释前的旧图、且用旧分母口径，与本表不可比。")
