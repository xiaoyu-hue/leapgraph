"""零人工标注的自动评测：用真实语料自身的「留出半段」当真值。

为什么要它：
    原先的 held-out 评测依赖人工给 408 个候选词对打相关/不相关标签。
    标注成本高、主观、且只有一批——改一版算法就要重标一次。
    本脚本把「相关」的定义换成可复现的客观事实：
        同一段落里真实同框的单词对，就是相关对。
    再用「模型没见过的那一半语料」作为考题，避免答案泄漏。

切分方式（关键）：
    语料按段落编号奇偶切成两半，相邻段落必然落在不同侧。
    这样两侧话题分布相近，又不会出现「训练集和测试集是同一段」的泄漏。
    只用偶数段建图（训练图），把奇数段里真实同框的单词对作为待检索的真值。

两套考题（分开报，因为考的能力不同）：
    T1 直接保真（fidelity）
        正例 = 训练共现 ≥2 且留出语料里也共现 ≥1 的词对——两边都见过的真关联。
        考的是「学到的边权有没有正确排序真实关联」。
    T2 补全能力（generalization）
        正例 = 训练里共现为 0、但留出语料里共现 ≥2 的词对——图上没有直连边的真关联。
        考的是「能不能靠多跳结构推断出没见过关联」。
        一阶排序在 T2 上按定义拿不到分，这不是 bug，而是它的能力边界；
        路由策略的意义正是要在 T2 这类种子上补位。

检索口径（为什么不是「候选池里挑」）：
    每个种子都对**全图**排序，取前 10。候选池做法会让随机基线随池子大小
    漂移（池子 11 个、正例占一半时随机就有 0.42），分数没法解释。
    全图排序下随机基线 ≈ 正例数/节点数 ≈ 0.005，方法之间的差距才是真差距。
    P@10 分母恒为 10：返回不足 10 个（例如一阶邻居只有 3 个）就按缺额计 0，
    这是能力边界的一部分，不能靠「分母变小」抬分。

指标：
    P@10     前 10 命中率（分母恒为 10）
    MRR      第一个命中位置的倒数
    Hit@10   前 10 里至少命中一个正例的种子占比（看有没有彻底失效）
    Hub@10   前 10 里被「全图 top1% 高度数节点」占掉的比例（量化枢纽词霸榜）
    另报「2 跳可达率」作为结构上限参考：正例里有多少本来就藏在种子 2 跳内，
    低于这个比例的分数不代表算法失败，而是图本身没有那条路。
    全部指标带 bootstrap 95% 置信区间；方法之间用配对差值比较。

用法：
    python3 benchmark/eval_auto.py                     # 打印报表
    python3 benchmark/eval_auto.py --json out.json     # 同时存机器可读结果
    python3 benchmark/eval_auto.py --per-layer 10      # 每层抽 10 个种子快速冒烟
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, deque
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from build_graph import build_corpus  # noqa: E402

from leapgraph import (  # noqa: E402
    DiffusionParams,
    IngestParams,
    LearningParams,
    build_episodes,
    diffuse,
    learn_weights,
    related_nodes,
)

K = 10
BOOT = 4000
# 评测用较松的收敛阈值：实测 tol=1e-6 与 1e-10 的 top-10 排序完全一致，
# 但迭代轮数从 83 降到 40，单种子耗时减半。评测跑几百个种子，这个加速值得。
EVAL_TOL = 1e-6
BOOT_RNG = random.Random(7)
SAMPLE_RNG = random.Random(11)

METHODS = ["fuse", "ppr", "npmi", "ppr_pen"]
NAME = {
    "fuse": "融合（线上默认）",
    "ppr": "PPR 原始",
    "npmi": "NPMI 一阶",
    "ppr_pen": "PPR÷deg^1.5",
    "tier": "一阶置顶",
    "random": "随机对照",
}


# ---------------------------------------------------------------- 语料与切分


def split_episodes(unit: str = "paragraph", max_terms: int = 20):
    """按段落奇偶切分，返回（训练片段, 留出片段）。"""
    text, _stats = build_corpus()
    episodes = build_episodes(
        text,
        IngestParams(unit=unit, max_terms=max_terms, userdict=str(ROOT / "userdict.txt")),
    )
    return episodes[0::2], episodes[1::2]


def cooccurrence(episodes) -> Counter[tuple[str, str]]:
    """统计同片段共现次数，无序对按字典序规范化。"""
    counts: Counter[tuple[str, str]] = Counter()
    for episode in episodes:
        labels = list(dict.fromkeys(episode))
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                a, b = labels[i], labels[j]
                if a > b:
                    a, b = b, a
                counts[(a, b)] += 1
    return counts


def degree_bucket(degree: int) -> str:
    return "low" if degree <= 3 else ("mid" if degree < 16 else "high")


# ---------------------------------------------------------------- 考题生成


def build_cases(
    graph,
    train_cooc: Counter[tuple[str, str]],
    test_cooc: Counter[tuple[str, str]],
    test_freq: Counter[str],
    held_episodes: int,
    min_positives: int,
    per_layer: int,
) -> dict[str, list[dict]]:
    """生成 T1（保真）与 T2（补全）两套考题，每个种子一条。

    一个种子可能在两套题里都出现——那说明它既有直连边可验证，也有隐含关联可推断，
    分开统计是刻意的。
    """
    nodes = set(graph.nodes)
    degree = {n: len(graph.adjacency[n]) for n in nodes}

    raw: dict[str, dict[str, list[str]]] = {"T1": {}, "T2": {}, "T3": {}}
    for (a, b), test_count in test_cooc.items():
        if a not in nodes or b not in nodes:
            continue
        train_count = train_cooc.get((a, b), 0)
        if train_count >= 2 and test_count >= 1:
            kind = "T1"
        elif train_count == 0 and test_count >= 3:
            # T2 的真值必须「显著共现」才算数：留出语料里偶然同框 2 次的词对
            # 有 1992 个，大量是「上城-起来」这类纯偶然搭配；提高到 3 次并加
            # 提升度门槛（共现数 / 独立假设期望值 ≥ 3）后剩 403 个，人工抽查
            # 都是「孔乙己-掌柜」「伸出-舌头」这类真实语义关联。
            expected = test_freq.get(a, 0) * test_freq.get(b, 0) / max(1, held_episodes)
            if expected <= 0 or test_count / expected < 3.0:
                continue
            kind = "T2"
        else:
            continue
        raw[kind].setdefault(a, []).append(b)
        raw[kind].setdefault(b, []).append(a)
        # T3 = T1 ∪ T2：不分训练见过与否，只看留出语料里的全体真关联。
        # 这是最贴近产品口径的一套——用户查询时并不知道哪条是见过的、
        # 哪条要靠推断，两套题合起来才是「完整相关集合」。
        raw["T3"].setdefault(a, []).append(b)
        raw["T3"].setdefault(b, []).append(a)

    # 分层抽样：每层最多 per_layer 个种子，按种子名排序保证可复现
    out: dict[str, list[dict]] = {"T1": [], "T2": [], "T3": []}
    for kind, by_seed in raw.items():
        picked: dict[str, list[str]] = {"low": [], "mid": [], "high": []}
        for seed in sorted(by_seed):
            positives = list(dict.fromkeys(by_seed[seed]))
            if len(positives) < min_positives:
                continue
            if len(positives) > 60:
                positives = positives[:60]
            picked[degree_bucket(degree[seed])].append(seed)
        for layer, seeds in picked.items():
            if per_layer:
                seeds = seeds[:per_layer]
            for seed in seeds:
                positives = list(dict.fromkeys(by_seed[seed]))[:60]
                out[kind].append(
                    {
                        "seed": seed,
                        "layer": layer,
                        "degree": degree[seed],
                        "positives": positives,
                    }
                )
    return out


# ---------------------------------------------------------------- 打分函数


def method_rankings(graph, seed: str, degree: dict[str, int]) -> dict[str, list[str]]:
    """对全图排序，返回各方法的前 K 名（不足 K 个就少给）。

    fuse 是线上 related() 的实际算法（RRF 融合），其余是拿来对照的思路：
        ppr       原始扩散分，不做度惩罚
        npmi      只用一阶边权（v0.8.1 及更早的线上算法）
        ppr_pen   扩散分 ÷ 度^1.5（早期探针里全项最优的单一公式）
        tier      一阶邻居按 NPMI 置顶，其余按 ppr_pen 接上
    """
    nbrs = graph.adjacency[seed]
    npmi_ranked = [n for n in sorted(nbrs, key=lambda n: (-nbrs[n], n)) if nbrs[n] > 0][:K]

    result = diffuse(graph, seed, DiffusionParams(tol=EVAL_TOL))
    ordered = [n for n in result.ranking if n != seed]
    ppr = ordered[:K]

    fuse = related_nodes(graph, seed).ranking[:K]

    def penalized(n: str) -> float:
        return result.scores[n] / (degree[n] ** 1.5) if degree[n] else 0.0

    ppr_pen = sorted(ordered, key=lambda n: (-penalized(n), n))[:K]

    tiered: list[str] = []
    for n in npmi_ranked:
        if n not in tiered:
            tiered.append(n)
    for n in sorted(ordered, key=lambda n: (-penalized(n), n)):
        if len(tiered) >= K:
            break
        if n not in tiered:
            tiered.append(n)
    tiered = tiered[:K]

    return {
        "fuse": list(fuse),
        "ppr": ppr,
        "npmi": npmi_ranked,
        "ppr_pen": ppr_pen,
        "tier": tiered,
    }


def score_ranking(top: list[str], positives: set[str], hub_set: set[str]) -> dict[str, float]:
    hits = [1 if w in positives else 0 for w in top]
    p = sum(hits) / K if top else 0.0
    rr = next((1.0 / (i + 1) for i, h in enumerate(hits) if h), 0.0)
    hub = sum(1 for w in top if w in hub_set) / K if top else 0.0
    return {"p": p, "rr": rr, "hit": 1.0 if any(hits) else 0.0, "hub": hub}


def hop2_reachable(graph, seed: str) -> set[str]:
    """种子 2 跳内可达的节点集合（不含种子本身）。"""
    adjacency = graph.adjacency
    first = set(adjacency[seed])
    second: set[str] = set()
    for u in first:
        second |= set(adjacency[u])
    second -= first
    second.discard(seed)
    return first | second


def boot_ci(values: list[float]) -> tuple[float, float]:
    if len(values) < 2:
        return (0.0, 0.0)
    means = []
    for _ in range(BOOT):
        means.append(mean([values[BOOT_RNG.randrange(len(values))] for _ in values]))
    means.sort()
    return means[int(BOOT * 0.025)], means[int(BOOT * 0.975)]


# ---------------------------------------------------------------- 主流程


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=None, help="把结果写成 JSON")
    ap.add_argument("--min-positives", type=int, default=3, help="种子至少要有几个正例才入题")
    ap.add_argument("--per-layer", type=int, default=0, help="每层最多取几个种子（0=不限）")
    args = ap.parse_args()

    train_eps, held_eps = split_episodes()
    graph = learn_weights(train_eps, LearningParams(min_cooccurrence=2))
    train_cooc = cooccurrence(train_eps)
    test_cooc = cooccurrence(held_eps)
    test_freq: Counter[str] = Counter()
    for episode in held_eps:
        test_freq.update(set(episode))

    print("## 语料切分")
    print(f"- 训练片段 {len(train_eps)}（偶数段）→ 图 {len(graph.nodes)} 节点 / {len(graph.edges)} 边")
    print(f"- 留出片段 {len(held_eps)}（奇数段），真实共现词对 {len(test_cooc)} 个\n")

    cases = build_cases(
        graph, train_cooc, test_cooc, test_freq, len(held_eps),
        args.min_positives, args.per_layer,
    )
    degree = {n: len(graph.adjacency[n]) for n in graph.nodes}
    top1pct = max(1, len(degree) // 100)
    hub_set = set(sorted(degree, key=lambda n: -degree[n])[:top1pct])
    all_nodes = sorted(graph.nodes)

    result: dict = {
        "meta": {
            "train_episodes": len(train_eps),
            "held_episodes": len(held_eps),
            "nodes": len(graph.nodes),
            "edges": len(graph.edges),
            "k": K,
            "bootstrap": BOOT,
            "min_positives": args.min_positives,
            "per_layer": args.per_layer,
            "eval_tol": EVAL_TOL,
        },
        "tests": {},
    }

    for kind in ("T1", "T2", "T3"):
        cases_kind = cases[kind]
        if not cases_kind:
            print(f"## {kind}：没有符合条件的种子\n")
            continue

        per_case = []
        for case in cases_kind:
            rankings = method_rankings(graph, case["seed"], degree)
            shuf = SAMPLE_RNG.sample(all_nodes, K)
            if case["seed"] in shuf:
                shuf.remove(case["seed"])
                shuf.append(SAMPLE_RNG.choice(all_nodes))
            rankings["random"] = shuf
            positives = set(case["positives"])
            rows = {m: score_ranking(top, positives, hub_set) for m, top in rankings.items()}
            reach = hop2_reachable(graph, case["seed"])
            coverage = sum(1 for p in positives if p in reach) / len(positives)
            per_case.append((case, rows, coverage))

        title = {
            "T1": "T1 直接保真（训练见过 + 留出语料确认）",
            "T2": "T2 补全能力（图上无直连边，靠结构推断）",
            "T3": "T3 全量真关联（T1 ∪ T2，最贴近产品口径）",
        }[kind]
        counts = Counter(c["layer"] for c, _r, _c in per_case)
        pos_mean = mean(len(c["positives"]) for c, _r, _v in per_case)
        cov_mean = mean(v for _c, _r, v in per_case)
        print(f"## {title}")
        print(
            f"- 种子 {len(per_case)} 个（低 {counts['low']} / 中 {counts['mid']} / 高 {counts['high']}），"
            f"平均正例 {pos_mean:.1f} 个，正例 2 跳可达率 {cov_mean:.2f}"
        )
        print(f"- 随机基线理论值 ≈ 正例数/节点数 ≈ {pos_mean / len(graph.nodes):.4f}\n")

        print("| 方法 | P@10 | MRR | Hit@10 | Hub@10 |")
        print("|---|---|---|---|---|")
        block = {
            "seeds": len(per_case),
            "layers": dict(counts),
            "positive_mean": pos_mean,
            "reach_rate": cov_mean,
            "methods": {},
            "cases": [],
        }
        for method in METHODS + ["random"]:
            ps = [r[method]["p"] for _c, r, _v in per_case]
            rs = [r[method]["rr"] for _c, r, _v in per_case]
            hs = [r[method]["hit"] for _c, r, _v in per_case]
            bs = [r[method]["hub"] for _c, r, _v in per_case]
            lo, hi = boot_ci(ps)
            print(
                f"| {NAME[method]} | **{mean(ps):.3f}** ({lo:.3f}–{hi:.3f}) | "
                f"{mean(rs):.3f} | {mean(hs):.3f} | {mean(bs):.3f} |"
            )
            block["methods"][method] = {
                "p10": mean(ps),
                "p10_ci": [lo, hi],
                "mrr": mean(rs),
                "hit10": mean(hs),
                "hub10": mean(bs),
                "layers": {},
            }
        print()

        print("按种子度数分层 P@10：\n")
        print("| 方法 | 低(≤3) | 中(4–15) | 高(≥16) |")
        print("|---|---|---|---|")
        for method in METHODS + ["random"]:
            cells = []
            for layer in ("low", "mid", "high"):
                vals = [r[method]["p"] for c, r, _v in per_case if c["layer"] == layer]
                cells.append(f"{mean(vals):.3f}" if vals else "—")
                block["methods"][method]["layers"][layer] = (
                    {"p10": mean(vals), "n": len(vals)} if vals else None
                )
            print(f"| {NAME[method]} | {cells[0]} | {cells[1]} | {cells[2]} |")
        print()

        print("配对差值（正数表示前者更好，同种子逐对相减）：\n")
        for left, right in (
            ("fuse", "ppr"),
            ("fuse", "npmi"),
            ("ppr", "npmi"),
            ("ppr_pen", "npmi"),
        ):
            diffs = [r[left]["p"] - r[right]["p"] for _c, r, _v in per_case]
            lo, hi = boot_ci(diffs)
            win = sum(1 for d in diffs if d > 0)
            lose = sum(1 for d in diffs if d < 0)
            print(
                f"- {NAME[left]} − {NAME[right]}：{mean(diffs):+.3f} "
                f"({lo:+.3f}–{hi:+.3f})，{win} 胜 / {lose} 负 / {len(diffs) - win - lose} 平"
            )
            block.setdefault("diffs", {})[f"{left}-{right}"] = {
                "mean": mean(diffs),
                "ci": [lo, hi],
                "win": win,
                "lose": lose,
            }
        print()

        for case, rows, coverage in per_case:
            block["cases"].append(
                {
                    "seed": case["seed"],
                    "layer": case["layer"],
                    "degree": case["degree"],
                    "positives": len(case["positives"]),
                    "reach": coverage,
                    "p10": {m: rows[m]["p"] for m in METHODS + ["random"]},
                }
            )
        result["tests"][kind] = block

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"结果已写入 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
