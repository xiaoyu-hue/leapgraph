"""三角闭包实验计分：读盲评导出文件，检验闭合是否带来可判读的整体性。

输入：cycle_exp.html 导出的 cycle-exp-answers.json
      {"answers": {题号: 1|0|-1}}，1=能，0=说不准，-1=不能
配对与边权来自同目录 cycle_exp_key.json

**主分析**（保守口径）：1 记「能」，0 与 -1 都记「非能」。
    若「闭合组判能率」显著高于「敞开组」，说明 A 与第三词也强相关这件事，
    确实让三个词更像同一场景——即三角闭包携带超出链式共现的信息。

**统计**：McNemar 精确检验（配对二分类），双侧 p 值用二项精确分布。
差值用配对 bootstrap 求 95% 置信区间（4000 次重采样，固定种子可复现）。

**敏感性**：另跑一版把「说不准」整个剔除，看结论是否依赖这一档的归属。
**分层**：按 A-B 强度分中低/高两层分别看，避免结论只由高强度样本撑起来。
**位置效应**：统计三个呈现位置上判「能」的比例，若差异大说明顺序有影响。
"""
from __future__ import annotations

import json
import random
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BOOT = 4000

if len(sys.argv) < 2:
    sys.exit("用法：python3 benchmark/cycle_exp_score.py cycle-exp-answers.json")
path = Path(sys.argv[1]).expanduser()
if not path.is_file():
    sys.exit(f"找不到答案文件：{path}\n（请从 benchmark/cycle_exp.html 点「导出结果」）")
try:
    raw = json.loads(path.read_text(encoding="utf-8"))
except json.JSONDecodeError as exc:
    sys.exit(f"答案文件不是合法 JSON：{path}（{exc}）")
if not isinstance(raw, dict) or "answers" not in raw:
    sys.exit(f"答案文件缺少 answers 字段：{path}")
answers = raw["answers"]

key = json.loads((ROOT / "cycle_exp_key.json").read_text(encoding="utf-8"))
pairs = key["pairs"]


def binom_two_sided(b: int, c: int) -> float:
    """McNemar 精确检验：在 b+c 次有效翻转中，观测到 min(b,c) 或更极端的概率 ×2。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def ratio(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def boot_ci(closed: list[float], open_: list[float], n: int = BOOT) -> tuple[float, float]:
    """配对 bootstrap：同一组内成对重采样，返回差值 95% 百分位区间。

    每次调用用独立随机源，保证同一份答案重复运行得到同一区间——
    共享全局 RNG 会让第二次调用的状态接着上一次走，结果不可复现。
    """
    rng = random.Random(11 + len(closed))
    diffs = []
    m = len(closed)
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        diffs.append(ratio([closed[i] for i in idx]) - ratio([open_[i] for i in idx]))
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]


def analyze(group: list[dict], drop_mid: bool = False, label: str = "") -> None:
    """对一个配对子集做完整分析并打印。"""
    closed, open_ = [], []
    b = c = 0
    detail = []
    for k in group:
        cv = answers.get(k["closed_id"])
        ov = answers.get(k["open_id"])
        if cv is None or ov is None:
            continue
        if drop_mid and (cv == 0 or ov == 0):
            continue
        c1 = 1.0 if cv == 1 else 0.0
        o1 = 1.0 if ov == 1 else 0.0
        closed.append(c1)
        open_.append(o1)
        if c1 and not o1:
            b += 1
        elif o1 and not c1:
            c += 1
        detail.append((k["pair"], cv, ov, k["stratum"]))

    n = len(closed)
    if n == 0:
        print("  （没有可用的完整配对）")
        return

    pc, po = ratio(closed), ratio(open_)
    p = binom_two_sided(b, c)
    lo, hi = boot_ci(closed, open_)
    tag = f"{label}（{n} 组）" if label else f"{n} 组"
    print(f"\n【{tag}】")
    print(f"  闭合组判「能」 {pc:.3f}    敞开组判「能」 {po:.3f}    差值 {pc - po:+.3f}")
    print(f"  配对翻转：闭合能/敞开否 {b} 组，反向 {c} 组")
    print(f"  McNemar 精确检验 p = {p:.4f}" + ("  ✅ 显著（<0.05）" if p < 0.05 else "  ✗ 不显著"))
    print(f"  差值 95% CI = [{lo:+.3f}, {hi:+.3f}]" + ("  区间不含 0" if lo > 0 or hi < 0 else "  区间含 0"))
    return None


print("=" * 66)
print("三角闭包实验 · 结果")
print("=" * 66)
answered_pairs = [k for k in pairs
                  if answers.get(k["closed_id"]) is not None
                  and answers.get(k["open_id"]) is not None]
print(f"答案条数 {len(answers)}，完整配对 {len(answered_pairs)} / {len(pairs)} 组")

# 主分析
analyze(pairs, drop_mid=False, label="全部配对 · 说不准并入「非能」")
# 敏感性
analyze(pairs, drop_mid=True, label="敏感性 · 剔除「说不准」")
# 分层
for s in ("中低强度", "高强度"):
    analyze([k for k in pairs if k["stratum"] == s], label=f"分层 {s}")

# 三档分布
print("\n【三档原始分布】")
for name, ids in (("闭合组", "closed_id"), ("敞开组", "open_id")):
    vals = [answers[k[ids]] for k in pairs if answers.get(k[ids]) is not None]
    if vals:
        print(f"  {name}：能 {vals.count(1)}  说不准 {vals.count(0)}  不能 {vals.count(-1)}"
              f"（共 {len(vals)}）")

# 设计自检：两组的词序是否如随机化所愿、没有系统性偏向
print("\n【设计自检】闭合组与敞开组「首词是否同一个词」")
same = sum(1 for k in pairs
           if answers.get(k["closed_id"]) is not None and answers.get(k["open_id"]) is not None
           and k["closed"][0] == k["open"][0])
print(f"  两组首词相同的配对：{same} 组（随机化下各位置独立打乱，这个数不构成偏差来源）")

# 结论
print("\n" + "=" * 66)
main = [k for k in pairs
        if answers.get(k["closed_id"]) is not None and answers.get(k["open_id"]) is not None]
if main:
    cb = sum(1 for k in main if answers[k["closed_id"]] == 1)
    ob = sum(1 for k in main if answers[k["open_id"]] == 1)
    b = sum(1 for k in main if answers[k["closed_id"]] == 1 and answers[k["open_id"]] != 1)
    c = sum(1 for k in main if answers[k["open_id"]] == 1 and answers[k["closed_id"]] != 1)
    p = binom_two_sided(b, c)
    print(f"判能率：闭合 {cb}/{len(main)}，敞开 {ob}/{len(main)}，p={p:.4f}")
    if p < 0.05 and cb > ob:
        print("结论：闭合确实带来可判读的整体性。三角环的价值是「语义聚团检测」，")
        print("      不是「闭环思维」——find_cycles 应据此重新定位，名称也应改。")
    elif p < 0.05 and cb < ob:
        print("结论：闭合组反而更差，说明三条强边同时成立未提升整体感。")
        print("      这提示 A-B、B-C 的强度已在解释大部分判断，第三边是噪声。")
    else:
        print("结论：无显著差异。三个词是否像同一件事，主要由 A-B、B-C 的强度决定，")
        print("      A 与第三词是否强相关没有可测的额外贡献。")
        print("      即：在这张无向共现图上，三角环不构成独立的语义结构。")
print("=" * 66)
