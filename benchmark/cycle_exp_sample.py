"""三角闭包有效性实验：采样与配对构造。

**命题重述**（第一版设计已废弃，原因见文件末尾）：

在无向共现图上，三角形不可能是"循环指涉"——无向边没有方向，
A-B-C-A 与 A-C-B-A 是同一个对象。三角形真正可能的效用是：
**三个词两两强相关时，它们能否被当作"同一个场景/同一件事"的最小闭包**。
如果成立，`find_cycles` 的价值是"语义聚团检测"，而不是"闭环思维"。

**配对设计**：给定强边 (A,B)（权 ≥0.7），
    处理组 C+：与 A、B 都强相关（权均 ≥0.7）→ 形成三角闭包
    对照组 C-：与 B 强相关（权与 B-C+ 相差 ≤0.1），与 A 几乎无关（≤0.25）
两组共享 A、B 以及 A-B 的强度，只改第三个词与 A 的关系。
三个词的呈现顺序在两组内各自随机，避免位置效应。

**判定**：同一组配对里，处理组更容易被判"在讲同一件事"，即为闭合的增量。
用 McNemar 精确检验，控制 A-B 强度分层后复查。

输出：
    cycle_exp_items.json  页面用，只有三个词与题目，不含组别配对
    cycle_exp_key.json    组别、配对、边权，评分时读取，不进入页面

—— 第一版设计为什么废弃 ——
原设计比较「A→B→C→A」与「A→B→C→D」。表面上只改第四步，实际改了两件事：
终点是否重复（话题是否回到已建立的语境）、长度是否一致。环版第四个字必然
是开头那个词，话题连续性由结构保证，"环更连贯"因此是同义反复，测不出闭环
本身的任何东西。改成三个词的无重复呈现后，两组在形式上完全对称，唯一的
差异只剩下"A 与第三个词是否也强相关"。
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from leapgraph.io.ingest import DEFAULT_STOPWORDS

ROOT = Path(__file__).resolve().parent
STRONG = 0.7          # 闭合边与链边都要求达到这个强度
WEAK = 0.25           # 对照组里 A 与 C- 的上限
MAX_DEGREE = 80       # 排除 hub，否则三词全绕着"人""大""走"转
PAIRS = 30
SEED = 20261204

raw = json.loads((ROOT / "graph.json").read_text(encoding="utf-8"))
degree: dict[str, int] = {}
weight: dict[tuple[str, str], float] = {}
adj: dict[str, dict[str, float]] = {}
for e in raw["edges"]:
    a, b, w = e["a"], e["b"], e["weight"]
    degree[a] = degree.get(a, 0) + 1
    degree[b] = degree.get(b, 0) + 1
    weight[(a, b) if a <= b else (b, a)] = w
    adj.setdefault(a, {})[b] = w
    adj.setdefault(b, {})[a] = w


def ok(word: str) -> bool:
    return (
        len(word) >= 2
        and word not in DEFAULT_STOPWORDS
        and degree.get(word, 0) <= MAX_DEGREE
    )


def w_of(a: str, b: str) -> float:
    return weight.get((a, b) if a <= b else (b, a), 0.0)


def unrelated(x: str, y: str) -> bool:
    """两词互不构成子串，排除「太爷 / 赵太爷」这类分词造成的假独立。"""
    return x not in y and y not in x


cands: list[dict] = []
for (a, b), w_ab in weight.items():
    if w_ab < STRONG or not ok(a) or not ok(b):
        continue
    if not unrelated(a, b):
        continue
    # 找一个与 A、B 都强的第三词
    pos = [
        c for c in adj.get(b, {})
        if c != a and ok(c) and unrelated(c, a) and unrelated(c, b)
        and w_of(a, c) >= STRONG and adj[b][c] >= STRONG
    ]
    if not pos:
        continue
    # 为每个候选 C+ 配一个强度相当、但与 A 无关的 C-
    best = None
    for c in pos:
        w_bc = adj[b][c]
        neg = [
            d for d in adj.get(b, {})
            if d not in (a, c) and ok(d) and unrelated(d, a) and unrelated(d, b)
            and unrelated(d, c) and w_of(a, d) <= WEAK
            and abs(adj[b][d] - w_bc) <= 0.1
        ]
        if not neg:
            continue
        neg.sort(key=lambda d: abs(adj[b][d] - w_bc))
        gap = abs(adj[b][neg[0]] - w_bc)
        score = (gap, -w_ab, -w_bc)
        if best is None or score < best[0]:
            best = (score, a, b, c, neg[0], w_ab, w_bc, w_of(a, c), adj[b][neg[0]])
    if best:
        _, a, b, c, d, w_ab, w_bc, w_ac, w_bd = best
        cands.append({
            "a": a, "b": b, "c_pos": c, "c_neg": d,
            "w_ab": round(w_ab, 4), "w_bc_pos": round(w_bc, 4),
            "w_ac_pos": round(w_ac, 4), "w_bc_neg": round(w_bd, 4),
            "w_ac_neg": round(w_of(a, d), 4),
            "strength": round((w_ab + w_bc) / 2, 4),
        })

# 同一组 (A,B) 只留一条
seen: set[tuple[str, str]] = set()
uniq: list[dict] = []
for x in sorted(cands, key=lambda y: -y["strength"]):
    k = (x["a"], x["b"])
    if k in seen:
        continue
    seen.add(k)
    uniq.append(x)

if len(uniq) < PAIRS:
    raise SystemExit(f"合格配对只有 {len(uniq)} 组，不足 {PAIRS}")

# 按 A-B 强度分两层，各取一半，避免只测高强度
uniq.sort(key=lambda x: x["strength"])
half = len(uniq) // 2
low, high = uniq[:half], uniq[half:]
rng = random.Random(SEED)
picked = (
    [{**x, "stratum": "中低强度"} for x in rng.sample(low, PAIRS // 2)]
    + [{**x, "stratum": "高强度"} for x in rng.sample(high, PAIRS // 2)]
)

items, key = [], []
for i, it in enumerate(picked):
    pid = f"p{i + 1:02d}"
    tri_pos = [it["a"], it["b"], it["c_pos"]]
    tri_neg = [it["a"], it["b"], it["c_neg"]]
    rng.shuffle(tri_pos)
    rng.shuffle(tri_neg)
    # 题号先占位，打乱后再统一赋盲编号（q01…），避免 id 里带出组别
    items.append({"slot": len(items), "pair": pid, "words": tri_pos})
    items.append({"slot": len(items), "pair": pid, "words": tri_neg})
    key.append({**it, "pair": pid,
                "closed_slot": len(items) - 2, "open_slot": len(items) - 1,
                "closed": tri_pos, "open": tri_neg})

rng.shuffle(items)
for _ in range(6000):
    bad = [i for i in range(1, len(items)) if items[i]["pair"] == items[i - 1]["pair"]]
    if not bad:
        break
    i = rng.choice(bad)
    j = rng.randrange(len(items))
    items[i], items[j] = items[j], items[i]
else:
    raise SystemExit("打乱失败：无法让同组两题不相邻")

# 赋盲编号，并把 key 里的槽位换成盲编号
slot_to_id = {}
for n, it in enumerate(items, 1):
    it["id"] = f"q{n:02d}"
    slot_to_id[it["slot"]] = it["id"]
for k in key:
    k["closed_id"] = slot_to_id.pop(k.pop("closed_slot"))
    k["open_id"] = slot_to_id.pop(k.pop("open_slot"))

(ROOT / "cycle_exp_items.json").write_text(
    json.dumps({"items": [{"id": x["id"], "words": x["words"]} for x in items]},
               ensure_ascii=False, indent=1),
    encoding="utf-8",
)
(ROOT / "cycle_exp_key.json").write_text(
    json.dumps({"seed": SEED, "pairs": key,
                "order": [x["id"] for x in items],
                "params": {"strong": STRONG, "weak": WEAK, "max_degree": MAX_DEGREE}},
               ensure_ascii=False, indent=1),
    encoding="utf-8",
)

print(f"合格配对 {len(uniq)} 组，抽取 {PAIRS} 组，共 {len(items)} 题")
print("题号已盲化：页面与导出文件里看不到哪个是闭合组")
for k in key[:3]:
    print(f"  {k['pair']} [{k['stratum']}] 闭合 {k['closed_id']} {'/'.join(k['closed'])}"
          f"  | 敞开 {k['open_id']} {'/'.join(k['open'])}  差值 w_ac={k['w_ac_pos']} vs {k['w_ac_neg']}")
