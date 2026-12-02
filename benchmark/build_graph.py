"""用固化的鲁迅小说集重建图，输出可逐项核对的基准指标。

运行：python3 benchmark/build_graph.py
产出：benchmark/graph.json（图）、benchmark/metrics.json（指标）

语料是公版鲁迅小说（《呐喊》《彷徨》《故事新编》），从
https://github.com/Ac-heron/luxun.git 的 b859e504 快照固化到 corpus/。
清洗规则与建图参数全部写在本文件里，任何人 clone 仓库即可复现。
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from leapgraph import (  # noqa: E402
    IngestParams,
    LearningParams,
    LeapGraph,
    build_episodes,
    learn_weights,
)

BOOKS = ("呐喊", "彷徨", "故事新编")

# 目录、页眉、围栏、纯数字行等噪声。
NOISE = re.compile(r"^\s*(```.*|·鲁迅·|鲁迅|〔.*?〕|\d{1,3})\s*$")
# 元文本讨论"怎么写"而非"写了什么"，混入会污染主题关联。
META = re.compile(r"(目录|自序|序言|后记|题记|跋|附录|小引)")

# 只把全角字母数字转半角，不碰中文标点（NFKC 会把「，」变「,」，破坏分句）。
_FULL2HALF = {c: c - 0xFEE0 for c in
              (*range(0xFF10, 0xFF1A), *range(0xFF21, 0xFF3B), *range(0xFF41, 0xFF5B))}

# 语料预处理层的注释标记。库内 strip_appendix 更完整，这里先做一次粗剥离，
# 双击剥离是幂等的；保留这一层是为了与原实验脚本逐字节一致。
_NOTE_MARK = re.compile(
    r"^(?:〔\d{1,2}〕|[⑴-⒇]|[①-⑳]|[（(][⑴-⒇][）)]|[（(]\d{1,2}[）)])"
)


def normalize(text: str) -> str:
    return text.translate(_FULL2HALF)


def _is_note(line: str) -> bool:
    s = line.strip()
    if not _NOTE_MARK.match(s):
        return False
    return len(_NOTE_MARK.sub("", s, count=1).strip(" 　:：")) >= 4


def strip_notes(text: str) -> str:
    """切掉文末注释区。密度判据：每条注释平均不超过 6 个非空行。"""
    lines = text.splitlines()
    idxs = [i for i, line in enumerate(lines) if line.strip()]
    notes = [i for i in idxs if _is_note(lines[i])]
    if len(notes) < 3:
        return text
    for cand in notes:
        seg = [i for i in idxs if i >= cand]
        n = sum(1 for i in seg if _is_note(lines[i]))
        if n >= 3 and len(seg) / n <= 6:
            return "\n".join(lines[:cand])
    return text


def clean_md(text: str) -> str:
    """把 md 源文件整理成以空行分段的纯文本。"""
    paras: list[str] = []
    cur: list[str] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip() or NOISE.match(line):
            if cur:
                paras.append("".join(cur))
                cur = []
            continue
        if line.startswith("　　") or line.startswith("    "):
            if cur:
                paras.append("".join(cur))
                cur = []
            cur.append(line.strip())
        else:
            cur.append(line.strip())
    if cur:
        paras.append("".join(cur))
    return "\n\n".join(p for p in paras if len(p) >= 10)


def build_corpus() -> tuple[str, list[str]]:
    parts: list[str] = []
    skipped: list[str] = []
    hashes: list[str] = []
    for book in BOOKS:
        for path in sorted((ROOT / "corpus" / book).glob("*.md")):
            if META.search(path.stem):
                skipped.append(f"{book}/{path.stem}")
                continue
            raw = path.read_text(encoding="utf-8", errors="ignore")
            hashes.append(hashlib.sha256(raw.encode("utf-8")).hexdigest())
            parts.append(clean_md(strip_notes(raw)))
    text = normalize("\n\n".join(parts))
    return text, skipped


def main() -> None:
    text, skipped = build_corpus()
    params = IngestParams(
        unit="paragraph",
        max_terms=20,
        userdict=str(ROOT / "userdict.txt"),
    )
    episodes = build_episodes(text, params)
    learn_params = LearningParams(min_cooccurrence=2)
    graph = learn_weights(episodes, learn_params)
    lg = LeapGraph(graph, learn_params)
    lg.save(str(ROOT / "graph.json"))

    back = LeapGraph.load(str(ROOT / "graph.json")).graph
    metrics = {
        "corpus_chars": len(text),
        "corpus_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "skipped_meta_files": skipped,
        "episodes": len(episodes),
        "nodes": len(list(back.nodes)),
        "edges": len(back.to_edges()),
        "ingest_params": {
            "unit": params.unit,
            "max_terms": params.max_terms,
            "strip_appendix": params.strip_appendix,
            "min_cooccurrence": learn_params.min_cooccurrence,
        },
    }
    (ROOT / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"语料字符 {metrics['corpus_chars']:,} · 片段 {metrics['episodes']:,}")
    print(f"节点 {metrics['nodes']:,} · 边 {metrics['edges']:,}")
    print(f"跳过元文本 {len(skipped)} 篇")
    print(f"语料 SHA-256 {metrics['corpus_sha256']}")


if __name__ == "__main__":
    main()
