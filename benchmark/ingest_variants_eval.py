"""LeapGraph 0.12 摄入变体对照：简繁归一 × jieba HMM。

四组变体：
* baseline：不转换，jieba 词性分词开启 HMM（当前默认）；
* t2s：OpenCC t2s 转简体后分词，开启 HMM；
* no_hmm：不转换，关闭 HMM；
* t2s_no_hmm：OpenCC t2s 转简体后分词，关闭 HMM。

公共语料原始文本只从 benchmark/data/public/ 读取；先运行
public_corpus_eval.py --download 准备。转换只作用于分词输入，
EpisodeRecord.text 仍保留原文。

运行：
    python3 benchmark/ingest_variants_eval.py \
        --json benchmark/ingest_variants_results.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmark"))

from leapgraph import LeapGraph  # noqa: E402
from leapgraph.io.ingest import IngestParams, Tokenizer, build_episode_records  # noqa: E402
from leapgraph.model import EpisodeRecord  # noqa: E402
from public_corpus_eval import (  # noqa: E402
    concept_stats,
    graph_stats,
    heldout_eval,
    load_local,
    load_manifest,
    walk_eval,
)

VARIANTS: dict[str, dict[str, bool]] = {
    "baseline": {"t2s": False, "hmm": True},
    "t2s": {"t2s": True, "hmm": True},
    "no_hmm": {"t2s": False, "hmm": False},
    "t2s_no_hmm": {"t2s": True, "hmm": False},
}


def make_tokenizer(*, t2s: bool, hmm: bool, converter: Any) -> Tokenizer:
    import jieba.posseg as pseg

    def tokenize(text: str) -> list[tuple[str, str]]:
        if t2s:
            text = converter.convert(text)
        return [(word, flag) for word, flag in pseg.cut(text, HMM=hmm)]

    return tokenize


def alias_stats(records: list[EpisodeRecord], converter: Any) -> dict[str, Any]:
    counts = Counter(concept for record in records for concept in record.concepts)
    groups: dict[str, list[str]] = defaultdict(list)
    for concept in counts:
        groups[converter.convert(concept)].append(concept)
    merged = {
        canonical: sorted(forms)
        for canonical, forms in groups.items()
        if len(forms) > 1
    }
    examples = sorted(
        merged.items(),
        key=lambda item: (-sum(counts[form] for form in item[1]), item[0]),
    )[:12]
    return {
        "alias_groups": len(merged),
        "alias_forms": sum(len(forms) for forms in merged.values()),
        "examples": [
            {
                "canonical": canonical,
                "forms": [
                    {"concept": form, "count": counts[form]} for form in forms
                ],
            }
            for canonical, forms in examples
        ],
    }


def evaluate_records(
    records: list[EpisodeRecord], *, chars: int, build_seconds: float, converter: Any
) -> dict[str, Any]:
    graph = LeapGraph.from_records(records)
    heldout = heldout_eval(records)
    return {
        "chars": chars,
        "build_seconds": build_seconds,
        "chars_per_second": chars / build_seconds if build_seconds else None,
        "concepts": concept_stats(records),
        "aliases": alias_stats(records, converter),
        "graph": graph_stats(graph),
        "heldout": heldout,
        "walk": walk_eval(graph),
    }


def build_public_records(
    entries: list[dict[str, Any]], texts: dict[str, str], tokenizer: Tokenizer
) -> list[EpisodeRecord]:
    records: list[EpisodeRecord] = []
    # 变体脚本自行控制转换与 HMM，避免库默认简繁归一污染 baseline。
    params = IngestParams(unit="paragraph", max_terms=20, normalize_script="none")
    for entry in entries:
        built = build_episode_records(
            texts[entry["id"]], params, tokenizer=tokenizer, source=entry["id"]
        )
        for record in built:
            records.append(
                EpisodeRecord(
                    id=len(records),
                    concepts=record.concepts,
                    text=record.text,
                    source=record.source,
                    offset=record.offset,
                )
            )
    return records


def evaluate_public(converter: Any) -> dict[str, Any]:
    manifest = load_manifest()
    texts = load_local(manifest)
    domains: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in manifest["documents"]:
        domains[entry["domain"]].append(entry)

    results: dict[str, Any] = {}
    for variant, config in VARIANTS.items():
        tokenizer = make_tokenizer(converter=converter, **config)
        results[variant] = {}
        for domain, entries in domains.items():
            chars = sum(len(texts[entry["id"]]) for entry in entries)
            start = time.perf_counter()
            records = build_public_records(entries, texts, tokenizer)
            elapsed = time.perf_counter() - start
            result = evaluate_records(
                records, chars=chars, build_seconds=elapsed, converter=converter
            )
            results[variant][domain] = result
            heldout = result["heldout"]
            print(
                f"{variant} {domain}: {elapsed:.2f}s "
                f"nodes={result['graph']['nodes']} edges={result['graph']['edges']} "
                f"P@10={heldout['p_at_10']} walk={result['walk']['repeat_ratio']}",
                flush=True,
            )
    return results


def evaluate_luxun(converter: Any) -> dict[str, Any]:
    import jieba
    from build_graph import build_corpus

    text, _ = build_corpus()
    jieba.load_userdict(str(ROOT / "benchmark" / "userdict.txt"))
    dict_words = [
        line.split()[0]
        for line in (ROOT / "benchmark" / "userdict.txt").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    results: dict[str, Any] = {}
    for variant, config in VARIANTS.items():
        tokenizer = make_tokenizer(converter=converter, **config)
        params = IngestParams(
            unit="paragraph", max_terms=20, normalize_script="none"
        )
        start = time.perf_counter()
        records = build_episode_records(text, params, tokenizer=tokenizer)
        elapsed = time.perf_counter() - start
        result = evaluate_records(
            records, chars=len(text), build_seconds=elapsed, converter=converter
        )
        nodes = {concept for record in records for concept in record.concepts}
        # 图节点只包含共现达标概念；专名覆盖按图节点口径与 health.py 一致。
        graph_nodes = set(LeapGraph.from_records(records).graph.nodes)
        result["proper_coverage"] = {
            "covered": sum(word in graph_nodes for word in dict_words),
            "total": len(dict_words),
            "missing": [word for word in dict_words if word not in graph_nodes],
        }
        result["concept_nodes_before_edge_filter"] = len(nodes)
        results[variant] = result
        print(
            f"{variant} luxun: {elapsed:.2f}s nodes={result['graph']['nodes']} "
            f"edges={result['graph']['edges']} P@10={result['heldout']['p_at_10']}",
            flush=True,
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="简繁归一与 jieba HMM 摄入对照")
    parser.add_argument("--json", type=Path, help="完整结果 JSON 输出路径")
    args = parser.parse_args()

    try:
        import jieba
        import opencc
    except ImportError as exc:
        raise SystemExit(
            "对照实验需要 jieba 与 opencc-py：pip install jieba opencc-py"
        ) from exc

    # 预热词典与转换器，避免首个变体承担一次性加载成本。
    list(jieba.cut("预热分词词典"))
    converter = opencc.OpenCC("t2s")
    converter.convert("預熱轉換器")

    payload = {
        "protocol": {
            "variants": VARIANTS,
            "conversion": "OpenCC t2s before tokenization; evidence text unchanged",
            "public_corpus": "benchmark/public_corpus_manifest.json fixed snapshot",
            "heldout": "even episodes train, odd episodes held out, positives >=2",
        },
        "public": evaluate_public(converter),
        "luxun": evaluate_luxun(converter),
    }
    if args.json:
        args.json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"结果已写入 {args.json}")


if __name__ == "__main__":
    main()
