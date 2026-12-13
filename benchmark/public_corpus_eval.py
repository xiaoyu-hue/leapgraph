"""LeapGraph 0.12 公共语料跨语域验证。

清单只保存来源、许可证、固定版本和规范化文本 SHA-256；原始文本下载到
benchmark/data/public/（已被 Git 忽略），不随仓库分发。

运行：
    python3 benchmark/public_corpus_eval.py --download
    python3 benchmark/public_corpus_eval.py --json benchmark/public_corpus_results.json

评测口径：
* 每类语料合并建图，段落切分、单片段最多 20 个概念；
* 偶数片段训练、奇数片段留出，留出共现 >=2 次作为自动真值；
* related 报告 P@10、MRR、Hub@10，证据层报告支撑片段覆盖率；
* walk 固定种子报告重复率、立即回头率、唯一节点率；
* 自动真值只衡量共现找回，不等于人工语义相关性。
"""

from __future__ import annotations

import argparse
import bz2
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from leapgraph import LeapGraph, WalkParams  # noqa: E402
from leapgraph.io.ingest import IngestParams, build_episode_records  # noqa: E402
from leapgraph.model import EpisodeRecord  # noqa: E402

MANIFEST = ROOT / "benchmark" / "public_corpus_manifest.json"
DATA_DIR = ROOT / "benchmark" / "data" / "public"
USER_AGENT = "LeapGraph public corpus benchmark (https://github.com/xiaoyu-hue/leapgraph)"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fetch_bytes(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(lines).strip() + "\n"


def clean_markdown(text: str) -> str:
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)
    text = re.sub(r"```.*?```", "\n", text, flags=re.S)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\{\{.*?\}\}", " ", text, flags=re.S)
    text = re.sub(r"^:::\w+.*$", "", text, flags=re.M)
    text = re.sub(r"^:::$", "", text, flags=re.M)
    text = re.sub(r"[#>*`_~|]", " ", text)
    return normalize_text(text)


def fetch_mediawiki(entry: dict[str, Any]) -> str:
    query = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "extracts",
            "explaintext": "1",
            "revids": str(entry["oldid"]),
            "format": "json",
            "formatversion": "2",
        }
    )
    url = f"https://{entry['host']}/w/api.php?{query}"
    payload = json.loads(fetch_bytes(url).decode("utf-8"))
    pages = payload.get("query", {}).get("pages", [])
    if not pages or not pages[0].get("extract"):
        raise RuntimeError(f"MediaWiki 未返回正文: {entry['id']}")
    return normalize_text(pages[0]["extract"])


def fetch_github_raw(entry: dict[str, Any]) -> str:
    path = urllib.parse.quote(entry["path"], safe="/")
    url = f"https://raw.githubusercontent.com/{entry['repo']}/{entry['commit']}/{path}"
    return clean_markdown(fetch_bytes(url).decode("utf-8"))


def fetch_tatoeba(entry: dict[str, Any]) -> tuple[str, str]:
    archive = fetch_bytes(entry["url"])
    archive_hash = hashlib.sha256(archive).hexdigest()
    raw = bz2.decompress(archive).decode("utf-8")
    rows: list[tuple[int, str]] = []
    for line in raw.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[0].isdigit():
            sentence = parts[2].strip()
            if sentence:
                rows.append((int(parts[0]), sentence))
    rows.sort()
    sample_size = int(entry["sample_size"])
    if len(rows) <= sample_size:
        selected = rows
    else:
        step = len(rows) / sample_size
        selected = [rows[int(index * step)] for index in range(sample_size)]
    return normalize_text("\n\n".join(sentence for _, sentence in selected)), archive_hash


def fetch_acl_pdf(entry: dict[str, Any]) -> str:
    pdf = fetch_bytes(f"https://aclanthology.org/{entry['anthology_id']}.pdf")
    try:
        result = subprocess.run(
            ["pdftotext", "-layout", "-", "-"],
            input=pdf,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            timeout=60,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("评测 ACL PDF 需要 pdftotext（poppler-utils）") from exc
    text = result.stdout.decode("utf-8", errors="replace")
    # 参考文献会制造大量作者、年份和会议名共现；正文验证在 References 前截断。
    text = re.split(r"\n\s*References\s*\n", text, maxsplit=1)[0]
    return normalize_text(text)


def fetch_document(entry: dict[str, Any]) -> tuple[str, str | None]:
    kind = entry["kind"]
    if kind == "mediawiki":
        return fetch_mediawiki(entry), None
    if kind == "github_raw":
        return fetch_github_raw(entry), None
    if kind == "tatoeba":
        return fetch_tatoeba(entry)
    if kind == "acl_pdf":
        return fetch_acl_pdf(entry), None
    raise ValueError(f"未知语料类型: {kind}")


def load_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def download_all(manifest: dict[str, Any], *, verify: bool = True) -> dict[str, str]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    texts: dict[str, str] = {}
    for entry in manifest["documents"]:
        text, archive_hash = fetch_document(entry)
        digest = sha256_text(text)
        if verify and entry.get("sha256") and digest != entry["sha256"]:
            raise RuntimeError(
                f"{entry['id']} 规范化文本哈希不一致: {digest} != {entry['sha256']}"
            )
        if (
            verify
            and archive_hash
            and entry.get("archive_sha256")
            and archive_hash != entry["archive_sha256"]
        ):
            raise RuntimeError(f"{entry['id']} 原始压缩包哈希不一致")
        path = DATA_DIR / f"{entry['id']}.txt"
        path.write_text(text, encoding="utf-8")
        texts[entry["id"]] = text
        print(f"下载 {entry['id']}: {len(text)} 字符 sha256={digest}")
        if archive_hash:
            print(f"  archive sha256={archive_hash}")
    return texts


def load_local(manifest: dict[str, Any]) -> dict[str, str]:
    texts: dict[str, str] = {}
    missing: list[str] = []
    for entry in manifest["documents"]:
        path = DATA_DIR / f"{entry['id']}.txt"
        if not path.exists():
            missing.append(entry["id"])
            continue
        text = path.read_text(encoding="utf-8")
        if entry.get("sha256") and sha256_text(text) != entry["sha256"]:
            raise RuntimeError(f"{entry['id']} 本地文本哈希与清单不一致")
        texts[entry["id"]] = text
    if missing:
        raise RuntimeError(
            "缺少本地公共语料: " + ", ".join(missing) + "；请先运行 --download"
        )
    return texts


def percentile(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return float(ordered[index])


def graph_stats(graph: LeapGraph) -> dict[str, Any]:
    degrees = [len(graph.graph.adjacency[node]) for node in graph.graph.nodes]
    hubs = sorted(
        ((node, len(graph.graph.adjacency[node])) for node in graph.graph.nodes),
        key=lambda item: (-item[1], item[0]),
    )[:15]
    return {
        "nodes": len(graph.graph.nodes),
        "edges": len(graph.graph.edges),
        "degree_median": statistics.median(degrees) if degrees else 0,
        "degree_p90": percentile(degrees, 0.9),
        "degree_max": max(degrees, default=0),
        "leaf_ratio": (
            sum(degree <= 1 for degree in degrees) / len(degrees) if degrees else 0.0
        ),
        "top_hubs": [{"concept": node, "degree": degree} for node, degree in hubs],
    }


def concept_stats(records: list[EpisodeRecord]) -> dict[str, Any]:
    concepts = [concept for record in records for concept in record.concepts]
    unique = set(concepts)
    return {
        "episodes": len(records),
        "concept_mentions": len(concepts),
        "unique_concepts": len(unique),
        "avg_concepts_per_episode": len(concepts) / len(records) if records else 0.0,
        "single_char_ratio": (
            sum(len(concept) == 1 for concept in concepts) / len(concepts)
            if concepts
            else 0.0
        ),
        "latin_ratio": (
            sum(bool(re.search(r"[A-Za-z]", concept)) for concept in concepts)
            / len(concepts)
            if concepts
            else 0.0
        ),
        "top_concepts": [
            {"concept": concept, "count": count}
            for concept, count in Counter(concepts).most_common(15)
        ],
    }


def heldout_eval(records: list[EpisodeRecord]) -> dict[str, Any]:
    train = [record for index, record in enumerate(records) if index % 2 == 0]
    heldout = [record for index, record in enumerate(records) if index % 2 == 1]
    if len(train) < 4 or len(heldout) < 2:
        return {"seeds": 0, "p_at_10": None, "mrr": None, "hub_at_10": None}
    graph = LeapGraph.from_records(train)
    positives: dict[str, Counter[str]] = defaultdict(Counter)
    for record in heldout:
        concepts = sorted(set(record.concepts))
        for left in concepts:
            for right in concepts:
                if left != right:
                    positives[left][right] += 1
    degrees = {node: len(graph.graph.adjacency[node]) for node in graph.graph.nodes}
    hub_threshold = percentile(list(degrees.values()), 0.99)
    p_values: list[float] = []
    rr_values: list[float] = []
    hub_values: list[float] = []
    evidence_values: list[float] = []
    examples: list[dict[str, Any]] = []
    seeds = [
        seed
        for seed, counter in positives.items()
        if seed in graph.graph.nodes
        and sum(count >= 2 for count in counter.values()) >= 3
    ]
    # 按度数分层抽样，避免只测高频枢纽；上限 80，固定排序可复现。
    seeds.sort(key=lambda seed: (degrees[seed], seed))
    if len(seeds) > 80:
        step = len(seeds) / 80
        seeds = [seeds[int(index * step)] for index in range(80)]
    for seed in seeds:
        truth = {node for node, count in positives[seed].items() if count >= 2}
        ranking = list(graph.related(seed).ranking[:10])
        hits = [node in truth for node in ranking]
        p_values.append(sum(hits) / 10)
        rr_values.append(
            next((1 / (index + 1) for index, hit in enumerate(hits) if hit), 0.0)
        )
        hub_values.append(
            sum(degrees.get(node, 0) >= hub_threshold for node in ranking) / 10
        )
        evidence = graph.related_evidence(seed, support_limit=1)
        evidence_values.append(
            sum(bool(item.support) for item in evidence.items[:10]) / 10
        )
        if len(examples) < 8:
            examples.append(
                {
                    "seed": seed,
                    "degree": degrees[seed],
                    "related": ranking,
                    "evidence_related": [item.concept for item in evidence.items[:10]],
                }
            )
    return {
        "seeds": len(seeds),
        "p_at_10": statistics.mean(p_values) if p_values else None,
        "mrr": statistics.mean(rr_values) if rr_values else None,
        "hub_at_10": statistics.mean(hub_values) if hub_values else None,
        "evidence_support_at_10": (
            statistics.mean(evidence_values) if evidence_values else None
        ),
        "examples": examples,
    }


def walk_eval(graph: LeapGraph) -> dict[str, Any]:
    nodes = sorted(
        graph.graph.nodes,
        key=lambda node: (len(graph.graph.adjacency[node]), node),
    )
    candidates = [node for node in nodes if len(graph.graph.adjacency[node]) >= 3]
    if len(candidates) > 40:
        step = len(candidates) / 40
        candidates = [candidates[int(index * step)] for index in range(40)]
    repeats: list[float] = []
    backtracks: list[float] = []
    uniques: list[float] = []
    for index, seed in enumerate(candidates):
        result = graph.walk(seed, WalkParams(steps=20, seed=20261213 + index))
        path = list(result.path)
        if len(path) < 2:
            continue
        repeats.append(1 - len(set(path)) / len(path))
        uniques.append(len(set(path)) / len(path))
        backtracks.append(
            sum(path[i] == path[i - 2] for i in range(2, len(path)))
            / max(1, len(path) - 2)
        )
    return {
        "seeds": len(repeats),
        "repeat_ratio": statistics.mean(repeats) if repeats else None,
        "backtrack_ratio": statistics.mean(backtracks) if backtracks else None,
        "unique_ratio": statistics.mean(uniques) if uniques else None,
    }


def evaluate_domain(
    domain: str, entries: list[dict[str, Any]], texts: dict[str, str]
) -> dict[str, Any]:
    started = time.perf_counter()
    records: list[EpisodeRecord] = []
    documents: list[dict[str, Any]] = []
    params = IngestParams(unit="paragraph", max_terms=20)
    for entry in entries:
        text = texts[entry["id"]]
        doc_records = build_episode_records(text, params, source=entry["id"])
        # 全局重编号，保留 source 作为文档出处。
        offset = len(records)
        records.extend(
            EpisodeRecord(
                id=offset + record.id,
                concepts=record.concepts,
                text=record.text,
                source=entry["id"],
                offset=record.offset,
            )
            for record in doc_records
        )
        documents.append(
            {
                "id": entry["id"],
                "title": entry["title"],
                "chars": len(text),
                "episodes": len(doc_records),
                "unique_concepts": len(
                    {concept for record in doc_records for concept in record.concepts}
                ),
                "license": entry["license"],
                "source_url": entry["source_url"],
            }
        )
    graph = LeapGraph.from_records(records)
    build_seconds = time.perf_counter() - started
    query_started = time.perf_counter()
    heldout = heldout_eval(records)
    walk = walk_eval(graph)
    return {
        "domain": domain,
        "documents": documents,
        "chars": sum(len(texts[entry["id"]]) for entry in entries),
        "build_seconds": build_seconds,
        "eval_seconds": time.perf_counter() - query_started,
        "concepts": concept_stats(records),
        "graph": graph_stats(graph),
        "heldout": heldout,
        "walk": walk,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="LeapGraph 0.12 公共语料跨语域验证")
    parser.add_argument("--download", action="store_true", help="下载并校验固定快照")
    parser.add_argument(
        "--print-hashes",
        action="store_true",
        help="下载但不校验清单哈希，用于首次固定快照",
    )
    parser.add_argument("--json", type=Path, help="把完整结果写入 JSON")
    args = parser.parse_args()
    manifest = load_manifest()
    if args.download or args.print_hashes:
        texts = download_all(manifest, verify=not args.print_hashes)
        if args.print_hashes:
            return 0
    else:
        texts = load_local(manifest)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in manifest["documents"]:
        grouped[entry["domain"]].append(entry)
    results = {
        "snapshot_date": manifest["snapshot_date"],
        "protocol": {
            "ingest_unit": "paragraph",
            "max_terms": 20,
            "heldout": "偶数片段训练，奇数片段留出；留出共现 >=2 为自动真值",
            "note": "自动真值衡量共现找回，不等于人工语义相关性；原始文本不入库。",
        },
        "domains": [
            evaluate_domain(domain, entries, texts)
            for domain, entries in grouped.items()
        ],
    }
    for domain in results["domains"]:
        heldout = domain["heldout"]
        print(
            f"{domain['domain']}: {domain['chars']} 字符, "
            f"{domain['concepts']['episodes']} 片段, "
            f"{domain['graph']['nodes']} 节点/{domain['graph']['edges']} 边, "
            f"P@10={heldout['p_at_10']}, Hub@10={heldout['hub_at_10']}, "
            f"walk重复={domain['walk']['repeat_ratio']}"
        )
    if args.json:
        args.json.write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"结果已写入 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
