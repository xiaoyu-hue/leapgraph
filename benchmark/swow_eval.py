"""SWOW-ZH 外部联想基准。

数据许可为 CC BY-NC-ND 3.0：本仓库不分发数据。使用者从官方页面下载后，
把本地文件路径传给 --data。支持 CSV/TSV/ZIP，兼容两类常见格式：
1. 长表：cue/response/count（也认 Cue/Response/Frequency 等列名）；
2. 宽表：Cue/R1Raw/R2Raw/R3Raw，或 Cue/R1/R2/R3。

评测用全量鲁迅图预测现代普通话自由联想，语域偏移是结果的一部分，
不能把低分直接解释成算法无效，也不能把高分解释成语义质量已证明。
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "src"))

from build_graph import build_corpus  # noqa: E402
from stage01_eval import METHODS, NAMES, print_table, score_case, summarize  # noqa: E402
from stage01_methods import Stage01Methods  # noqa: E402

from leapgraph import IngestParams, LearningParams, build_episodes, learn_weights  # noqa: E402

CUE_COLUMNS = {"cue", "cueword", "cue_word", "stimulus", "prompt", "提示词", "线索词"}
RESPONSE_COLUMNS = {"response", "resp", "association", "answer", "反应词", "联想词"}
COUNT_COLUMNS = {
    "count", "frequency", "freq", "n", "strength", "次数", "频次",
    "r1_strength", "r123_strength",
}
WIDE_RESPONSE_COLUMNS = {
    "r1", "r2", "r3", "r1raw", "r2raw", "r3raw",
    "response1", "response2", "response3",
}


def _normalize_column(name: str) -> str:
    return name.strip().lower().replace(" ", "").replace("-", "_").replace(".", "_")


def _read_text(path: Path) -> str:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            candidates = [
                name for name in archive.namelist()
                if name.lower().endswith((".csv", ".tsv", ".txt"))
                and not name.endswith("/")
            ]
            if not candidates:
                raise ValueError("ZIP 里没有 CSV/TSV/TXT 文件")
            # 官方 ZIP 优先用 R123 聚合强度表，避免误读含参与者字段的原始表；
            # 其次 preprocessed / balanced，最后才用体积最大的表格文件。
            def preference(name: str) -> int:
                lower = name.lower()
                if "strength" in lower and "r123" in lower:
                    return 0
                if "strength" in lower:
                    return 1
                if "preprocess" in lower or "balanced" in lower:
                    return 2
                return 3

            chosen = min(
                candidates,
                key=lambda name: (
                    preference(name),
                    -archive.getinfo(name).file_size,
                ),
            )
            return archive.read(chosen).decode("utf-8-sig", errors="ignore")
    return path.read_text(encoding="utf-8-sig", errors="ignore")


def parse_swow(path: Path) -> dict[str, Counter[str]]:
    """解析 SWOW 文件为 cue -> response Counter。"""
    text = _read_text(path)
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
    except csv.Error:
        dialect = csv.excel_tab if "\t" in sample.splitlines()[0] else csv.excel
    reader = csv.DictReader(io.StringIO(text), dialect=dialect)
    if not reader.fieldnames:
        raise ValueError("SWOW 文件没有表头")

    columns = {_normalize_column(name): name for name in reader.fieldnames if name}
    cue_column = next((columns[name] for name in columns if name in CUE_COLUMNS), None)
    if cue_column is None:
        raise ValueError(f"找不到 cue 列，实际列名：{reader.fieldnames}")
    response_column = next(
        (columns[name] for name in columns if name in RESPONSE_COLUMNS), None
    )
    count_column = next((columns[name] for name in columns if name in COUNT_COLUMNS), None)
    wide_columns = [
        columns[name] for name in sorted(columns) if name in WIDE_RESPONSE_COLUMNS
    ]
    if response_column is None and not wide_columns:
        raise ValueError(f"找不到 response 列，实际列名：{reader.fieldnames}")

    associations: dict[str, Counter[str]] = defaultdict(Counter)
    for row in reader:
        cue = (row.get(cue_column) or "").strip()
        if not cue:
            continue
        if response_column is not None:
            response = (row.get(response_column) or "").strip()
            if not response or response == cue:
                continue
            count = 1.0
            if count_column:
                try:
                    count = float(row.get(count_column) or 1.0)
                except ValueError:
                    count = 1.0
            associations[cue][response] += count
        else:
            for column in wide_columns:
                response = (row.get(column) or "").strip()
                if response and response != cue:
                    associations[cue][response] += 1.0
    if not associations:
        raise ValueError("SWOW 文件解析后没有有效联想")
    return dict(associations)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="本地 SWOW-ZH CSV/TSV/ZIP")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--extra-weight", type=float, default=0.05)
    parser.add_argument("--evidence-weight", type=float, default=0.3)
    parser.add_argument("--min-responses", type=int, default=3)
    args = parser.parse_args()

    associations = parse_swow(args.data)
    text, _ = build_corpus()
    episodes = build_episodes(
        text,
        IngestParams(
            unit="paragraph",
            max_terms=20,
            userdict=str(ROOT / "userdict.txt"),
        ),
    )
    graph = learn_weights(episodes, LearningParams(min_cooccurrence=2))
    methods = Stage01Methods(graph, episodes)
    hub_set = set(
        sorted(methods.degree, key=lambda n: -methods.degree[n])[
            : max(1, len(methods.degree) // 100)
        ]
    )
    frequency_ranking = sorted(graph.nodes, key=lambda n: (-methods.doc_freq[n], n))

    rows: dict[str, list[dict[str, float]]] = {
        method: [] for method in METHODS + ["frequency"]
    }
    cue_total = len(associations)
    cue_in_graph = 0
    response_total = 0
    response_in_graph = 0

    for cue, responses in associations.items():
        response_total += len(responses)
        response_in_graph += sum(response in graph.nodes for response in responses)
        if cue not in graph.nodes:
            continue
        cue_in_graph += 1
        grades = {
            response: float(count)
            for response, count in responses.items()
            if response in graph.nodes and response != cue
        }
        if len(grades) < args.min_responses:
            continue
        neighbors = set(graph.adjacency[cue])
        rankings = methods.rankings(
            cue,
            extra_weight=args.extra_weight,
            evidence_weight=args.evidence_weight,
        )
        for method in METHODS:
            rows[method].append(
                score_case(rankings[method], grades, neighbors, hub_set, methods.doc_freq)
            )
        rows["frequency"].append(
            score_case(
                [node for node in frequency_ranking if node != cue],
                grades,
                neighbors,
                hub_set,
                methods.doc_freq,
            )
        )

    evaluated = len(rows["baseline"])
    summary = {method: summarize(values) for method, values in rows.items()}
    print("# SWOW-ZH 外部联想基准")
    print(f"\n数据文件：{args.data.name}（本地文件，未随仓库分发）")
    print(f"cue 总数 {cue_total}，图中 cue {cue_in_graph}，实际评测 {evaluated}。")
    print(
        f"response 词表覆盖：{response_in_graph}/{response_total} "
        f"= {response_in_graph / response_total:.3f}"
    )
    print("注意：鲁迅语料与现代普通话自由联想存在语域偏移。")
    if evaluated:
        print_table("SWOW-ZH", summary)
    else:
        print("\n没有足够交集可评测。先检查数据格式、cue 覆盖与 min-responses。")

    result = {
        "data_file": args.data.name,
        "cue_total": cue_total,
        "cue_in_graph": cue_in_graph,
        "evaluated": evaluated,
        "response_total": response_total,
        "response_in_graph": response_in_graph,
        "extra_weight": args.extra_weight,
        "evidence_weight": args.evidence_weight,
        "methods": summary,
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\n结果已写入 {args.json}")
    return 0 if evaluated else 2


if __name__ == "__main__":
    raise SystemExit(main())
