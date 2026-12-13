from __future__ import annotations

import json

from leapgraph import LeapGraph, LearningParams
from leapgraph.cli import main
from leapgraph.io.ingest import IngestParams, build_episode_records


def tokenizer(text: str):
    return [(word, "n") for word in text.replace("。", " ").split()]


def test_aliases_normalize_concepts_but_keep_evidence_text() -> None:
    records = build_episode_records(
        "滑鼠 屏幕 滑鼠。鼠标 键盘。",
        IngestParams(normalize_script="none", aliases={"滑鼠": "鼠标"}),
        tokenizer,
        source="notes.md",
        source_kind="notes",
    )
    assert records[0].concepts == ("鼠标", "屏幕")
    assert records[0].text == "滑鼠 屏幕 滑鼠"
    assert records[0].source_kind == "notes"


def test_source_summary_and_records_by_kind() -> None:
    lg = LeapGraph.from_text(
        "边界感 尊重 规则。边界感 尊重 规则。学习 反馈 复盘。学习 反馈 复盘。故事 人物 情节。故事 人物 情节。",
        LearningParams(min_cooccurrence=1),
        IngestParams(normalize_script="none"),
        tokenizer,
        source_kind="chat",
    )
    assert lg.source_summary()["chat"]["records"] == 6
    assert len(lg.records_by_source_kind("chat")) == 6
    assert lg.records_by_source_kind("notes") == ()


def test_source_kind_round_trip(tmp_path) -> None:
    lg = LeapGraph.from_text(
        "边界感 尊重 规则。边界感 尊重 规则。学习 反馈 复盘。学习 反馈 复盘。故事 人物 情节。故事 人物 情节。",
        LearningParams(min_cooccurrence=1),
        IngestParams(normalize_script="none", aliases={"边界感": "边界"}),
        tokenizer,
        source_kind="notes",
    )
    path = tmp_path / "graph.json"
    lg.save(path)
    loaded = LeapGraph.load(path)
    assert loaded.records[0].source_kind == "notes"
    assert "边界" in loaded.graph.nodes
    assert "边界感" not in loaded.graph.nodes


def test_cli_ingest_source_kind_and_alias(tmp_path) -> None:
    source = tmp_path / "input.txt"
    output = tmp_path / "episodes.json"
    source.write_text("滑鼠连接屏幕，鼠标控制光标。", encoding="utf-8")
    assert main([
        "ingest", "-i", str(source), "-o", str(output),
        "--source-kind", "notes", "--alias", "滑鼠=鼠标",
    ]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["meta"]["source_kind"] == "notes"
    assert payload["meta"]["aliases"] == {"滑鼠": "鼠标"}
    assert payload["episodes"][0]["source_kind"] == "notes"
    assert "鼠标" in payload["episodes"][0]["concepts"]
    assert "滑鼠" not in payload["episodes"][0]["concepts"]
