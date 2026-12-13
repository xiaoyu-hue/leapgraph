from __future__ import annotations

from leapgraph import LeapGraph, LearningParams, explorer_data, render_explorer
from leapgraph.cli import main


def make_graph() -> LeapGraph:
    lg = LeapGraph.from_episodes(
        [
            ["边界感", "尊重", "规则"],
            ["边界感", "尊重", "规则"],
            ["学习", "反馈", "复盘"],
            ["学习", "反馈", "复盘"],
            ["故事", "人物", "情节"],
            ["故事", "人物", "情节"],
        ],
        LearningParams(min_cooccurrence=1),
        episode_texts=[
            "边界感来自尊重与规则。",
            "边界感来自尊重与规则。",
            "学习需要反馈与复盘。",
            "学习需要反馈与复盘。",
            "故事包含人物与情节。",
            "故事包含人物与情节。",
        ],
        episode_sources=["notes"] * 6,
    )
    lg.annotate_concept("边界感", ["core", "boundary", "principle"])
    lg.annotate_relation("边界感", "规则", "constrains")
    return lg


def test_explorer_data_contains_roles_evidence_and_open_loops() -> None:
    data = explorer_data(make_graph())
    node = next(item for item in data["nodes"] if item["concept"] == "边界感")  # type: ignore[index]
    assert node["roles"] == ["core", "boundary", "principle"]
    assert node["evidence_ids"]
    assert data["records"][0]["text"] == "边界感来自尊重与规则。"  # type: ignore[index]
    assert data["relations"][0]["status"] == "candidate"  # type: ignore[index]
    assert data["open_loops"]  # type: ignore[index]


def test_render_explorer_is_single_file_offline_html() -> None:
    html = render_explorer(make_graph(), title="我的思维 <探索器>")
    assert "我的思维 &lt;探索器&gt;" in html
    assert "边界感来自尊重与规则" in html
    assert "导出反馈 JSON" in html
    assert "http://" not in html
    assert "https://" not in html
    assert "<script src" not in html


def test_cli_explore_writes_html(tmp_path) -> None:
    graph_path = tmp_path / "graph.json"
    output_path = tmp_path / "explorer.html"
    make_graph().save(graph_path)
    assert main(["explore", "-g", str(graph_path), "-o", str(output_path)]) == 0
    assert output_path.exists()
    assert "LeapGraph 思维探索器" in output_path.read_text(encoding="utf-8")
