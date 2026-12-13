"""阶段 0+1 离线实验方法的最小回归测试。"""
from __future__ import annotations

import importlib.util
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmark"
sys.path.insert(0, str(BENCHMARK))
sys.path.insert(0, str(ROOT / "src"))


def load_module(name: str):
    spec = importlib.util.spec_from_file_location(name, BENCHMARK / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


stage01_methods = load_module("stage01_methods")
swow_eval = load_module("swow_eval")

from leapgraph import LearningParams, learn_weights  # noqa: E402


def make_methods():
    episodes = [
        ["月色", "中秋", "思念"],
        ["月色", "中秋", "团圆"],
        ["月色", "思念", "故乡"],
        ["大树", "木材", "房屋"],
        ["大树", "房屋", "家"],
        ["木材", "房屋", "家"],
    ]
    graph = learn_weights(episodes, LearningParams(min_cooccurrence=1))
    return stage01_methods.Stage01Methods(graph, episodes)


def test_evidence_ranking_returns_concepts_and_support():
    methods = make_methods()
    ranking = methods.evidence_ranking("月色")
    assert ranking
    assert all(not node.startswith(stage01_methods.EPISODE_PREFIX) for node in ranking)
    assert methods.support_episodes("月色", "中秋") == [0, 1]


def test_second_order_signals_find_two_hop_candidates():
    methods = make_methods()
    assert "团圆" in methods.second_order_ranking("思念", "aa")
    assert "团圆" in methods.second_order_ranking("思念", "ra")


def test_hopfield_multi_cue_completion():
    methods = make_methods()
    ranking = methods.hopfield_ranking(["月色", "中秋"])
    assert ranking
    assert "月色" not in ranking
    assert "中秋" not in ranking
    assert ranking[0] in {"思念", "团圆"}


def test_swow_parser_long_and_wide_formats(tmp_path):
    long_file = tmp_path / "long.csv"
    long_file.write_text(
        "cue,response,count\n月亮,月色,12\n月亮,中秋,8\n",
        encoding="utf-8",
    )
    assert swow_eval.parse_swow(long_file)["月亮"]["月色"] == 12

    wide_file = tmp_path / "wide.csv"
    wide_file.write_text(
        "Cue,R1Raw,R2Raw,R3Raw\n月亮,月色,中秋,月色\n",
        encoding="utf-8",
    )
    parsed = swow_eval.parse_swow(wide_file)
    assert parsed["月亮"]["月色"] == 2
    assert parsed["月亮"]["中秋"] == 1


def test_swow_parser_prefers_r123_strength_table_in_zip(tmp_path):
    archive_path = tmp_path / "SWOW-ZH23.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(
            "SWOW-ZH24/SWOWZH.raw.csv",
            "cue,R1Raw,R2Raw,R3Raw\n月亮,原始,数据,表\n",
        )
        archive.writestr(
            "SWOW-ZH24/strength.SWOWZH.R123.csv",
            "cue,response,R123.Strength\n月亮,月色,0.25\n月亮,中秋,0.1\n",
        )
    parsed = swow_eval.parse_swow(archive_path)
    assert parsed["月亮"]["月色"] == 0.25
    assert "原始" not in parsed["月亮"]
