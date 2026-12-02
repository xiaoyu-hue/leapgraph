"""cli.py 单元测试：子命令帮助、demo 无外部数据跑通、退出码映射。"""

import json

import pytest

from leapgraph import __version__
from leapgraph.cli import main


class TestHelpAndVersion:
    def test_help(self, capsys):
        # argparse 的 --help 会抛 SystemExit(0)，这是标准行为
        with pytest.raises(SystemExit) as exc:
            main(["--help"])
        assert exc.value.code == 0

    def test_version(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main(["--version"])
        assert exc.value.code == 0
        assert __version__ in capsys.readouterr().out

    def test_no_command_prints_help(self, capsys):
        assert main([]) == 0
        assert "usage" in capsys.readouterr().out.lower()

    @pytest.mark.parametrize("cmd", ["learn", "walk", "cycles", "diffuse", "related", "demo", "ingest"])
    def test_subcommand_help(self, cmd, capsys):
        with pytest.raises(SystemExit) as exc:
            main([cmd, "--help"])
        assert exc.value.code == 0


class TestDemo:
    def test_demo_runs(self, capsys):
        """AC-07-3：demo 无外部数据跑通全流程。"""
        assert main(["demo"]) == 0
        out = capsys.readouterr().out
        assert "学习结果" in out
        assert "从月色跳跃" in out
        assert "闭环" in out


class TestCommands:
    def test_learn_walk_cycles(self, tmp_path, capsys):
        data = tmp_path / "ep.json"
        data.write_text(json.dumps({"episodes": [["a", "b", "c"], ["a", "b", "c"]]}),
                        encoding="utf-8")
        graph = tmp_path / "g.json"
        assert main(["learn", "-i", str(data), "-o", str(graph)]) == 0
        assert graph.exists()
        assert main(["walk", "-g", str(graph), "-s", "a", "-n", "2", "--seed", "1"]) == 0
        assert main(["cycles", "-g", str(graph)]) == 0

    def test_diffuse_ranks_neighbors(self, tmp_path, capsys):
        data = tmp_path / "ep.json"
        data.write_text(json.dumps({"episodes": [["a", "b"], ["a", "b"], ["a", "b"]]}),
                        encoding="utf-8")
        graph = tmp_path / "g.json"
        assert main(["learn", "-i", str(data), "-o", str(graph)]) == 0
        capsys.readouterr()  # 丢弃 learn 的输出，只看 diffuse
        assert main(["diffuse", "-g", str(graph), "-s", "a", "-k", "1"]) == 0
        first = capsys.readouterr().out.strip().splitlines()[0]
        assert first.startswith("1. b")

    def test_diffuse_bad_seed_exit_code(self, tmp_path, capsys):
        data = tmp_path / "ep.json"
        data.write_text(json.dumps({"episodes": [["a", "b"]] * 3}), encoding="utf-8")
        graph = tmp_path / "g.json"
        assert main(["learn", "-i", str(data), "-o", str(graph)]) == 0
        assert main(["diffuse", "-g", str(graph), "-s", "不存在"]) == 4
        assert "扩散参数错误" in capsys.readouterr().err

    def test_related_ranks_neighbors(self, tmp_path, capsys):
        data = tmp_path / "ep.json"
        data.write_text(json.dumps({"episodes": [["a", "b"], ["a", "b"], ["a", "b"]]}),
                        encoding="utf-8")
        graph = tmp_path / "g.json"
        assert main(["learn", "-i", str(data), "-o", str(graph)]) == 0
        capsys.readouterr()  # 丢弃 learn 的输出
        assert main(["related", "-g", str(graph), "-s", "a", "-k", "1"]) == 0
        first = capsys.readouterr().out.strip().splitlines()[0]
        assert first.startswith("1. b")

    def test_related_reports_strategy(self, tmp_path, capsys):
        # 两个节点各度 1，种子孤立 → 应走扩散补全
        data = tmp_path / "ep.json"
        data.write_text(json.dumps({"episodes": [["a", "b"]] * 3}), encoding="utf-8")
        graph = tmp_path / "g.json"
        assert main(["learn", "-i", str(data), "-o", str(graph)]) == 0
        capsys.readouterr()
        assert main(["related", "-g", str(graph), "-s", "a"]) == 0
        assert "扩散补全" in capsys.readouterr().err

    def test_related_bad_seed_exit_code(self, tmp_path, capsys):
        data = tmp_path / "ep.json"
        data.write_text(json.dumps({"episodes": [["a", "b"]] * 3}), encoding="utf-8")
        graph = tmp_path / "g.json"
        assert main(["learn", "-i", str(data), "-o", str(graph)]) == 0
        assert main(["related", "-g", str(graph), "-s", "不存在"]) == 4
        assert "起点错误" in capsys.readouterr().err

    def test_bad_start_exit_code(self, tmp_path, capsys):
        graph = tmp_path / "g.json"
        graph.write_text(json.dumps({
            "version": "0.1", "nodes": ["a"],
            "edges": [], "params": {}
        }), encoding="utf-8")
        code = main(["walk", "-g", str(graph), "-s", "不存在"])
        assert code == 4
        assert "起点错误" in capsys.readouterr().err

    def test_missing_file_exit_code(self, capsys):
        code = main(["learn", "-i", "/nonexistent/x.json", "-o", "/tmp/g.json"])
        assert code == 2
        assert "数据错误" in capsys.readouterr().err

    def test_bad_version_exit_code(self, tmp_path, capsys):
        graph = tmp_path / "g.json"
        graph.write_text(json.dumps({"version": "9.0"}), encoding="utf-8")
        code = main(["cycles", "-g", str(graph)])
        assert code == 3
        assert "版本错误" in capsys.readouterr().err


class TestIngest:
    def test_ingest_produces_episodes(self, tmp_path, capsys):
        pytest.importorskip("jieba")
        src = tmp_path / "a.txt"
        src.write_text("窗外的月亮很亮，我想起了遥远的故乡。\n月光洒在老屋上。", encoding="utf-8")
        out = tmp_path / "ep.json"
        assert main(["ingest", "-i", str(src), "-o", str(out)]) == 0
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["episodes"]
        flat = [w for e in payload["episodes"] for w in e]
        assert "月亮" in flat
        assert payload["meta"]["episode_count"] == len(payload["episodes"])

    def test_ingest_output_feeds_learn(self, tmp_path, capsys):
        pytest.importorskip("jieba")
        src = tmp_path / "a.txt"
        src.write_text("月亮 故乡 月亮 故乡。月亮 故乡 月亮 故乡。" * 3, encoding="utf-8")
        ep = tmp_path / "ep.json"
        graph = tmp_path / "g.json"
        assert main(["ingest", "-i", str(src), "-o", str(ep)]) == 0
        assert main(["learn", "-i", str(ep), "-o", str(graph)]) == 0
        assert graph.exists()

    def test_ingest_empty_result_exit_code(self, tmp_path, capsys):
        pytest.importorskip("jieba")
        src = tmp_path / "a.txt"
        src.write_text("的。了。是。", encoding="utf-8")
        code = main(["ingest", "-i", str(src), "-o", str(tmp_path / "ep.json")])
        assert code == 2
        assert "未提取到任何片段" in capsys.readouterr().err

    def test_ingest_strips_appendix_by_default(self, tmp_path):
        pytest.importorskip("jieba")
        src = tmp_path / "a.txt"
        src.write_text(
            "女娲醒来了，天地间一片混沌。\n"
            "〔１〕本篇最初发表于《晨报四周纪念增刊》，署名鲁迅。\n"
            "〔２〕女娲 神话传说中的人类始祖，见于《说文》等书。\n"
            "〔３〕伊 指女娲，五四时期常以「伊」代「她」。\n",
            encoding="utf-8",
        )
        out = tmp_path / "ep.json"
        assert main(["ingest", "-i", str(src), "-o", str(out)]) == 0
        flat = [w for e in json.loads(out.read_text(encoding="utf-8"))["episodes"] for w in e]
        assert "女娲" in flat
        assert "增刊" not in flat
        assert "说文" not in flat

    def test_ingest_keep_appendix_flag(self, tmp_path):
        pytest.importorskip("jieba")
        src = tmp_path / "a.txt"
        src.write_text(
            "女娲醒来了，天地间一片混沌。\n"
            "〔１〕本篇最初发表于《晨报四周纪念增刊》，署名鲁迅。\n"
            "〔２〕女娲 神话传说中的人类始祖，见于《说文》等书。\n"
            "〔３〕伊 指女娲，五四时期常以「伊」代「她」。\n",
            encoding="utf-8",
        )
        out = tmp_path / "ep.json"
        assert main(["ingest", "-i", str(src), "-o", str(out), "--keep-appendix"]) == 0
        flat = [w for e in json.loads(out.read_text(encoding="utf-8"))["episodes"] for w in e]
        assert "增刊" in flat

    def test_ingest_missing_file_exit_code(self, tmp_path, capsys):
        code = main(["ingest", "-i", str(tmp_path / "nope.txt"), "-o", str(tmp_path / "x.json")])
        assert code == 2
        assert "文本错误" in capsys.readouterr().err

    def test_ingest_missing_userdict_exit_code(self, tmp_path, capsys):
        pytest.importorskip("jieba")
        src = tmp_path / "a.txt"
        src.write_text("月亮 故乡", encoding="utf-8")
        code = main([
            "ingest", "-i", str(src), "-o", str(tmp_path / "ep.json"),
            "--userdict", str(tmp_path / "nope.dict"),
        ])
        assert code == 2
        assert "自定义词典不存在" in capsys.readouterr().err
