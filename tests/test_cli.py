"""cli.py 单元测试：子命令帮助、demo 无外部数据跑通、退出码映射。"""

import json

import pytest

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
        assert "0.2.0" in capsys.readouterr().out

    def test_no_command_prints_help(self, capsys):
        assert main([]) == 0
        assert "usage" in capsys.readouterr().out.lower()

    @pytest.mark.parametrize("cmd", ["learn", "walk", "cycles", "demo"])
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
