"""cli.py 单元测试：子命令帮助、demo 无外部数据跑通、退出码映射。"""

import json

import pytest

from leapgraph import __version__
from leapgraph.cli import main
from leapgraph.mind import MindMap, MindNode, OperatorResult
from leapgraph.mind.llm import ENV_BASE_URL, ENV_KEY, ENV_KEY_LEGACY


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

    @pytest.mark.parametrize(
        "cmd",
        ["learn", "walk", "cycles", "diffuse", "related", "demo", "ingest", "mind"],
    )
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
        assert main([
            "walk", "-g", str(graph), "-s", "a", "-n", "2", "--seed", "1",
            "--repeat-penalty", "0", "--allow-backtrack",
        ]) == 0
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

    def test_related_reports_seed_degree(self, tmp_path, capsys):
        # 两个节点各度 1，种子孤立也要给出结果
        data = tmp_path / "ep.json"
        data.write_text(json.dumps({"episodes": [["a", "b"]] * 3}), encoding="utf-8")
        graph = tmp_path / "g.json"
        assert main(["learn", "-i", str(data), "-o", str(graph)]) == 0
        capsys.readouterr()
        assert main(["related", "-g", str(graph), "-s", "a"]) == 0
        err = capsys.readouterr().err
        assert "度数 1" in err
        assert "候选 1 个" in err

    def test_related_damping_flag(self, tmp_path, capsys):
        # 阻尼可调：0.5 时结果仍应正常输出，不因参数变化而崩
        data = tmp_path / "ep.json"
        data.write_text(json.dumps({"episodes": [["a", "b"], ["a", "b"], ["a", "b"]]}),
                        encoding="utf-8")
        graph = tmp_path / "g.json"
        assert main(["learn", "-i", str(data), "-o", str(graph)]) == 0
        capsys.readouterr()
        assert main(["related", "-g", str(graph), "-s", "b", "--damping", "0.5"]) == 0
        assert capsys.readouterr().out.strip().startswith("1.")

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
        flat = [w for e in payload["episodes"] for w in e["concepts"]]
        assert "月亮" in flat
        assert payload["meta"]["episode_count"] == len(payload["episodes"])

    def test_ingest_normalizes_traditional_and_no_hmm(self, tmp_path):
        pytest.importorskip("jieba")
        pytest.importorskip("opencc")
        src = tmp_path / "a.txt"
        src.write_text("湯姆喜歡氣候變化。汤姆喜欢气候变化。", encoding="utf-8")
        out = tmp_path / "ep.json"
        assert main(["ingest", "-i", str(src), "-o", str(out), "--no-hmm"]) == 0
        payload = json.loads(out.read_text(encoding="utf-8"))
        flat = [w for e in payload["episodes"] for w in e["concepts"]]
        assert "汤姆" in flat
        assert "湯姆" not in flat
        assert payload["meta"]["normalize_script"] == "simplified"
        assert payload["meta"]["hmm"] is False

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
        flat = [w for e in json.loads(out.read_text(encoding="utf-8"))["episodes"] for w in e["concepts"]]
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
        flat = [w for e in json.loads(out.read_text(encoding="utf-8"))["episodes"] for w in e["concepts"]]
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


# --- mind 子命令（全程 mock，不联网）----------------------------------------

def _fake_map(seed: str, incomplete: bool = False) -> MindMap:
    """构造一张固定的思维网络，替代真实大模型输出。"""
    m = MindMap(seed=seed)
    m.results = {
        "essence": OperatorResult("树是把阳光变成木材的机器", True, {"本质": "能量转换"}),
        "diverge": OperatorResult("树干\n树叶\n根系", True, {"上位": ["植物"]}),
        "layer": OperatorResult("形态：树冠\n生态：树荫", True, {"形态": ["树冠"]}),
        "converge": OperatorResult("共同指向持续生长", True, {"归纳中心": "生长"}),
        "cycle": OperatorResult("落叶化作养料回到根", not incomplete, {"闭环解释": "循环"}),
        "analogy": OperatorResult("像河流，都从主干分叉", True, {"类比对象": "河流"}),
    }
    m.branches = [MindNode(op="jump", concept="树干", content="essence: 输送通道")]
    return m


@pytest.fixture
def mind_env(tmp_path, monkeypatch):
    """提供假密钥与独立缓存目录，确保测试不联网也不污染用户缓存。"""
    monkeypatch.setenv(ENV_KEY, "hms-fake-key-for-test-1234")
    monkeypatch.delenv(ENV_KEY_LEGACY, raising=False)
    # v0.8.1 起端点必须显式配置，测试用保留域名，不会真的发出去
    # （think 已被 mock）。缺了这个变量，命令会以退出码 5 拒绝启动。
    monkeypatch.setenv(ENV_BASE_URL, "https://example.invalid/v1")
    monkeypatch.setenv("LEAPGRAPH_MIND_CACHE", str(tmp_path / "cache"))
    return tmp_path


class TestMindCommand:
    def test_missing_key_gives_actionable_help(self, monkeypatch, capsys):
        """缺密钥时退出码 5，且提示必须能让用户照着做。"""
        monkeypatch.delenv(ENV_KEY, raising=False)
        monkeypatch.delenv(ENV_KEY_LEGACY, raising=False)
        assert main(["mind", "大树"]) == 5
        err = capsys.readouterr().err
        assert ENV_KEY in err
        assert "export" in err

    def test_missing_key_never_prints_traceback(self, capsys):
        """缺密钥是配置问题，不该让用户看到 Python 调用栈。"""
        assert main(["mind", "大树"]) in (0, 5)
        assert "Traceback" not in capsys.readouterr().err

    def test_renders_six_steps(self, mind_env, monkeypatch, capsys):
        monkeypatch.setattr("leapgraph.mind.think", lambda *a, **k: _fake_map("大树"))
        assert main(["mind", "大树"]) == 0
        out = capsys.readouterr().out
        assert "追问本质" in out and "类比迁移" in out
        assert "树干" in out

    def test_writes_markdown_and_json(self, mind_env, monkeypatch, capsys):
        monkeypatch.setattr("leapgraph.mind.think", lambda *a, **k: _fake_map("大树"))
        out_dir = mind_env / "out"
        assert main(["mind", "大树", "-o", str(out_dir)]) == 0

        md = (out_dir / "mind-大树.md").read_text(encoding="utf-8")
        assert md.startswith("# 思维网络 ·「大树」")
        assert "| 模型 |" in md and "| 耗时 |" in md
        assert "## ① 追问本质" in md
        assert "⑦ 跳跃展开" in md

        payload = json.loads((out_dir / "mind-大树.json").read_text(encoding="utf-8"))
        assert payload["seed"] == "大树"
        assert [s["op"] for s in payload["steps"]][0] == "essence"
        assert payload["meta"]["种子"] == "大树"
        assert payload["branches"][0]["concept"] == "树干"

    def test_format_md_only(self, mind_env, monkeypatch):
        monkeypatch.setattr("leapgraph.mind.think", lambda *a, **k: _fake_map("大树"))
        out_dir = mind_env / "out"
        assert main(["mind", "大树", "-o", str(out_dir), "--format", "md"]) == 0
        assert (out_dir / "mind-大树.md").exists()
        assert not (out_dir / "mind-大树.json").exists()

    def test_unsafe_seed_becomes_safe_filename(self, mind_env, monkeypatch):
        """种子含路径分隔符时不能写出到目录之外。"""
        monkeypatch.setattr("leapgraph.mind.think", lambda *a, **k: _fake_map("a/b"))
        out_dir = mind_env / "out"
        assert main(["mind", "a/b", "-o", str(out_dir)]) == 0
        names = [p.name for p in out_dir.iterdir()]
        assert names and all("/" not in n for n in names)

    def test_quiet_suppresses_progress(self, mind_env, monkeypatch, capsys):
        monkeypatch.setattr("leapgraph.mind.think", lambda *a, **k: _fake_map("大树"))
        assert main(["mind", "大树", "-q"]) == 0
        captured = capsys.readouterr()
        assert "完成：" not in captured.err
        assert "追问本质" in captured.out

    def test_depth_zero_still_mentions_save_hint(self, mind_env, monkeypatch, capsys):
        monkeypatch.setattr("leapgraph.mind.think", lambda *a, **k: _fake_map("大树"))
        assert main(["mind", "大树"]) == 0
        assert "-o" in capsys.readouterr().err

    def test_negative_depth_rejected(self, mind_env, monkeypatch, capsys):
        monkeypatch.setattr("leapgraph.mind.think", lambda *a, **k: _fake_map("大树"))
        assert main(["mind", "大树", "--depth", "-1"]) == 2
        assert "--depth" in capsys.readouterr().err

    def test_model_failure_exit_code(self, mind_env, monkeypatch, capsys):
        def boom(*a, **k):
            raise RuntimeError("大模型调用失败（重试耗尽，最后状态码 502）")

        monkeypatch.setattr("leapgraph.mind.think", boom)
        assert main(["mind", "大树"]) == 1
        assert "思考失败" in capsys.readouterr().err

    def test_incomplete_steps_are_reported(self, mind_env, monkeypatch, capsys):
        monkeypatch.setattr(
            "leapgraph.mind.think", lambda *a, **k: _fake_map("大树", incomplete=True)
        )
        assert main(["mind", "大树"]) == 0
        assert "不完整步骤" in capsys.readouterr().err

    def test_options_passed_through(self, mind_env, monkeypatch):
        seen: dict = {}

        def spy(client, seed, **kwargs):
            seen.update(kwargs, seed=seed)
            return _fake_map(seed)

        monkeypatch.setattr("leapgraph.mind.think", spy)
        assert main([
            "mind", "大树", "--cycle", "养料→树木→落叶",
            "--depth", "1", "--branches", "2", "--workers", "2", "-q",
        ]) == 0
        assert seen["seed"] == "大树"
        assert seen["include_cycle"] == "养料→树木→落叶"
        assert seen["expand_depth"] == 1
        assert seen["max_branches"] == 2
        assert seen["max_workers"] == 2


class TestTopArgumentValidation:
    """v0.8.1：--top 不接受负数，0 表示空结果而不是报错。

    库层 top(k<0) 抛 ValueError，命令行必须在 argparse 阶段就拦住，
    否则用户看到的是 Python 调用栈。
    """

    def _graph(self, tmp_path):
        data = tmp_path / "ep.json"
        # 只用一组片段：a 若出现在全部片段，边缘概率为 1，NPMI 会退化到 0
        # 而被 min_weight 过滤掉，那样图是空的，测不到 --top 的行为。
        data.write_text(json.dumps({"episodes": [["a", "b"]] * 3}),
                        encoding="utf-8")
        graph = tmp_path / "g.json"
        assert main(["learn", "-i", str(data), "-o", str(graph)]) == 0
        return graph

    def test_diffuse_negative_top_rejected(self, tmp_path, capsys):
        graph = self._graph(tmp_path)
        with pytest.raises(SystemExit) as exc:
            main(["diffuse", "-g", str(graph), "-s", "a", "-k", "-1"])
        assert exc.value.code == 2
        assert "不能为负数" in capsys.readouterr().err

    def test_related_negative_top_rejected(self, tmp_path, capsys):
        graph = self._graph(tmp_path)
        with pytest.raises(SystemExit) as exc:
            main(["related", "-g", str(graph), "-s", "a", "-k", "-3"])
        assert exc.value.code == 2
        assert "不能为负数" in capsys.readouterr().err

    def test_non_integer_top_rejected(self, tmp_path, capsys):
        graph = self._graph(tmp_path)
        with pytest.raises(SystemExit) as exc:
            main(["diffuse", "-g", str(graph), "-s", "a", "-k", "abc"])
        assert exc.value.code == 2
        assert "需要整数" in capsys.readouterr().err

    def test_zero_top_yields_no_rows(self, tmp_path, capsys):
        graph = self._graph(tmp_path)
        assert main(["diffuse", "-g", str(graph), "-s", "a", "-k", "0"]) == 0
        out = capsys.readouterr().out
        assert "1." not in out
