"""mind 子包单元测试：全部用 mock client，不触发网络，CI 可安全运行。

覆盖：六算子、JSON 解析容错、字段级校验（截断即残缺）、残缺重试、缓存隔离、
key 脱敏、编排上下文传递、并发下调用计数。
"""
from __future__ import annotations

import json

import pytest

from leapgraph.mind import LLMClient, LLMConfig, clear_cache
from leapgraph.mind import cache, operators, orchestrator
from leapgraph.mind.llm import ENV_BASE_URL, ENV_KEY, ENV_KEY_LEGACY


def _json(text: str) -> str:
    """把对象序列化成模型会返回的样子（纯 JSON 文本）。"""
    return json.dumps(text, ensure_ascii=False)


class FakeClient:
    """假大模型客户端：按提示词特征返回预设 JSON，绝不联网。"""

    def __init__(self, answers: dict[str, str] | None = None, model: str = "fake-model"):
        self.cfg = LLMConfig(api_key="test-key-not-real", model=model,
                             base_url="https://example.invalid/v1")
        self.calls = 0
        self.answers = answers or {}
        self.prompts: list[str] = []

    def ask(self, prompt: str, max_tokens: int = 600) -> str:
        self.prompts.append(prompt)
        self.calls += 1
        for key, ans in self.answers.items():
            if key in prompt:
                return ans
        return self._default(prompt)

    @staticmethod
    def _default(prompt: str) -> str:
        if '"上位": ["属于哪一类"' in prompt:
            return _json({"上位": ["植物", "树木"], "部分": ["树干", "树叶"],
                          "同类": ["灌木", "藤本"], "共现": ["森林", "小鸟"]})
        if '"切面名"' in prompt:
            return _json({"形态": ["树冠", "树干"], "生态": ["树荫", "落叶"],
                          "文化": ["年轮", "许愿树"]})
        if '"共同上位": ["共同属于哪一类"]' in prompt:
            return _json({"共同上位": ["植物", "生命体"], "归纳中心": "一棵树的组成与近缘"})
        if '"类比对象"' in prompt:
            return _json({"类比对象": "河流", "相似点": "都从主干分叉",
                          "迁移启示": "分形结构覆盖最大范围"})
        if '"本质"' in prompt:
            return _json({"本质": "树是光合作用的生命机器，为了生长与繁衍"})
        if '"闭环解释"' in prompt:
            return _json({"闭环解释": "落叶化作养料被树吸收，最终回到起点"})
        return _json({"未知": ["测试输出"]})


@pytest.fixture
def isolated_cache(tmp_path, monkeypatch):
    """每个测试用独立临时缓存目录，避免污染用户目录。"""
    monkeypatch.setenv("LEAPGRAPH_MIND_CACHE", str(tmp_path))
    yield tmp_path


# --- 配置安全 ---------------------------------------------------------------

def test_config_reads_env_at_instantiation(monkeypatch):
    """配置在实例化时读环境变量（修复原型 import 时读取的坑）。"""
    monkeypatch.setenv(ENV_KEY, "key-from-env")
    monkeypatch.delenv(ENV_KEY_LEGACY, raising=False)
    cfg = LLMConfig()
    assert cfg.api_key == "key-from-env"


def test_config_from_env_requires_key(monkeypatch):
    monkeypatch.delenv(ENV_KEY, raising=False)
    monkeypatch.delenv(ENV_KEY_LEGACY, raising=False)
    with pytest.raises(RuntimeError, match="缺少大模型密钥"):
        LLMConfig.from_env()


def test_masked_key_never_leaks():
    cfg = LLMConfig(api_key="hms-super-secret-value-1234")
    masked = cfg.masked_key()
    assert "super-secret" not in masked
    assert masked.startswith("hms-") and masked.endswith("1234")


def test_client_rejects_empty_key():
    with pytest.raises(RuntimeError, match="缺少 api_key"):
        LLMClient(LLMConfig(api_key=""))


def test_ask_parses_200_response(monkeypatch):
    """锁住状态码类型 bug：_request 返回字符串 '200'，必须能解析响应而非重试耗尽。"""
    client = LLMClient(LLMConfig(api_key="real-looking-key",
                                  base_url="https://example.invalid/v1"), verbose=False)
    calls = {"n": 0}

    def fake_request(url, payload):
        calls["n"] += 1
        body = json.dumps({"choices": [{"message": {"content": "测试回复"}}]})
        return body, "200"  # _request 实际返回字符串状态码

    monkeypatch.setattr(client, "_request", fake_request)
    assert client.ask("任意提示") == "测试回复"
    assert calls["n"] == 1  # 一次成功，不应重试
    assert client.calls == 1


def test_ask_error_never_leaks_key(monkeypatch):
    """异常路径不回显 key。"""
    client = LLMClient(LLMConfig(api_key="hms-ultra-secret-1234",
                                  base_url="https://example.invalid/v1"), verbose=False)
    monkeypatch.setattr(client, "_request", lambda url, payload: ("", "500"))
    client.cfg.max_retries = 1
    with pytest.raises(RuntimeError) as exc:
        client.ask("提示")
    assert "hms-ultra-secret-1234" not in str(exc.value)
    assert "secret" not in str(exc.value)


# --- JSON 解析容错 -----------------------------------------------------------

def test_parse_plain_json():
    data = operators._parse_json('{"本质": "测试"}')
    assert data == {"本质": "测试"}


def test_parse_strips_markdown_fence():
    raw = '```json\n{"本质": "测试"}\n```'
    assert operators._parse_json(raw) == {"本质": "测试"}


def test_parse_extracts_from_surrounding_text():
    raw = '好的，结果如下：\n{"本质": "测试"}\n希望有帮助。'
    assert operators._parse_json(raw) == {"本质": "测试"}


def test_parse_returns_none_on_truncated():
    """截断的 JSON 必须解析失败——这正是它取代文本匹配的价值。"""
    assert operators._parse_json('{"类比对象": "河流", "相似点": "都分叉"') is None
    assert operators._parse_json("完全不是 JSON") is None
    assert operators._parse_json("") is None


# --- 字段级校验 --------------------------------------------------------------

def test_validate_rejects_missing_field():
    data = {"类比对象": "河流", "相似点": "都分叉"}  # 缺迁移启示
    assert not operators.validate("analogy", data)


def test_validate_rejects_empty_value():
    """「类比对象：」后留空的等价情形：空字符串必须判残缺。"""
    data = {"类比对象": "", "相似点": "都分叉", "迁移启示": "分形"}
    assert not operators.validate("analogy", data)


def test_validate_rejects_wrong_type():
    assert not operators.validate("diverge", {"上位": "植物", "部分": ["树干"],
                                              "同类": ["灌木"], "共现": ["森林"]})
    assert not operators.validate("essence", {"本质": ["不是字符串"]})


def test_validate_accepts_full_analogy():
    data = {"类比对象": "河流", "相似点": "都从主干分叉", "迁移启示": "分形结构"}
    assert operators.validate("analogy", data)


def test_validate_checks_diverge_structure():
    good = {"上位": ["植物"], "部分": ["树干"], "同类": ["灌木"], "共现": ["森林"]}
    assert operators.validate("diverge", good)
    assert not operators.validate("diverge", {"上位": ["植物"], "部分": ["树干"]})


def test_layer_requires_multiple_facets():
    assert not operators.validate("layer", {"形态": ["树冠"]})
    assert operators.validate("layer", {"形态": ["树冠"], "生态": ["树荫"]})


def test_validate_rejects_none_and_empty():
    assert not operators.validate("analogy", None)
    assert not operators.validate("analogy", {})


# --- 残缺重试与缓存 ----------------------------------------------------------

def test_run_retries_when_incomplete(isolated_cache):
    """首答残缺（JSON 断了）→ 自动重试 → 只缓存完整结果。"""
    client = FakeClient()
    answers_iter = [
        '{"类比对象": "河流", "相似点": "都分叉"',  # 截断，解析失败
        _json({"类比对象": "河流", "相似点": "都从主干分叉", "迁移启示": "分形结构"}),
    ]

    def ask(prompt, max_tokens=600):
        client.prompts.append(prompt)
        client.calls += 1
        return answers_iter.pop(0) if answers_iter else ""

    client.ask = ask
    r = operators.analogy(client, "树枝")
    assert r.complete
    assert client.calls == 2
    assert "河流" in r.content


def test_cache_only_stores_complete(isolated_cache):
    """残缺结果不写缓存。"""
    client = FakeClient()

    def ask(prompt, max_tokens=600):
        client.calls += 1
        return '{"类比对象": "河流", "相似点": "都分叉"'  # 永远残缺

    client.ask = ask
    r = operators.analogy(client, "树枝", use_cache=False)
    assert not r.complete
    assert cache.get("analogy", "树枝", client.cfg.model, isolated_cache) is None


def test_cache_hit_avoids_call(isolated_cache):
    client = FakeClient()
    r1 = operators.diverge(client, "大树")
    assert r1.complete
    calls_after_first = client.calls
    r2 = operators.diverge(client, "大树")
    assert r2.from_cache
    assert client.calls == calls_after_first
    assert r1.content == r2.content


def test_cached_legacy_text_is_ignored(isolated_cache):
    """缓存里若是旧版纯文本，解析失败应视为未命中并重新调用。"""
    client = FakeClient()
    cache.put("diverge", "大树", client.cfg.model, "上位：植物\n部分：树干\n同类：灌木\n共现：森林")
    r = operators.diverge(client, "大树")
    assert not r.from_cache
    assert r.complete


def test_clear_cache(isolated_cache):
    client = FakeClient()
    operators.diverge(client, "大树")
    assert cache.get("diverge", "大树", client.cfg.model, isolated_cache)
    n = clear_cache(isolated_cache)
    assert n >= 1
    assert cache.get("diverge", "大树", client.cfg.model, isolated_cache) is None


# --- 算子与编排 --------------------------------------------------------------

def test_six_operators_all_work(isolated_cache):
    client = FakeClient()
    assert operators.diverge(client, "大树").complete
    assert operators.converge(client, ["大树", "火"]).complete
    assert operators.layer(client, "大树").complete
    assert operators.essence(client, "大树").complete
    assert operators.analogy(client, "大树").complete
    assert operators.cycle(client, ["落叶", "腐朽", "养料"]).complete


def test_operator_result_carries_structure():
    """结构化数据必须随结果一起返回，供下游取条目。"""
    client = FakeClient()
    r = operators.diverge(client, "大树", use_cache=False)
    assert r.data["上位"] == ["植物", "树木"]
    assert "上位：植物，树木" in r.content


def test_render_keeps_readable_form():
    data = {"类比对象": "河流", "相似点": "都分叉", "迁移启示": "分形"}
    text = operators.render("analogy", data)
    assert text == "类比对象：河流\n相似点：都分叉\n迁移启示：分形"


def test_orchestrator_context_passing(isolated_cache):
    """编排器：类比 prompt 必须带上前面步骤的背景。"""
    client = FakeClient()
    orchestrator.think(client, "测试概念")
    analogy_prompt = [p for p in client.prompts if '"类比对象"' in p][-1]
    assert "背景" in analogy_prompt
    assert "essence" in analogy_prompt
    assert "diverge" in analogy_prompt


def test_orchestrator_marks_incomplete(isolated_cache):
    """残缺步骤必须在 MindMap.incomplete 中标注，不静默吞掉。"""
    client = FakeClient()

    def ask(prompt, max_tokens=600):
        client.calls += 1
        if '"切面名"' in prompt:  # layer 永远只有一个切面
            return _json({"形态": ["树冠"]})
        return FakeClient._default(prompt)

    client.ask = ask
    mm = orchestrator.think(client, "大树")
    assert "layer" in mm.incomplete
    assert "输出不完整" in mm.render()


def test_orchestrator_respects_branch_limit(isolated_cache):
    """网状跳跃受 max_branches 硬限，防组合爆炸。"""
    client = FakeClient()
    mm = orchestrator.think(client, "大树", expand_depth=1, max_branches=2)
    assert len(mm.branches) <= 2


def test_collect_items_from_structured_result():
    client = FakeClient()
    r = operators.diverge(client, "大树", use_cache=False)
    items = operators.collect_items(r)
    assert "植物" in items and "树干" in items


def test_cycle_runs_concurrently_with_main_chain(isolated_cache):
    """闭环与主链并行：端到端总调用次数不变，但结果都齐全。"""
    client = FakeClient()
    mm = orchestrator.think(client, "大树", include_cycle="落叶→腐朽→养料→树木")
    assert mm.results["cycle"].complete
    assert mm.results["analogy"].complete
    assert client.calls >= 6


def test_from_env_requires_base_url(monkeypatch):
    """v0.8.1：不再有内置默认端点，缺 base_url 必须直接失败。

    旧实现会回退到硬编码的第三方中转地址，用户不知情就把概念与文本发了出去。
    """
    monkeypatch.setenv(ENV_KEY, "fake-key")
    monkeypatch.delenv(ENV_BASE_URL, raising=False)
    with pytest.raises(RuntimeError, match="缺少大模型服务端点"):
        LLMConfig.from_env()


def test_client_requires_base_url():
    with pytest.raises(RuntimeError, match="缺少 base_url"):
        LLMClient(LLMConfig(api_key="fake-key", base_url=""))


def test_from_env_reads_base_url(monkeypatch):
    monkeypatch.setenv(ENV_KEY, "fake-key")
    monkeypatch.setenv(ENV_BASE_URL, "https://my-endpoint.example/v1")
    cfg = LLMConfig.from_env()
    assert cfg.base_url == "https://my-endpoint.example/v1"


def test_no_default_endpoint_constant():
    """防止默认第三方端点被重新引入。"""
    import leapgraph.mind.llm as mod
    assert not hasattr(mod, "DEFAULT_BASE_URL")
