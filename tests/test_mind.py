"""mind 子包单元测试：全部用 mock client，不触发网络，CI 可安全运行。

覆盖：六算子、残缺校验（截断修复）、残缺重试、缓存隔离、key 脱敏、编排上下文传递。
"""
from __future__ import annotations

import json

import pytest

from leapgraph.mind import LLMClient, LLMConfig, clear_cache
from leapgraph.mind import cache, operators, orchestrator
from leapgraph.mind.llm import ENV_KEY, ENV_KEY_LEGACY


class FakeClient:
    """假大模型客户端：按提示词关键字返回预设答案，绝不联网。"""

    def __init__(self, answers: dict[str, str] | None = None, model: str = "fake-model"):
        self.cfg = LLMConfig(api_key="test-key-not-real", model=model)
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
        if "上位：它属于哪一类" in prompt:
            return "上位：植物，树木\n部分：树干，树叶\n同类：灌木，藤本\n共现：森林，小鸟"
        if "不同切面" in prompt:
            return "形态：树冠，树干\n生态：树荫，落叶\n文化：年轮，许愿树"
        if "共同上位：这组概念" in prompt:
            return "共同上位：植物，生命体\n归纳中心：一棵树的组成与近缘"
        if "类比对象" in prompt:
            return "类比对象：河流\n相似点：都从主干分叉\n迁移启示：分形结构覆盖最大范围"
        if "第一性原理" in prompt or "本质与目的" in prompt:
            return "树是光合作用的生命机器，为了生长与繁衍"
        if "概念环" in prompt:
            return "落叶化作养料被树吸收，最终回到起点"
        return "测试输出"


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
    client = LLMClient(LLMConfig(api_key="real-looking-key"), verbose=False)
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
    client = LLMClient(LLMConfig(api_key="hms-ultra-secret-1234"), verbose=False)
    monkeypatch.setattr(client, "_request", lambda url, payload: ("", "500"))
    client.cfg.max_retries = 1
    with pytest.raises(RuntimeError) as exc:
        client.ask("提示")
    assert "hms-ultra-secret-1234" not in str(exc.value)
    assert "secret" not in str(exc.value)


# --- 残缺校验（截断修复）-----------------------------------------------------

def test_is_complete_detects_truncated_analogy():
    """关键修复：只有「类比对象：」标题、无内容 → 判为不完整。"""
    bad = "类比对象：\n相似点：都分叉\n迁移启示：分形"
    assert not operators.is_complete(bad, "analogy")


def test_is_complete_detects_missing_lines():
    assert not operators.is_complete("类比对象：河流\n相似点：都分叉", "analogy")


def test_is_complete_accepts_full_analogy():
    good = "类比对象：河流\n相似点：都从主干分叉\n迁移启示：分形结构覆盖最大范围"
    assert operators.is_complete(good, "analogy")


def test_is_complete_checks_diverge_structure():
    good = "上位：植物\n部分：树干\n同类：灌木\n共现：森林"
    assert operators.is_complete(good, "diverge")
    assert not operators.is_complete("上位：植物\n部分：树干", "diverge")


def test_layer_requires_multiple_sections():
    assert not operators.is_complete("形态：树冠，树干", "layer")


# --- 残缺重试与缓存 ----------------------------------------------------------

def test_run_retries_when_incomplete(isolated_cache):
    """首答残缺 → 自动重试 → 只缓存完整结果。"""
    client = FakeClient()
    # 第一次残缺，第二次完整
    answers_iter = ["类比对象：\n相似点：x\n迁移启示：y", "类比对象：河流\n相似点：都分叉\n迁移启示：分形结构"]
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
        return "类比对象：\n相似点：x\n迁移启示：y"  # 永远残缺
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


def test_orchestrator_context_passing(isolated_cache):
    """编排器：类比 prompt 必须带上前面步骤的背景。"""
    client = FakeClient()
    mm = orchestrator.think(client, "测试概念")
    analogy_prompt = [p for p in client.prompts if "类比对象" in p][-1]
    assert "背景" in analogy_prompt
    assert "essence" in analogy_prompt
    assert "diverge" in analogy_prompt


def test_orchestrator_marks_incomplete(isolated_cache):
    """残缺步骤必须在 MindMap.incomplete 中标注，不静默吞掉。"""
    client = FakeClient()
    def ask(prompt, max_tokens=600):
        client.calls += 1
        if "不同切面" in prompt:  # layer 永远残缺
            return "形态：树冠"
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


def test_collect_items():
    text = "上位：植物，树木\n部分：树干，树叶"
    items = operators.collect_items(text)
    assert "植物" in items and "树干" in items
