from __future__ import annotations

import json

from leapgraph import LeapGraph, LearningParams, ReviewStatus
from leapgraph.mind import (
    apply_candidate_relations,
    build_grounded_context,
    think_grounded,
)
from leapgraph.mind.llm import LLMConfig


class FakeClient:
    def __init__(self) -> None:
        self.cfg = LLMConfig(api_key="test", base_url="https://example.invalid/v1", model="fake")
        self.calls = 0
        self.prompts: list[str] = []

    def ask(self, prompt: str) -> str:
        self.calls += 1
        self.prompts.append(prompt)
        if "跨领域类比" in prompt:
            return json.dumps({
                "类比对象": "堤坝",
                "相似点": "都通过边界控制流动",
                "迁移启示": "先定边界再谈开放",
            }, ensure_ascii=False)
        if "追问概念" in prompt:
            return json.dumps({"本质": "边界是保护主体性的规则"}, ensure_ascii=False)
        if "上位" in prompt and "部分" in prompt:
            return json.dumps({
                "上位": ["原则"],
                "部分": ["规则"],
                "同类": ["尊重"],
                "共现": ["外部新词"],
            }, ensure_ascii=False)
        if "观察它的切面" in prompt:
            return json.dumps({
                "关系切面": ["尊重", "规则"],
                "行动切面": ["行动"],
            }, ensure_ascii=False)
        if "共同上位" in prompt:
            return json.dumps({
                "共同上位": ["主体性"],
                "归纳中心": "保护主体性并形成可执行规则",
            }, ensure_ascii=False)
        if "概念环" in prompt:
            return json.dumps({"闭环解释": "边界形成规则，规则保护尊重，尊重强化边界"}, ensure_ascii=False)
        raise AssertionError(prompt)


def make_graph() -> LeapGraph:
    lg = LeapGraph.from_episodes(
        [
            ["边界感", "尊重", "规则"],
            ["边界感", "尊重", "规则"],
            ["边界感", "规则", "行动"],
            ["边界感", "规则", "行动"],
            ["学习", "反馈", "复盘"],
            ["学习", "反馈", "复盘"],
            ["故事", "人物", "情节"],
            ["故事", "人物", "情节"],
        ],
        LearningParams(min_cooccurrence=1),
        episode_texts=[
            "边界感来自尊重与规则。",
            "边界感来自尊重与规则。",
            "边界感需要规则与行动。",
            "边界感需要规则与行动。",
            "学习需要反馈与复盘。",
            "学习需要反馈与复盘。",
            "故事包含人物与情节。",
            "故事包含人物与情节。",
        ],
        episode_sources=["notes"] * 8,
    )
    lg.annotate_concept("边界感", ["core", "boundary", "principle"])
    lg.annotate_concept("行动", ["action"])
    lg.annotate_relation("边界感", "规则", "constrains", status="confirmed")
    lg.record_feedback("边界感", "save", note="这是核心原则")
    return lg


def test_grounded_context_contains_graph_evidence_roles_and_feedback() -> None:
    context = build_grounded_context(make_graph(), "边界感")
    rendered = context.render()
    assert "作者标注角色：core、boundary、principle" in rendered
    assert "边界感来自尊重与规则" in rendered
    assert "作者已确认关系" in rendered
    assert "这是核心原则" in rendered
    assert "不得把模型推测写成作者已经确认的判断" in rendered


def test_think_grounded_injects_context_and_uses_graph_cycle() -> None:
    client = FakeClient()
    mindmap = think_grounded(client, make_graph(), "边界感")  # type: ignore[arg-type]
    assert mindmap.incomplete == []
    assert any("作者个人图上下文" in prompt for prompt in client.prompts)
    assert "cycle" in mindmap.results


def test_candidate_relations_never_auto_confirm_or_import_new_words() -> None:
    lg = make_graph()
    client = FakeClient()
    mindmap = think_grounded(client, lg, "边界感")  # type: ignore[arg-type]
    applied = apply_candidate_relations(lg, mindmap)
    assert applied
    assert all(item.status == ReviewStatus.CANDIDATE for item in applied)
    assert all(item.target != "外部新词" for item in applied)
    confirmed = [
        item for item in lg.thinking.relations.values()
        if item.target == "规则" and item.kind.value == "constrains"
    ]
    assert confirmed[0].status == ReviewStatus.CONFIRMED
