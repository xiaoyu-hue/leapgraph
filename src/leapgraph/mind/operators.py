"""六种思维算子：发散、收敛、分层、闭环、类比、本质追问。

每个算子统一返回结构化 OperatorResult：`data` 是解析后的 JSON，`content` 是
渲染成「上位：植物，树木」这类可读文本。

为什么用 JSON 而不是自由文本：
1. 截断会变成「解析失败」而不是「看起来有内容」，残缺不再静默通过；
2. 字段级校验取代关键字匹配，不再依赖「有没有出现『迁移启示』三个字」；
3. 下游抽取条目直接从数组取，不用再对文本做容易出错的切分。

内容层由大模型提供；闭环算子的结构由 leapgraph 的 find_cycles 保证。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from . import cache
from .llm import LLMClient


@dataclass(frozen=True)
class OperatorResult:
    """算子输出：结构化数据 + 可读文本 + 完整性标记。"""
    content: str
    complete: bool
    data: dict[str, Any] = field(default_factory=dict)
    from_cache: bool = False


# --- 提示词：统一要求只输出 JSON ---------------------------------------------

PROMPTS: dict[str, str] = {
    "diverge": """针对概念「{c}」，只输出一个 JSON 对象，不要解释、不要 markdown 代码块、不要任何前后缀：
{{"上位": ["属于哪一类"], "部分": ["由哪些部分组成"], "同类": ["同类的其他概念"], "共现": ["常一起出现的事物"]}}
要求：四个键都必须出现，值是字符串数组，每个数组最多 3 项，只列常识里最典型的，禁止空数组。
{ctx}""",

    "essence": """追问概念「{c}」的本质与目的，用第一性原理回答。
只输出一个 JSON 对象，不要解释、不要 markdown 代码块：
{{"本质": "一句话说清它是什么、为了什么"}}
要求：「本质」必须是非空字符串。
{ctx}""",

    "layer": """针对概念「{c}」，给出最多 4 个观察它的切面（视角）。
只输出一个 JSON 对象，不要解释、不要 markdown 代码块：
{{"切面名": ["该切面下的典型事物", "另一个事物"], "另一个切面名": ["典型事物"]}}
要求：至少 2 个键，每个键是不同的切面名，值是字符串数组、最多 3 项，禁止空数组。切面要互相独立、可切换。
{ctx}""",

    "converge": """给定一组概念：{concepts}，追问它们的共同上位与归纳中心。
只输出一个 JSON 对象，不要解释、不要 markdown 代码块：
{{"共同上位": ["共同属于哪一类"], "归纳中心": "一句话说清这组概念共同指向什么"}}
要求：两个键都必须出现，「共同上位」是非空字符串数组（最多 3 项），「归纳中心」是非空字符串。
{ctx}""",

    "analogy": """为概念「{c}」找一个跨领域类比。
只输出一个 JSON 对象，不要解释、不要 markdown 代码块：
{{"类比对象": "一个不同领域但结构相似的事物", "相似点": "一句话说清哪里像", "迁移启示": "能从它身上学到的方法"}}
要求：三个键都必须出现，每个值都是非空字符串，只给最贴切的一个。
{ctx}""",

    "cycle": """概念环：{cycle}。用一句话说清这个环为什么能回到起点、每个环节如何催生下一个。
只输出一个 JSON 对象，不要解释、不要 markdown 代码块：
{{"闭环解释": "一句话说清闭环机制"}}
要求：「闭环解释」必须是非空字符串。""",
}

# 固定字段的校验规则：字段名 -> 类型（"list" 数组 / "str" 字符串）
_SCHEMAS: dict[str, dict[str, str]] = {
    "diverge": {"上位": "list", "部分": "list", "同类": "list", "共现": "list"},
    "converge": {"共同上位": "list", "归纳中心": "str"},
    "analogy": {"类比对象": "str", "相似点": "str", "迁移启示": "str"},
    "essence": {"本质": "str"},
    "cycle": {"闭环解释": "str"},
}

# layer 是动态键（切面名由模型决定），单独用最少切面数约束
_LAYER_MIN_FACETS = 2


def _parse_json(raw: str) -> dict[str, Any] | None:
    """从模型返回里取出 JSON 对象；容忍 markdown 代码块与前后废话。"""
    if not raw or not raw.strip():
        return None
    s = raw.strip()
    if s.startswith("```"):
        s = "\n".join(ln for ln in s.splitlines() if not ln.strip().startswith("```")).strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        obj = json.loads(s[i:j + 1])
    except (ValueError, TypeError):
        return None
    return obj if isinstance(obj, dict) else None


def validate(op: str, data: dict[str, Any] | None) -> bool:
    """字段级校验：字段齐全、类型正确、内容非空。

    这取代了原先「关键字是否出现 + 行数够不够」的文本匹配——
    截断的 JSON 根本解析不出来，残次品无法通过。
    """
    if not isinstance(data, dict) or not data:
        return False

    if op == "layer":
        facets = {k: v for k, v in data.items() if _non_empty_list(v)}
        return len(facets) >= _LAYER_MIN_FACETS

    schema = _SCHEMAS.get(op)
    if not schema:
        return False
    for key, kind in schema.items():
        if key not in data:
            return False
        val = data[key]
        if kind == "list" and not _non_empty_list(val):
            return False
        if kind == "str" and not _non_empty_str(val):
            return False
    return True


def _non_empty_str(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _non_empty_list(v: Any) -> bool:
    return isinstance(v, list) and any(isinstance(x, str) and x.strip() for x in v)


def render(op: str, data: dict[str, Any]) -> str:
    """把结构化结果渲染成可读文本（保持与旧版一致的展示形态）。"""
    if not data:
        return ""
    if op == "essence":
        return str(data.get("本质", "")).strip()
    if op == "cycle":
        return str(data.get("闭环解释", "")).strip()
    if op == "analogy":
        return "\n".join(
            f"{k}：{str(data.get(k, '')).strip()}"
            for k in ("类比对象", "相似点", "迁移启示")
        )
    lines: list[str] = []
    for key, val in data.items():
        if isinstance(val, list):
            items = [str(x).strip() for x in val if str(x).strip()]
            if items:
                lines.append(f"{key}：{'，'.join(items)}")
        elif _non_empty_str(val):
            lines.append(f"{key}：{str(val).strip()}")
    return "\n".join(lines)


def _ctx_block(prior: dict[str, str], keys: list[str]) -> str:
    """把前面步骤的结果压成简短背景块，供后续算子引用。"""
    parts = []
    for k in keys:
        val = prior.get(k, "").strip()
        if val:
            parts.append(f"- {k}：{val.splitlines()[0][:60]}")
    if not parts:
        return ""
    return "背景（前面已经想到的，请接着往下想）：\n" + "\n".join(parts) + "\n"


def _run(
    client: LLMClient,
    op: str,
    cache_key: str,
    prompt: str,
    *,
    use_cache: bool = True,
    retry: int = 1,
) -> OperatorResult:
    """统一执行：查缓存 → 调用 → 解析 → 校验 → 残缺重试 → 只缓存合格结果。"""
    model = client.cfg.model
    if use_cache:
        cached = cache.get(op, cache_key, model)
        if cached:
            cached_data = _parse_json(cached)
            if validate(op, cached_data):
                assert cached_data is not None
                return OperatorResult(
                    content=render(op, cached_data), complete=True,
                    data=cached_data, from_cache=True,
                )

    data: dict[str, Any] | None = None
    attempts = 0
    while True:
        raw = client.ask(prompt)
        data = _parse_json(raw)
        if validate(op, data):
            break
        if attempts >= retry:
            break
        attempts += 1

    ok = validate(op, data)
    if ok:
        assert data is not None
        if use_cache:
            cache.put(op, cache_key, model, json.dumps(data, ensure_ascii=False))
        return OperatorResult(content=render(op, data), complete=True, data=data)
    return OperatorResult(content="", complete=False, data={})


# --- 六个算子 ---------------------------------------------------------------

def diverge(client: LLMClient, concept: str, ctx: str = "", use_cache: bool = True) -> OperatorResult:
    return _run(client, "diverge", concept, PROMPTS["diverge"].format(c=concept, ctx=ctx), use_cache=use_cache)


def converge(client: LLMClient, concepts: list[str], ctx: str = "", use_cache: bool = True) -> OperatorResult:
    key = " + ".join(concepts)
    prompt = PROMPTS["converge"].format(concepts="、".join(concepts), ctx=ctx)
    return _run(client, "converge", key, prompt, use_cache=use_cache)


def layer(client: LLMClient, concept: str, ctx: str = "", use_cache: bool = True) -> OperatorResult:
    return _run(client, "layer", concept, PROMPTS["layer"].format(c=concept, ctx=ctx), use_cache=use_cache)


def cycle(client: LLMClient, nodes: list[str], use_cache: bool = True) -> OperatorResult:
    if not nodes:
        return OperatorResult(content="", complete=False, data={})
    chain = " → ".join(nodes + [nodes[0]])
    return _run(client, "cycle", chain, PROMPTS["cycle"].format(cycle=chain), use_cache=use_cache)


def analogy(client: LLMClient, concept: str, ctx: str = "", use_cache: bool = True) -> OperatorResult:
    return _run(client, "analogy", concept, PROMPTS["analogy"].format(c=concept, ctx=ctx), use_cache=use_cache)


def essence(client: LLMClient, concept: str, ctx: str = "", use_cache: bool = True) -> OperatorResult:
    return _run(client, "essence", concept, PROMPTS["essence"].format(c=concept, ctx=ctx), use_cache=use_cache)


def collect_items(result: OperatorResult) -> list[str]:
    """从结构化结果中抽出所有概念项（发散、分层两类都适用）。"""
    items: list[str] = []
    for val in result.data.values():
        if isinstance(val, list):
            for x in val:
                s = str(x).strip()
                if s and s not in items:
                    items.append(s)
    return items
