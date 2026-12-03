"""六种思维算子：发散、收敛、分层、闭环、类比、本质追问。

每个算子统一返回结构化 OperatorResult，含内容、是否完整、缓存命中标记。
内容层由大模型提供；闭环算子的结构由 leapgraph 的 find_cycles 保证。
"""
from __future__ import annotations

from dataclasses import dataclass

from . import cache
from .llm import LLMClient


@dataclass(frozen=True)
class OperatorResult:
    """算子输出：内容为已格式化的文本，complete=False 表示疑似残缺。"""
    content: str
    complete: bool
    from_cache: bool = False


# --- 提示词 -----------------------------------------------------------------

PROMPTS: dict[str, str] = {
    "diverge": """针对概念「{c}」，严格按四行输出，不要多余文字：
上位：它属于哪一类（逗号分隔，最多3个）
部分：它由哪些部分组成（逗号分隔，最多3个）
同类：和它同类的其他概念（逗号分隔，最多3个）
共现：常和它一起出现的事物（逗号分隔，最多3个）
{ctx}只列常识里最典型的。""",

    "essence": """追问概念「{c}」的本质与目的。
用一句话给出第一性原理回答，说清它"是什么"和"为了什么"。
{ctx}不要多余文字。""",

    "layer": """针对概念「{c}」，给出观察它的不同切面（视角）。
严格按最多4行输出，每行格式「切面名：该切面下的典型事物（逗号分隔，最多3个）」。
切面要互相独立、可切换。{ctx}只列常识里最典型的。""",

    "converge": """给定一组概念：{concepts}，追问它们的共同上位与归纳中心，严格按两行输出：
共同上位：这组概念共同属于哪一类（逗号分隔，最多3个）
归纳中心：一句话说清这组概念共同指向什么
{ctx}只按常识回答。""",

    "analogy": """为概念「{c}」找一个跨领域类比，严格按三行输出：
类比对象：一个不同领域但结构相似的事物
相似点：一句话说清哪里像
迁移启示：从这个对象身上能学到什么方法
{ctx}只给最贴切的一个。""",

    "cycle": """概念环：{cycle}。用一句话说清这个环为什么能回到起点、每个环节如何催生下一个，最终闭环。不要多余文字。""",
}

# 结构校验：(必需标记, 最少有意义行数, 整体最短字符数)
# 注意：标记行正文只要求"非空"，不用字数卡——「类比对象：河流」的"河流"仅 2 字但完全合法；
# 真正要抓的是「类比对象：」后完全留空的截断，那由下面的 body.strip() 判断。
_REQUIREMENTS: dict[str, tuple[tuple[str, ...], int, int]] = {
    "diverge": (("上位", "部分", "同类", "共现"), 4, 12),
    "layer": ((), 2, 8),
    "converge": (("共同上位", "归纳中心"), 2, 8),
    "analogy": (("类比对象", "相似点", "迁移启示"), 3, 10),
    "essence": ((), 1, 8),
    "cycle": ((), 1, 8),
}


def is_complete(answer: str, op: str) -> bool:
    """结构 + 长度双检：查关键字、行数、整体长度，且标记行正文必须非空。

    修复原型的漏洞：只查关键字存在，导致「类比对象：」后留空被误判为完整。
    同时避免用字数误伤「河流」这类合法短答案。
    """
    if not answer or not answer.strip():
        return False
    markers, min_lines, min_total = _REQUIREMENTS.get(op, ((), 1, 1))
    for m in markers:
        if m not in answer:
            return False
    meaningful = [ln.strip() for ln in answer.splitlines() if ln.strip()]
    if len(meaningful) < min_lines:
        return False
    # 标记行正文必须非空（抓「类比对象：」后留空的截断）
    for ln in meaningful:
        if "：" in ln:
            label, _, body = ln.partition("：")
            if label.strip() in markers and not body.strip():
                return False
    return len(answer.strip()) >= min_total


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
    """统一执行：查缓存 → 调用 → 校验 → 残缺重试 → 只缓存完整结果。"""
    if use_cache:
        cached = cache.get(op, cache_key, client.cfg.model)
        if cached and is_complete(cached, op):
            return OperatorResult(content=cached, complete=True, from_cache=True)

    ans = client.ask(prompt)
    attempts = 0
    while attempts < retry and not is_complete(ans, op):
        ans = client.ask(prompt)
        attempts += 1

    complete = is_complete(ans, op)
    if use_cache and complete:
        cache.put(op, cache_key, client.cfg.model, ans)
    return OperatorResult(content=ans, complete=complete, from_cache=False)


# --- 六个算子 ---------------------------------------------------------------

def diverge(client: LLMClient, concept: str, ctx: str = "", use_cache: bool = True) -> OperatorResult:
    return _run(client, "diverge", concept, PROMPTS["diverge"].format(c=concept, ctx=ctx), use_cache=use_cache)


def converge(client: LLMClient, concepts: list[str], ctx: str = "", use_cache: bool = True) -> OperatorResult:
    key = " + ".join(concepts)
    return _run(client, "converge", key, PROMPTS["converge"].format(concepts="、".join(concepts), ctx=ctx), use_cache=use_cache)


def layer(client: LLMClient, concept: str, ctx: str = "", use_cache: bool = True) -> OperatorResult:
    return _run(client, "layer", concept, PROMPTS["layer"].format(c=concept, ctx=ctx), use_cache=use_cache)


def cycle(client: LLMClient, nodes: list[str], use_cache: bool = True) -> OperatorResult:
    if not nodes:
        return OperatorResult(content="", complete=False)
    chain = " → ".join(nodes + [nodes[0]])
    return _run(client, "cycle", chain, PROMPTS["cycle"].format(cycle=chain), use_cache=use_cache)


def analogy(client: LLMClient, concept: str, ctx: str = "", use_cache: bool = True) -> OperatorResult:
    return _run(client, "analogy", concept, PROMPTS["analogy"].format(c=concept, ctx=ctx), use_cache=use_cache)


def essence(client: LLMClient, concept: str, ctx: str = "", use_cache: bool = True) -> OperatorResult:
    return _run(client, "essence", concept, PROMPTS["essence"].format(c=concept, ctx=ctx), use_cache=use_cache)


def collect_items(text: str) -> list[str]:
    """从分组文本（发散/分层）里抽出逗号分隔的概念项。"""
    items: list[str] = []
    for line in text.splitlines():
        if "：" not in line and ":" not in line:
            continue
        body = line.replace(":", "：").split("：", 1)[1]
        for p in body.replace("，", ",").split(","):
            p = p.strip()
            if p and p not in items:
                items.append(p)
    return items
