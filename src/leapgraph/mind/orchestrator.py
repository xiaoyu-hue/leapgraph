"""思维链编排器：把六个算子织成一张可展开的思维网络。

编排依据：用户手绘原话「网状思维、跳跃式思维、闭环思维、逻辑性」——
因此编排不是线性流水线，而是「从种子出发沿网扩张、可跳层、可回到起点」的网络展开。

四个机制：
1. 上下文传递：后续算子看到前面步骤的结果，接着同一个思路往下想。
2. 网状跳跃：发散出的节点可作为新种子继续展开（受深度硬限约束）。
3. 残缺可见：任何步骤输出不完整都在 MindMap.incomplete 中标注，不静默吞掉。
4. 有限并发：闭环与主链并行、跳跃分支并行，压缩端到端耗时。

并发只用于彼此独立的调用（闭环不依赖前序、分支之间互不依赖）；
主链 essence → diverge → layer → converge → analogy 有严格依赖，保持串行。
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import operators
from .llm import LLMClient
from .operators import OperatorResult


# 六步的展示名，CLI 与 render 共用，顺序即主链顺序。
STEP_LABELS: tuple[tuple[str, str], ...] = (
    ("essence", "① 追问本质"),
    ("diverge", "② 发散成树"),
    ("layer", "③ 分层切面"),
    ("converge", "④ 收敛归一"),
    ("cycle", "⑤ 闭环回起点"),
    ("analogy", "⑥ 类比迁移"),
)


@dataclass
class MindNode:
    """思维网络的一个跳跃节点。"""
    op: str
    concept: str
    content: str
    complete: bool = True
    children: list["MindNode"] = field(default_factory=list)

    def render(self, indent: int = 0) -> str:
        pad = "  " * indent
        flag = "" if self.complete else "  [输出不完整]"
        lines = [f"{pad}[{self.op}] {self.concept}{flag}"]
        for cl in self.content.strip().splitlines():
            if cl.strip():
                lines.append(f"{pad}  {cl.strip()}")
        for ch in self.children:
            lines.append(ch.render(indent + 1))
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "op": self.op,
            "concept": self.concept,
            "content": self.content,
            "complete": self.complete,
            "children": [c.to_dict() for c in self.children],
        }


@dataclass
class MindMap:
    """思维网络：种子 + 六步 + 网状分支 + 残缺标注。"""
    seed: str
    results: dict[str, OperatorResult] = field(default_factory=dict)
    branches: list[MindNode] = field(default_factory=list)

    @property
    def incomplete(self) -> list[str]:
        """返回输出不完整的步骤名。"""
        return [k for k, v in self.results.items() if not v.complete]

    def text(self, key: str) -> str:
        r = self.results.get(key)
        return r.content if r else ""

    def to_dict(self) -> dict:
        """导出为可序列化字典（JSON 友好），供 CLI 写盘或上游程序消费。"""
        steps = []
        for key, _label in STEP_LABELS:
            r = self.results.get(key)
            if not r:
                continue
            steps.append({
                "op": key,
                "label": dict(STEP_LABELS)[key],
                "content": r.content,
                "complete": r.complete,
                "data": r.data,
            })
        return {
            "seed": self.seed,
            "steps": steps,
            "branches": [b.to_dict() for b in self.branches],
            "incomplete": self.incomplete,
        }

    def render(self) -> str:
        out = [f"{'=' * 60}", f"思维网络 · 种子「{self.seed}」", f"{'=' * 60}"]
        for key, label in STEP_LABELS:
            r = self.results.get(key)
            if not r:
                continue
            flag = "" if r.complete else "  [输出不完整，概念可能过于生僻或服务不稳]"
            out.append(f"\n{label}{flag}")
            out.extend("  " + ln for ln in r.content.strip().splitlines() if ln.strip())
        if self.branches:
            out.append(f"\n⑦ 跳跃展开（网状延伸，{len(self.branches)} 支）")
            for b in self.branches:
                out.append(b.render(1))
        if self.incomplete:
            out.append(f"\n[提示] 不完整步骤：{'、'.join(self.incomplete)}")
        return "\n".join(out)


def _items(m: MindMap, key: str) -> list[str]:
    """取某一步结构化结果里的全部概念项。"""
    r = m.results.get(key)
    return operators.collect_items(r) if r else []


def think(
    client: LLMClient,
    seed: str,
    *,
    include_cycle: str | None = None,
    expand_depth: int = 0,
    expand_ops: tuple[str, ...] = ("essence", "analogy"),
    max_branches: int = 3,
    max_workers: int = 3,
    verbose: bool = False,
    context: str = "",
) -> MindMap:
    """对种子跑完整思维链，输出一张思维网络。

    参数:
        seed: 种子概念。
        include_cycle: 闭环节点串（来自 find_cycles），如 "养料→树木→落叶→腐朽"。
        expand_depth: 网状跳跃深度。0=只展开种子；1=对发散节点再展开一层。
        expand_ops: 跳跃展开时施加的算子。
        max_branches: 跳跃展开的最大分支数（防组合爆炸）。
        max_workers: 并发上限。免费端点建议不超过 3，否则容易触发限流。
        context: 个人图与证据上下文。非空时注入每个主链算子，并禁用
            通用缓存，避免不同作者材料命中同一概念的旧结果。
    """
    m = MindMap(seed=seed)
    prior: dict[str, str] = {}

    def record(key: str, r: OperatorResult, elapsed: float) -> None:
        m.results[key] = r
        prior[key] = r.content
        if verbose:
            flag = "" if r.complete else " [不完整]"
            print(f"  [{key}] {elapsed:.1f}s{flag}", file=sys.stderr, flush=True)

    def step(key: str, op, *args, ctx_keys: list[str] | None = None, **kwargs) -> OperatorResult:
        ctx = context + operators._ctx_block(prior, ctx_keys or [])
        if context:
            kwargs.setdefault("use_cache", False)
        t = time.perf_counter()
        r = op(*args, ctx=ctx, **kwargs)
        record(key, r, time.perf_counter() - t)
        return r

    if verbose:
        print(f"开始思考「{seed}」…", file=sys.stderr, flush=True)

    nodes = [n.strip() for n in include_cycle.replace("→", " ").split() if n.strip()] if include_cycle else []

    # 闭环只依赖 nodes，与主链无依赖关系，放进线程池并行跑。
    with ThreadPoolExecutor(max_workers=2) as pool:
        cyc_future = pool.submit(operators.cycle, client, nodes) if nodes else None

        # ① 本质定调 → ② 发散（带本质）→ ③ 分层（带本质+发散）
        step("essence", operators.essence, client, seed)
        step("diverge", operators.diverge, client, seed, ctx_keys=["essence"])
        step("layer", operators.layer, client, seed, ctx_keys=["essence", "diverge"])

        # ④ 收敛：把发散+分层的散点收拢回中心
        parts = _items(m, "diverge") + _items(m, "layer")
        if parts:
            step("converge", operators.converge, client, parts[:12], ctx_keys=["essence"])

        if cyc_future is not None:
            t = time.perf_counter()
            r = cyc_future.result()
            record("cycle", r, time.perf_counter() - t)

    # ⑥ 类比：带着全部前序思考做跨域迁移
    step("analogy", operators.analogy, client, seed,
         ctx_keys=["essence", "diverge", "layer", "converge"])

    # ⑦ 网状跳跃：分支之间互不依赖，并行展开（硬限深度与分支数）
    if expand_depth > 0:
        seeds = _items(m, "diverge")[:max_branches]
        if seeds:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(seeds))) as pool:
                m.branches = list(pool.map(
                    lambda node: _expand_node(client, node, expand_depth, expand_ops, max_branches),
                    seeds,
                ))

    return m


def _expand_node(
    client: LLMClient,
    node: str,
    depth: int,
    ops: tuple[str, ...],
    max_branches: int,
) -> MindNode:
    """对单节点做跳跃展开，depth 硬限防止组合爆炸。"""
    parts: list[str] = []
    complete = True
    for op_name in ops:
        if op_name == "essence":
            r = operators.essence(client, node)
        elif op_name == "analogy":
            r = operators.analogy(client, node)
        else:
            continue
        parts.append(f"{op_name}: {r.content.strip()}")
        complete = complete and r.complete
    branch = MindNode(op="jump", concept=node, content="\n".join(parts), complete=complete)

    if depth > 1:
        div = operators.diverge(client, node)
        complete = complete and div.complete
        for sub in operators.collect_items(div)[:2]:
            branch.children.append(_expand_node(client, sub, depth - 1, ops, max_branches))
    return branch
