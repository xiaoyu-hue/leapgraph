"""LeapGraph.mind：方法算子化扩展（可选，非确定性）。

这不是 leapgraph 核心算法：核心库是确定性的、零依赖的；本子包借用大模型提供
概念关系的"内容"，把用户思维方法固化为"算子"并编排成思维网络。

设计约束：
- 纯标准库实现，不给核心库引入依赖。
- 必须显式 `from leapgraph.mind import ...` 才加载；leapgraph 顶层不导入本模块。
- 输出由大模型生成，非确定性、不可复现；闭环的结构由 find_cycles 保证。
- key 从环境变量 LEAPGRAPH_MIND_KEY（兼容 HMS_KEY）读取，禁止硬编码。

用法：
    from leapgraph.mind import LLMConfig, LLMClient, think

    cfg = LLMConfig.from_env()          # 需先设置环境变量
    client = LLMClient(cfg)
    mm = think(client, "大树")
    print(mm.render())
"""
from __future__ import annotations

from .cache import clear as clear_cache
from .llm import LLMClient, LLMConfig
from .operators import (
    OperatorResult,
    analogy,
    collect_items,
    converge,
    cycle,
    diverge,
    essence,
    layer,
    render,
    validate,
)
from .grounded import (
    GroundedContext,
    apply_candidate_relations,
    build_grounded_context,
    candidate_relations_from_mindmap,
    think_grounded,
)
from .orchestrator import STEP_LABELS, MindMap, MindNode, think

__all__ = [
    "LLMClient", "LLMConfig",
    "OperatorResult",
    "diverge", "converge", "layer", "cycle", "analogy", "essence",
    "validate", "render", "collect_items",
    "MindMap", "MindNode", "think", "STEP_LABELS",
    "GroundedContext", "build_grounded_context", "think_grounded",
    "candidate_relations_from_mindmap", "apply_candidate_relations",
    "clear_cache",
]
