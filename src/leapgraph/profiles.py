"""材料规模配置：把摄入与学习参数组合成可复现的显式 profile。

LeapGraph 的本质是本地、透明、可复现的联想记忆：原始片段保留出处，
概念图只表达材料内部的共现关联。因此 profile 不隐藏地改变默认行为，
而是把适合小规模个人材料的参数组合命名、记录并允许调用方覆盖。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Literal

from leapgraph.io.ingest import IngestParams
from leapgraph.model import LearningParams

ProfileName = Literal["default", "small"]


@dataclass(frozen=True, slots=True)
class MaterialProfile:
    """一组可复现的摄入与学习参数。"""

    name: str
    ingest_params: IngestParams
    learning_params: LearningParams
    description: str = ""


def default_material_profile(
    *, protected_terms: Iterable[str] = ()
) -> MaterialProfile:
    """默认材料配置：保持既有行为，只允许追加概念保护词。"""
    return MaterialProfile(
        name="default",
        ingest_params=IngestParams(
            protected_terms=frozenset(protected_terms),
        ),
        learning_params=LearningParams(),
        description="通用材料；共现至少两次才建边。",
    )


def small_material_profile(
    *, protected_terms: Iterable[str] = ()
) -> MaterialProfile:
    """小规模个人材料配置。

    段落保留语境，单片段最多 12 个概念以限制全连接噪声；共现门槛降为
    1，避免只出现一次但对作者重要的主题被过滤；每节点最多保留 30 条
    最强边，抑制单次共现造成的边爆炸。概念保护词由调用方显式提供，
    库不内置任何个人词表。
    """
    return MaterialProfile(
        name="small",
        ingest_params=IngestParams(
            unit="paragraph",
            max_terms=12,
            quality_filter=True,
            protected_terms=frozenset(protected_terms),
        ),
        learning_params=LearningParams(
            min_cooccurrence=1,
            max_neighbors_per_node=30,
            source_weights={
                "notes": 1.0,
                "research": 0.9,
                "product": 0.65,
                "list": 0.5,
                "chat": 0.45,
            },
        ),
        description="小规模个人材料；保留单次共现并做边稀疏化。",
    )


def resolve_material_profile(
    profile: ProfileName | MaterialProfile | None,
    *,
    protected_terms: Iterable[str] = (),
) -> MaterialProfile | None:
    """把 profile 名称解析为配置；None 表示完全沿用旧默认。"""
    if profile is None:
        return None
    terms = frozenset(protected_terms)
    if isinstance(profile, MaterialProfile):
        if not terms:
            return profile
        return replace(
            profile,
            ingest_params=replace(
                profile.ingest_params,
                protected_terms=profile.ingest_params.protected_terms | terms,
            ),
        )
    if profile == "default":
        return default_material_profile(protected_terms=terms)
    if profile == "small":
        return small_material_profile(protected_terms=terms)
    raise ValueError(f"未知材料 profile: {profile!r}（可选 default / small）")


def recommend_material_profile(char_count: int) -> ProfileName:
    """按字符数给出建议，不自动改变调用方选择。

    阈值来自真实个人材料验证的保守边界：三万字以内优先保留主题召回；
    更大材料先用默认配置，避免单次共现边爆炸。该函数只推荐，不执行。
    """
    if char_count < 0:
        raise ValueError("char_count 不能为负数")
    return "small" if char_count <= 30_000 else "default"
