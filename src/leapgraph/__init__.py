"""LeapGraph：从经验数据学习概念关联的零依赖算法库。

顶层导出核心类与函数，使用者可通过 import leapgraph 访问全部公共能力。
"""

from leapgraph.model import (
    DiffusionParams,
    DiffusionResult,
    Edge,
    EpisodeRecord,
    EvidenceItem,
    EvidenceParams,
    EvidenceResult,
    Graph,
    LeapGraphError,
    LearningParams,
    RelatedParams,
    RelatedResult,
    WalkParams,
    WalkResult,
    WalkStep,
)
from leapgraph.core.cycles import find_cycles
from leapgraph.core.learning import learn_weights
from leapgraph.core.propagation import (
    BACKEND_ENV,
    DiffusionParameterError,
    diffuse,
    reset_backend_cache,
    resolve_backend,
)
from leapgraph.core.evidence import EvidenceError, EvidenceIndex
from leapgraph.core.relevance import RelatedParameterError, related_nodes
from leapgraph.core.walking import random_walk
from leapgraph.service import LeapGraph, UnknownNodeError
from leapgraph.profiles import (
    MaterialProfile,
    default_material_profile,
    recommend_material_profile,
    resolve_material_profile,
    small_material_profile,
)
from leapgraph.io.corpus import CorpusError
from leapgraph.io.ingest import (
    IngestError,
    IngestParams,
    build_episode_records,
    build_episodes,
    ingest_file,
    ingest_file_records,
    normalize_fullwidth,
    strip_appendix,
)
from leapgraph.explorer import explorer_data, render_explorer, write_explorer
from leapgraph.io.serialize import VersionMismatchError
from leapgraph.thinking import (
    ConceptAnnotation,
    ConceptRole,
    FeedbackDecision,
    FeedbackImportResult,
    FeedbackRecord,
    OpenLoop,
    RelationAnnotation,
    RelationKind,
    ReviewStatus,
    ThinkingState,
)

__version__ = "0.13.0"

__all__ = [
    "ingest_file_records",
    "build_episode_records",
    "EvidenceIndex",
    "EvidenceError",
    "EvidenceResult",
    "EvidenceParams",
    "EvidenceItem",
    "EpisodeRecord",
    "DiffusionParams",
    "DiffusionResult",
    "DiffusionParameterError",
    "Edge",
    "Graph",
    "LeapGraphError",
    "LearningParams",
    "RelatedParams",
    "RelatedResult",
    "RelatedParameterError",
    "WalkParams",
    "WalkResult",
    "WalkStep",
    "LeapGraph",
    "UnknownNodeError",
    "MaterialProfile",
    "default_material_profile",
    "small_material_profile",
    "resolve_material_profile",
    "recommend_material_profile",
    "ConceptRole",
    "RelationKind",
    "ReviewStatus",
    "FeedbackDecision",
    "FeedbackImportResult",
    "ConceptAnnotation",
    "RelationAnnotation",
    "FeedbackRecord",
    "OpenLoop",
    "ThinkingState",
    "explorer_data",
    "render_explorer",
    "write_explorer",
    "CorpusError",
    "VersionMismatchError",
    "IngestError",
    "IngestParams",
    "learn_weights",
    "random_walk",
    "diffuse",
    "resolve_backend",
    "reset_backend_cache",
    "BACKEND_ENV",
    "related_nodes",
    "find_cycles",
    "build_episodes",
    "ingest_file",
    "normalize_fullwidth",
    "strip_appendix",
]
