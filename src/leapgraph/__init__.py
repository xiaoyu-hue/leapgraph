"""LeapGraph：从经验数据学习概念关联的零依赖算法库。

顶层导出核心类与函数，使用者可通过 import leapgraph 访问全部公共能力。
"""

from leapgraph.model import (
    DiffusionParams,
    DiffusionResult,
    Edge,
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
from leapgraph.core.propagation import DiffusionParameterError, diffuse
from leapgraph.core.relevance import RelatedParameterError, related_nodes
from leapgraph.core.walking import random_walk
from leapgraph.service import LeapGraph, UnknownNodeError
from leapgraph.io.corpus import CorpusError
from leapgraph.io.ingest import (
    IngestError,
    IngestParams,
    build_episodes,
    ingest_file,
    normalize_fullwidth,
)
from leapgraph.io.serialize import VersionMismatchError

__version__ = "0.4.1"

__all__ = [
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
    "CorpusError",
    "VersionMismatchError",
    "IngestError",
    "IngestParams",
    "learn_weights",
    "random_walk",
    "diffuse",
    "related_nodes",
    "find_cycles",
    "build_episodes",
    "ingest_file",
    "normalize_fullwidth",
]
