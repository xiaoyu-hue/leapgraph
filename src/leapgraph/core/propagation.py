"""个性化 PageRank 扩散：一次算出全图相关度排序。

为什么需要它（v0.4 变更）：
    带温度的随机游走只产出"一条路径"，路径长度有限、会在局部打转，
    且温度参数对结果的影响不稳定。要回答"跟 X 最相关的是什么"，
    系统必须给出全图排序，而不是一次采样的脚印。

算法：
    设 s 为种子分布（单种子时 s(seed)=1，其余 0），P 为按列归一化的转移矩阵，
    d 为阻尼系数，则稳态分数满足
        π = (1 - d) · s + d · P π
    用幂迭代求解，直至相邻两轮的一范数差小于 tol。
    悬挂节点（无出边）的质量按 s 重新分配，保证分数总和恒为 1。

双后端（v0.5.0）：
    安装 `leapgraph[fast]` 且环境可导入 numpy/scipy 时，走 CSR 稀疏矩阵迭代；
    否则退回纯 Python 字典实现。两条路径给出相同排序（归一化后分数差 < 1e-6），
    只是速度差约两个数量级（5,346 节点、7.9 万边的实测：1.5 s → 7.7 ms）。

    scipy 采用惰性导入：`import leapgraph` 不会因此变慢，只有真正调用
    diffuse() 且未指定纯 Python 后端时才会尝试加载。可用环境变量
    LEAPGRAPH_PPR_BACKEND=python|scipy|auto 强制选择（默认 auto）。

设计要点：
    - 纯 Python 路径每轮遍历一次边表，复杂度 O(E)，不构造稠密矩阵。
    - 结果按 (分数降序, 名称升序) 排序，同分也稳定，保证可复现。
    - 不依赖随机数，同一输入永远同一输出；与 walking 的采样语义区分开。
"""

from __future__ import annotations

import operator
import os
import threading
from collections.abc import Iterable
from functools import lru_cache
from typing import Any
from weakref import WeakKeyDictionary

from leapgraph.model import (
    DiffusionParams,
    DiffusionResult,
    Graph,
    LeapGraphError,
)

BACKEND_ENV = "LEAPGRAPH_PPR_BACKEND"

# 稀疏矩阵缓存：键是图对象，值附带构建时的 Graph.version。
# 用弱引用字典，图被回收时条目自动消失，不会持有内存。
# 图结构一变（add_edge 递增 version），缓存立即失效并重建。
_CACHE_LOCK = threading.Lock()
_MATRIX_CACHE: "WeakKeyDictionary[Graph, tuple[Any, ...]]" = WeakKeyDictionary()
_PY_CACHE: "WeakKeyDictionary[Graph, tuple[Any, ...]]" = WeakKeyDictionary()


class DiffusionParameterError(ValueError, LeapGraphError):
    """阻尼系数、种子或迭代参数非法。"""


@lru_cache(maxsize=1)
def _load_scipy() -> tuple[Any, Any] | None:
    """惰性导入 numpy 与 scipy.sparse；任一缺失时返回 None。

    结果被缓存：首次探测后不再重复尝试导入。若运行期间才安装依赖，
    需要重启进程或调用 ``reset_backend_cache()``。
    """
    try:
        import numpy
        import scipy.sparse
    except ImportError:
        return None
    return numpy, scipy.sparse


def reset_backend_cache() -> None:
    """清空后端探测缓存，供测试或运行期动态安装依赖后重新探测。"""
    _load_scipy.cache_clear()
    with _CACHE_LOCK:
        _MATRIX_CACHE.clear()
        _PY_CACHE.clear()


def resolve_backend(choice: str | None = None) -> str:
    """决定本次计算使用哪个后端。

    参数:
        choice: 显式指定 "python" / "scipy" / "auto"；None 时读环境变量，
            再缺省为 "auto"。

    返回:
        "python" 或 "scipy"。

    异常:
        DiffusionParameterError: 显式要求 scipy 但环境中不可用，或取值非法。
    """
    if choice is None:
        choice = os.environ.get(BACKEND_ENV, "auto")
    choice = choice.strip().lower()
    if choice not in ("auto", "python", "scipy"):
        raise DiffusionParameterError(
            f"{BACKEND_ENV} 只能取 auto、python 或 scipy，收到: {choice!r}"
        )
    if choice == "python":
        return "python"
    modules = _load_scipy()
    if choice == "scipy":
        if modules is None:
            raise DiffusionParameterError(
                "已指定 scipy 后端，但无法导入 numpy/scipy；"
                "请执行 pip install 'leapgraph[fast]'"
            )
        return "scipy"
    return "scipy" if modules is not None else "python"


def _build_seed_distribution(
    graph: Graph, seeds: Iterable[str]
) -> dict[str, float]:
    """把种子列表转成归一化的种子分布，并校验其存在性。"""
    unique: list[str] = []
    seen: set[str] = set()
    for node in seeds:
        if node not in seen:
            seen.add(node)
            unique.append(node)
    if not unique:
        raise DiffusionParameterError("seeds 不能为空")
    missing = [n for n in unique if not graph.has_node(n)]
    if missing:
        available = "、".join(sorted(graph.nodes)[:10]) or "（空）"
        raise DiffusionParameterError(
            f"种子不在图中: {'、'.join(missing)}；可用节点示例: {available}"
        )
    share = 1.0 / len(unique)
    return {node: share for node in unique}


def _python_payload(
    graph: Graph,
) -> tuple[list[str], dict[str, int], list[int], list[int], list[float], list[int]]:
    """构建（或复用）纯 Python 路径的扁平转移表。

    结构：节点按名称排序编号，第 i 个节点的出边落在邻接数组的
    ``offsets[i] : offsets[i + 1]`` 区间里，权重已按行归一化。
    用整数下标代替字典键，是因为内层循环每轮要跑遍全部边（5,175 节点图
    约 5.4 万条），字典查表的开销占了迭代时间的大头——实测字典版 3.4 s、
    扁平数组版 1.4 s，结果差在 1e-18 量级。

    与 scipy 路径一样按 ``Graph.version`` 缓存：图结构不变就只建一次。
    """
    with _CACHE_LOCK:
        cached = _PY_CACHE.get(graph)
        if cached is not None and cached[0] == graph.version:
            return cached[1:]

    nodes = sorted(graph.nodes)
    index = {node: position for position, node in enumerate(nodes)}
    offsets = [0]
    neighbors: list[int] = []
    probs: list[float] = []
    dangling: list[int] = []

    for position, node in enumerate(nodes):
        row = graph.adjacency.get(node, {})
        total = 0.0
        for weight in row.values():
            if weight > 0.0:
                total += weight
        if total > 0.0:
            for neighbor, weight in row.items():
                if weight > 0.0:
                    neighbors.append(index[neighbor])
                    probs.append(weight / total)
        else:
            dangling.append(position)
        offsets.append(len(neighbors))

    payload = (nodes, index, offsets, neighbors, probs, dangling)
    with _CACHE_LOCK:
        _PY_CACHE[graph] = (graph.version, *payload)
    return payload


def _iterate_python(
    graph: Graph,
    seed_dist: dict[str, float],
    params: DiffusionParams,
) -> tuple[dict[str, float], int, bool]:
    """纯 Python 扁平数组实现：零依赖路径，任何环境都能跑。"""
    nodes, index, offsets, neighbors, probs, _dangling = _python_payload(graph)
    size = len(nodes)

    seed_vector = [0.0] * size
    for node, share in seed_dist.items():
        seed_vector[index[node]] = share

    restart = 1.0 - params.damping
    base = [restart * share for share in seed_vector]
    current = seed_vector[:]
    following = [0.0] * size
    iterations = 0
    converged = False

    for _ in range(params.max_iter):
        iterations += 1
        following[:] = base
        dangling_mass = 0.0

        for position in range(size):
            mass = current[position]
            if mass <= 0.0:
                continue
            start, end = offsets[position], offsets[position + 1]
            if start == end:  # 无出边：这一份质量悬空
                dangling_mass += mass
                continue
            spread = params.damping * mass
            for edge in range(start, end):
                following[neighbors[edge]] += spread * probs[edge]

        # 悬挂质量按种子分布回流，维持总质量为 1
        if dangling_mass > 0.0:
            back = params.damping * dangling_mass
            for position, share in enumerate(seed_vector):
                if share:
                    following[position] += back * share

        delta = sum(map(abs, map(operator.sub, following, current)))
        current, following = following, current
        if delta < params.tol:
            converged = True
            break

    return dict(zip(nodes, current)), iterations, converged


def _sparse_payload(
    graph: Graph, modules: tuple[Any, Any]
) -> tuple[tuple[str, ...], dict[str, int], Any, Any, bool]:
    """构建（或复用）列随机转移矩阵，按图版本号做失效判断。

    矩阵构建占单次查询的大头：5,346 节点的图重建一次约 70 ms，而迭代本身
    只要 8 ms。建图完成后结构不再变化，因此按 ``Graph.version`` 缓存命中后
    可省掉这部分开销，把单次查询从 ~85 ms 降到 ~8 ms。
    """
    numpy, sparse = modules
    with _CACHE_LOCK:
        cached = _MATRIX_CACHE.get(graph)
        if cached is not None and cached[0] == graph.version:
            return cached[1:]

    nodes = tuple(sorted(graph.nodes))
    index = {node: position for position, node in enumerate(nodes)}
    size = len(nodes)

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    dangling: list[int] = []

    # 直接读内部邻接表（只读），避免为每个节点复制一次字典
    for node in nodes:
        column = index[node]
        neighbors = graph.adjacency.get(node, {})
        total = 0.0
        for weight in neighbors.values():
            if weight > 0.0:
                total += weight
        if total <= 0.0:
            dangling.append(column)
            continue
        for neighbor, weight in neighbors.items():
            if weight > 0.0:
                rows.append(index[neighbor])
                cols.append(column)
                data.append(weight / total)

    shape = (size, size)
    if data:
        transition = sparse.csr_matrix(
            (data, (rows, cols)), shape=shape, dtype=numpy.float64
        )
    else:
        transition = sparse.csr_matrix(shape, dtype=numpy.float64)

    dangling_mask = numpy.zeros(size, dtype=bool)
    for position in dangling:
        dangling_mask[position] = True

    payload = (nodes, index, transition, dangling_mask, bool(dangling))
    with _CACHE_LOCK:
        _MATRIX_CACHE[graph] = (graph.version, *payload)
    return payload


def _iterate_sparse(
    graph: Graph,
    seed_dist: dict[str, float],
    params: DiffusionParams,
    nodes: list[str],
    modules: tuple[Any, Any],
) -> tuple[dict[str, float], int, bool]:
    """scipy 稀疏矩阵实现：与纯 Python 路径数学等价，靠 BLAS 加速。"""
    numpy, _sparse = modules
    cached_nodes, index, transition, dangling_mask, has_dangling = _sparse_payload(
        graph, modules
    )

    size = len(cached_nodes)
    seed_vector = numpy.zeros(size, dtype=numpy.float64)
    for node, share in seed_dist.items():
        seed_vector[index[node]] = share

    pi = seed_vector.copy()
    restart = 1.0 - params.damping
    iterations = 0
    converged = False

    for _ in range(params.max_iter):
        iterations += 1
        new_pi = restart * seed_vector + params.damping * (transition @ pi)
        if has_dangling:
            mass = float(pi[dangling_mask].sum())
            if mass > 0.0:
                new_pi = new_pi + params.damping * mass * seed_vector
        delta = float(numpy.abs(new_pi - pi).sum())
        pi = new_pi
        if delta < params.tol:
            converged = True
            break

    scores = {node: float(pi[index[node]]) for node in cached_nodes}
    return scores, iterations, converged


def diffuse(
    graph: Graph,
    seeds: str | Iterable[str],
    params: DiffusionParams | None = None,
    backend: str | None = None,
) -> DiffusionResult:
    """从种子节点出发做个性化 PageRank，返回全图相关度排序。

    参数:
        graph: 无向带权图。
        seeds: 单个种子节点名，或种子节点名序列。
        params: 扩散参数（阻尼、收敛阈值、最大轮数）。
        backend: 计算后端，"python" / "scipy" / "auto"；None 时读环境变量
            LEAPGRAPH_PPR_BACKEND，再缺省为自动选择（v0.5.0 新增）。

    返回:
        DiffusionResult: 分数、排序、迭代轮数、是否收敛与实际后端。

    异常:
        DiffusionParameterError: seeds 为空、种子不在图中、参数越界，
            或显式要求 scipy 但环境不可用。

    说明:
        悬空概率质量（无出边节点的分数）按种子分布回流，而非均匀回流全图，
        这使"孤岛节点"不会稀释种子附近的关联强度。两个后端遵循同一规则，
        归一化后分数差小于 1e-6，排序一致；仅迭代轮数可能相差一轮。
    """
    if params is None:
        params = DiffusionParams()
    if not 0.0 < params.damping < 1.0:
        raise DiffusionParameterError("damping 必须在 (0, 1) 开区间内")
    if params.max_iter < 1:
        raise DiffusionParameterError("max_iter 必须为正整数")
    if params.tol <= 0.0:
        raise DiffusionParameterError("tol 必须为正数")

    if isinstance(seeds, str):
        seed_names = [seeds]
    else:
        seed_names = list(seeds)

    seed_dist = _build_seed_distribution(graph, seed_names)
    chosen = resolve_backend(backend)

    if chosen == "scipy":
        modules = _load_scipy()
        assert modules is not None  # resolve_backend 已保证
        pi, iterations, converged = _iterate_sparse(
            graph, seed_dist, params, sorted(graph.nodes), modules
        )
    else:
        pi, iterations, converged = _iterate_python(graph, seed_dist, params)

    # 数值误差下总质量可能偏离 1，做一次归一化后再排序
    total = sum(pi.values())
    if total > 0.0:
        pi = {node: value / total for node, value in pi.items()}

    ranking = tuple(sorted(pi, key=lambda n: (-pi[n], n)))
    return DiffusionResult(
        seeds=tuple(seed_names),
        scores=pi,
        ranking=ranking,
        iterations=iterations,
        converged=converged,
        backend=chosen,
    )
