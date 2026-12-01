"""简单环枚举与规范化去重。

算法依据架构文档 4.4 节：
    1. 对每个节点作起点做 DFS，路径记录已访问节点。
    2. 只允许回到起点且路径长度 >= 3 时记录为环（排除 A-B-A 来回走）。
    3. 规范化：环按字典序旋转到最小表示，并与反向环比较取较小者作为唯一键。
    4. 集合去重后按长度、字典序排序返回。
"""

from __future__ import annotations

from leapgraph.model import Graph


def _canonical_cycle(cycle: tuple[str, ...]) -> tuple[str, ...]:
    """把环规范化：所有旋转中取字典序最小者，再与反向比较取较小者。"""
    n = len(cycle)
    rotations = [cycle[i:] + cycle[:i] for i in range(n)]
    forward = min(rotations)
    reversed_cycle = tuple(reversed(cycle))
    reverse_rotations = [reversed_cycle[i:] + reversed_cycle[:i] for i in range(n)]
    backward = min(reverse_rotations)
    return forward if forward <= backward else backward


def find_cycles(
    graph: Graph,
    max_length: int = 6,
) -> list[tuple[str, ...]]:
    """枚举图中长度不超过 max_length 的简单环，去重后排序返回。

    参数:
        graph: 无向带权图。
        max_length: 环的最大节点数，默认 6。小于 3 时无环可返回。

    返回:
        list[tuple[str, ...]]: 每个环为节点序列（不含重复的收尾起点），
            按 (长度, 字典序) 排序。
    """
    if max_length < 3:
        return []

    found: set[tuple[str, ...]] = set()

    def dfs(start: str, current: str, visited: tuple[str, ...]) -> None:
        for nxt in sorted(graph.neighbors(current)):
            if nxt == start:
                # 长度至少 3 才算环，排除 A-B-A
                if len(visited) >= 3:
                    found.add(_canonical_cycle(visited))
            elif nxt not in visited and len(visited) < max_length:
                dfs(start, nxt, visited + (nxt,))

    for node in sorted(graph.nodes):
        dfs(node, node, (node,))

    return sorted(found, key=lambda c: (len(c), c))
