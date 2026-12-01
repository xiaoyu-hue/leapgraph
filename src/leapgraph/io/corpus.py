"""经验数据加载与清洗。

数据格式为 JSON，顶层含 episodes 字段，每个片段是概念标签列表。
清洗规则（PRD FR-01）：标签去首尾空白、空标签丢弃、空片段丢弃、
重复片段保留（重复代表更高频次）。
"""

from __future__ import annotations

import json
from pathlib import Path

from leapgraph.model import LeapGraphError


class CorpusError(LeapGraphError):
    """经验数据格式、字段或读取错误。"""


def load_episodes(path: str | Path) -> list[list[str]]:
    """加载并清洗经验数据。

    参数:
        path: JSON 文件路径。

    返回:
        list[list[str]]: 清洗后的片段列表，保留片段顺序与重复。

    异常:
        CorpusError: 文件不存在、JSON 语法错误、缺少 episodes 字段、
            episodes 不是列表、或片段内元素不是字符串。
    """
    p = Path(path)
    if not p.exists():
        raise CorpusError(f"文件不存在: {p}")

    try:
        raw = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise CorpusError(f"读取文件失败: {p} — {exc}") from exc

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise CorpusError(
            f"JSON 语法错误: {p} 第 {exc.lineno} 行第 {exc.colno} 列"
        ) from exc

    if not isinstance(data, dict):
        raise CorpusError(f"顶层必须是对象: {p}")

    if "episodes" not in data:
        raise CorpusError(f"缺少必需字段 'episodes': {p}")

    episodes = data["episodes"]
    if not isinstance(episodes, list):
        raise CorpusError(f"'episodes' 必须是数组: {p}")

    cleaned: list[list[str]] = []
    for idx, episode in enumerate(episodes):
        if not isinstance(episode, list):
            raise CorpusError(f"第 {idx} 个片段必须是数组: {p}")
        labels: list[str] = []
        for label in episode:
            if not isinstance(label, str):
                raise CorpusError(f"第 {idx} 个片段含非字符串标签: {p}")
            stripped = label.strip()
            if stripped:
                labels.append(stripped)
        # 空片段丢弃，非空片段保留（含重复片段）
        if labels:
            cleaned.append(labels)

    return cleaned
