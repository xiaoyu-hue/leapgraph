"""mind 结果缓存：按 (算子, 概念, 模型) 缓存到用户目录，避免重复调用。

设计要点：
- 缓存目录默认落在用户缓存目录（LEAPGRAPH_MIND_CACHE 可覆盖），不写死临时路径。
- 只缓存完整结果；残缺输出由调用方校验后决定是否写入。
- 纯标准库实现，不给核心库引入依赖。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def default_cache_dir() -> Path:
    """返回默认缓存目录，可通过环境变量覆盖（便于测试与自定义）。"""
    override = os.environ.get("LEAPGRAPH_MIND_CACHE")
    if override:
        return Path(override)
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base) if base else Path.home() / ".cache"
    return root / "leapgraph" / "mind"


def _key(op: str, concept: str, model: str) -> str:
    raw = f"{op}|{concept}|{model}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def get(op: str, concept: str, model: str, cache_dir: Path | None = None) -> str | None:
    """读缓存；文件缺失或损坏时返回 None（不抛异常）。"""
    p = (cache_dir or default_cache_dir()) / f"{_key(op, concept, model)}.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        answer = data.get("answer")
        return answer if isinstance(answer, str) else None
    except (OSError, ValueError, KeyError):
        return None


def put(op: str, concept: str, model: str, answer: str, cache_dir: Path | None = None) -> None:
    """写缓存；目录不存在时创建。写失败不抛异常（缓存是优化项，不应影响主流程）。"""
    try:
        d = cache_dir or default_cache_dir()
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{_key(op, concept, model)}.json"
        p.write_text(json.dumps(
            {"op": op, "concept": concept, "model": model, "answer": answer},
            ensure_ascii=False, indent=2,
        ), encoding="utf-8")
    except OSError:
        pass


def clear(cache_dir: Path | None = None) -> int:
    """清空缓存，返回删除的文件数。供用户手动清理。"""
    d = cache_dir or default_cache_dir()
    if not d.exists():
        return 0
    n = 0
    for p in d.glob("*.json"):
        try:
            p.unlink()
            n += 1
        except OSError:
            pass
    return n
