import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "public_corpus_eval", ROOT / "benchmark" / "public_corpus_eval.py"
)
assert SPEC and SPEC.loader
public_corpus_eval = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(public_corpus_eval)


def test_manifest_covers_six_domains_with_licenses_and_hashes():
    manifest = json.loads(
        (ROOT / "benchmark" / "public_corpus_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    domains = {entry["domain"] for entry in manifest["documents"]}
    assert domains == {
        "encyclopedia",
        "literature_history",
        "technical_docs",
        "news",
        "dialogue",
        "papers",
    }
    assert len(manifest["documents"]) >= 20
    for entry in manifest["documents"]:
        assert entry["license"]
        assert entry["license_url"].startswith("https://")
        assert entry["source_url"].startswith("https://")
        assert len(entry["sha256"]) == 64


def test_clean_markdown_removes_frontmatter_code_and_links():
    text = """---
title: 示例
---
# 标题

[概念](https://example.com) 与 `代码`。

```python
print('noise')
```
"""
    cleaned = public_corpus_eval.clean_markdown(text)
    assert "概念" in cleaned
    assert "example.com" not in cleaned
    assert "noise" not in cleaned
    assert "title" not in cleaned


def test_normalize_text_is_stable():
    assert public_corpus_eval.normalize_text("甲  乙\r\n\r\n\r\n丙") == "甲 乙\n\n丙\n"
