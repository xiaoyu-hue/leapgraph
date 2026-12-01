"""corpus.py 单元测试：清洗规则与错误类型。"""

import json

import pytest

from leapgraph.io.corpus import CorpusError, load_episodes


def write_json(tmp_path, data):
    p = tmp_path / "episodes.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return p


class TestLoadEpisodes:
    def test_valid_data(self, tmp_path):
        p = write_json(tmp_path, {"episodes": [["甲", "乙"], ["乙", "丙"]]})
        result = load_episodes(p)
        assert result == [["甲", "乙"], ["乙", "丙"]]

    def test_trim_and_drop_empty_labels(self, tmp_path):
        """AC-01-2：去空白、丢空标签。"""
        p = write_json(tmp_path, {"episodes": [["  甲  ", "", "  乙"]]})
        assert load_episodes(p) == [["甲", "乙"]]

    def test_drop_empty_episodes(self, tmp_path):
        p = write_json(tmp_path, {"episodes": [["", "  "], ["甲"]]})
        assert load_episodes(p) == [["甲"]]

    def test_duplicate_episodes_kept(self, tmp_path):
        p = write_json(tmp_path, {"episodes": [["甲", "乙"], ["甲", "乙"]]})
        assert len(load_episodes(p)) == 2

    def test_missing_file(self, tmp_path):
        with pytest.raises(CorpusError, match="文件不存在"):
            load_episodes(tmp_path / "nope.json")

    def test_bad_json(self, tmp_path):
        p = tmp_path / "bad.json"
        p.write_text("{ not json", encoding="utf-8")
        with pytest.raises(CorpusError, match="JSON 语法错误"):
            load_episodes(p)

    def test_missing_field(self, tmp_path):
        """AC-01-4：缺字段报错并指出字段名。"""
        p = write_json(tmp_path, {"data": []})
        with pytest.raises(CorpusError, match="episodes"):
            load_episodes(p)

    def test_episodes_not_list(self, tmp_path):
        p = write_json(tmp_path, {"episodes": "oops"})
        with pytest.raises(CorpusError, match="必须是数组"):
            load_episodes(p)

    def test_non_string_label(self, tmp_path):
        p = write_json(tmp_path, {"episodes": [["甲", 123]]})
        with pytest.raises(CorpusError, match="非字符串"):
            load_episodes(p)
