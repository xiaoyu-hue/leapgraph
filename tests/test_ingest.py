"""ingest.py 单元测试：切分、过滤、去重、窗口、文件读取。

主体测试注入假分词器，不依赖 jieba；末尾单独一组验证 jieba 真实行为，
未安装时自动跳过，保证 CI 在最小依赖下也能跑全绿。
"""

from __future__ import annotations

import pytest

from leapgraph.io.ingest import (
    IngestError,
    IngestParams,
    build_episode_records,
    build_episodes,
    ingest_file,
    load_stopwords,
    normalize_fullwidth,
    split_units,
    strip_appendix,
)


def tok_n(text: str):
    """按空白切词、词性统一为名词的假分词器。"""
    return [(w, "n") for w in text.split()]


def tok_with_grammar(text: str):
    """把以 ``#`` 开头的词标为助词，用于验证词性过滤。"""
    out = []
    for w in text.split():
        if w.startswith("#"):
            out.append((w[1:], "u"))
        else:
            out.append((w, "n"))
    return out


class TestSplitUnits:
    def test_sentence_split(self):
        assert split_units("甲。乙！丙？", "sentence") == ["甲", "乙", "丙"]

    def test_sentence_split_on_newline(self):
        assert split_units("甲\n乙", "sentence") == ["甲", "乙"]

    def test_paragraph_split(self):
        assert split_units("甲\n\n乙", "paragraph") == ["甲", "乙"]

    def test_blank_units_dropped(self):
        assert split_units("甲。。。乙", "sentence") == ["甲", "乙"]

    def test_unknown_unit_raises(self):
        with pytest.raises(IngestError):
            split_units("甲。乙", "chapter")


class TestBuildEpisodes:
    def test_basic_conversion(self):
        eps = build_episodes("月亮 故乡 月亮", tokenizer=tok_n)
        assert eps == [["月亮", "故乡"]]

    def test_dedup_within_episode(self):
        eps = build_episodes("甲 乙 甲 乙 甲", tokenizer=tok_n)
        assert eps == [["甲", "乙"]]

    def test_stopwords_filtered(self):
        eps = build_episodes("的 月亮 故乡", tokenizer=tok_n)
        assert eps == [["月亮", "故乡"]]

    def test_english_and_traditional_function_words_filtered(self):
        eps = build_episodes(
            "The model and the data 於 會 氣候 變化", tokenizer=tok_n
        )
        assert eps == [["model", "data", "气候", "变化"]]

    def test_pos_filter_drops_particles(self):
        eps = build_episodes("月亮 #的 故乡", tokenizer=tok_with_grammar)
        assert eps == [["月亮", "故乡"]]

    def test_pos_filter_disabled(self):
        params = IngestParams(use_pos=False)
        eps = build_episodes("月亮 #的 故乡", params, tokenizer=tok_with_grammar)
        # 关闭词性过滤后"的"仍在停用词表里，因此被停用词挡住
        assert "的" not in [w for e in eps for w in e]
        assert "月亮" in eps[0]

    def test_min_length_filters_single_char(self):
        params = IngestParams(min_length=2)
        eps = build_episodes("月 月亮 故乡", params, tokenizer=tok_n)
        assert eps == [["月亮", "故乡"]]

    def test_single_term_episode_dropped(self):
        eps = build_episodes("月亮。的。故乡 月亮 故乡", tokenizer=tok_n)
        assert eps == [["故乡", "月亮"]]

    def test_empty_text(self):
        assert build_episodes("", tokenizer=tok_n) == []

    def test_all_stopwords_yields_nothing(self):
        assert build_episodes("的 了 是", tokenizer=tok_n) == []

    def test_custom_stopwords_extend_default(self):
        params = IngestParams(stopwords=IngestParams().stopwords | {"月亮"})
        eps = build_episodes("月亮 故乡 酒", params, tokenizer=tok_n)
        assert eps == [["故乡", "酒"]]

    def test_max_terms_windows_with_overlap(self):
        terms = " ".join(f"词{i}" for i in range(10))
        eps = build_episodes(terms, IngestParams(max_terms=4), tokenizer=tok_n)
        assert len(eps) > 1
        assert all(len(e) <= 4 for e in eps)
        # 相邻窗口共享词汇，验证重叠生效
        assert set(eps[0]) & set(eps[1])

    def test_max_terms_disabled_keeps_single_episode(self):
        terms = " ".join(f"词{i}" for i in range(10))
        eps = build_episodes(terms, IngestParams(max_terms=0), tokenizer=tok_n)
        assert len(eps) == 1
        assert len(eps[0]) == 10

    def test_tokenizer_without_pos_skips_pos_filter(self):
        # 词性为空串时分词器不提供词性信息，应保留而非全部丢弃
        eps = build_episodes("月亮 故乡", tokenizer=lambda t: [(w, "") for w in t.split()])
        assert eps == [["月亮", "故乡"]]


class TestFullwidthNormalization:
    def test_letters_and_digits_to_halfwidth(self):
        assert normalize_fullwidth("阿Ｑ") == "阿Q"
        assert normalize_fullwidth("１９２１") == "1921"
        assert normalize_fullwidth("ＡＢＣａｂｃ") == "ABCabc"

    def test_chinese_punctuation_preserved(self):
        # NFKC 会把「，」变成 ","，导致 split_units 失效，这里必须保持全角
        raw = "月光，故乡。他说：「走！」"
        assert normalize_fullwidth(raw) == raw

    def test_build_episodes_normalizes_before_tokenizing(self):
        # 分词器看到的是已归一的文本
        seen = []

        def tok(text):
            seen.append(text)
            return [(w, "n") for w in text.split()]

        build_episodes("阿Ｑ 未庄", tokenizer=tok)
        assert seen == ["阿Q 未庄"]

    def test_fullwidth_letter_merges_with_chinese(self):
        # 归一后「阿Q」是一个整体，不再是「阿」+「Q」两个 token
        eps = build_episodes("阿Ｑ 未庄", tokenizer=tok_n)
        assert eps == [["阿Q", "未庄"]]


class TestScriptNormalization:
    def test_traditional_concepts_merge_to_simplified(self):
        pytest.importorskip("opencc")
        eps = build_episodes("湯姆 喜歡 氣候。汤姆 喜欢 气候", tokenizer=tok_n)
        assert eps == [["汤姆", "喜欢", "气候"], ["汤姆", "喜欢", "气候"]]

    def test_evidence_text_keeps_original_script(self):
        pytest.importorskip("opencc")
        records = build_episode_records(
            "湯姆 喜歡 氣候變化", IngestParams(unit="paragraph"), tokenizer=tok_n
        )
        assert records[0].concepts == ("汤姆", "喜欢", "气候变化")
        assert records[0].text == "湯姆 喜歡 氣候變化"

    def test_none_preserves_original_script(self):
        eps = build_episodes(
            "湯姆 喜歡 氣候",
            IngestParams(normalize_script="none"),
            tokenizer=tok_n,
        )
        assert eps == [["湯姆", "喜歡", "氣候"]]

    def test_unknown_script_mode_raises(self):
        with pytest.raises(IngestError):
            build_episodes(
                "汤姆 气候",
                IngestParams(normalize_script="traditional"),
                tokenizer=tok_n,
            )


class TestAppendixStripping:
    """文末注释剥离：只认「密集且成块」的编号注释，其余一律不动。"""

    def test_plain_text_returns_unchanged(self):
        text = "女娲忽然醒来了。\n伊似乎是从梦中惊醒的。\n"
        assert strip_appendix(text) == text

    def test_dense_appendix_at_tail_is_removed(self):
        body = "女娲忽然醒来了。\n伊似乎是从梦中惊醒的。\n"
        notes = (
            "〔１〕本篇最初发表于一九二二年十二月一日《晨报四周纪念增刊》。\n"
            "〔２〕女娲 神话传说中的人类始祖，见于《说文》等书。\n"
            "〔３〕伊 指女娲，五四时期常以「伊」代「她」。\n"
        )
        assert strip_appendix(body + notes) == body

    def test_inline_reference_marker_is_not_appendix(self):
        # 正文硬换行把引用标记顶到行首，标记后紧跟的是句子而非注释
        text = "〔２〕忽然醒来了，天地间还是一片混沌。\n伊揉一揉自己的眼睛。\n"
        assert strip_appendix(text) == text

    def test_two_entries_are_not_enough(self):
        text = "正文一段，内容足够长。\n〔１〕注释一，长度足够。\n〔２〕注释二，长度足够。\n"
        assert strip_appendix(text) == text

    def test_text_that_is_all_appendix_is_left_alone(self):
        # 没有正文可留时不动原文，避免把整篇删空
        text = "〔１〕注释一，长度足够。\n〔２〕注释二，长度足够。\n〔３〕注释三，长度足够。\n"
        assert strip_appendix(text) == text

    @pytest.mark.parametrize("mark", ["〔１〕", "⑷", "①", "（⒑）", "（1）", "[1]"])
    def test_supported_marker_forms(self, mark):
        body = "正文内容足够长，可以保留下来。\n"
        notes = "".join(f"{mark} 第{i}条注释，正文足够长。\n" for i in range(3))
        assert strip_appendix(body + notes) == body

    def test_build_episodes_strips_appendix_by_default(self):
        body = "月色 思念 中秋\n"
        notes = (
            "〔１〕 本篇 最初 发表 于 晨报 增刊 上面\n"
            "〔２〕 中秋 指 农历 八月 十五 这天\n"
            "〔３〕 这里 还有 一条 足够 长 的 注释\n"
        )
        words = {w for ep in build_episodes(body + notes, tokenizer=tok_n) for w in ep}
        assert "月色" in words
        assert "增刊" not in words
        assert "注释" not in words

    def test_build_episodes_can_keep_appendix(self):
        body = "月色 思念 中秋\n"
        notes = (
            "〔１〕 本篇 最初 发表 于 晨报 增刊 上面\n"
            "〔２〕 中秋 指 农历 八月 十五 这天\n"
            "〔３〕 这里 还有 一条 足够 长 的 注释\n"
        )
        words = {
            w
            for ep in build_episodes(body + notes, IngestParams(strip_appendix=False), tokenizer=tok_n)
            for w in ep
        }
        assert "增刊" in words


class TestFileIO:
    def test_load_stopwords(self, tmp_path):
        p = tmp_path / "stop.txt"
        p.write_text("# 注释\n月亮\n\n故乡\n", encoding="utf-8")
        assert load_stopwords(p) == frozenset({"月亮", "故乡"})

    def test_load_stopwords_missing(self, tmp_path):
        with pytest.raises(IngestError):
            load_stopwords(tmp_path / "nope.txt")

    def test_ingest_file(self, tmp_path):
        p = tmp_path / "a.txt"
        p.write_text("月亮 故乡。月亮 酒 故乡。", encoding="utf-8")
        eps = ingest_file(p, tokenizer=tok_n)
        assert eps == [["月亮", "故乡"], ["月亮", "酒", "故乡"]]

    def test_ingest_file_missing(self, tmp_path):
        with pytest.raises(IngestError):
            ingest_file(tmp_path / "nope.txt", tokenizer=tok_n)

    def test_ingest_file_not_utf8(self, tmp_path):
        p = tmp_path / "gbk.txt"
        p.write_bytes("月亮故乡".encode("gbk"))
        with pytest.raises(IngestError):
            ingest_file(p, tokenizer=tok_n)


class TestJiebaIntegration:
    """真实分词器行为。未安装 jieba 时跳过。"""

    def test_extracts_nouns_and_drops_particles(self):
        pytest.importorskip("jieba")
        eps = build_episodes("窗外的月亮很亮，我想起了遥远的故乡。")
        flat = [w for e in eps for w in e]
        assert "月亮" in flat
        assert "故乡" in flat
        assert "的" not in flat
        assert "了" not in flat

    def test_hmm_can_be_disabled_for_fast_ingest(self):
        pytest.importorskip("jieba")
        eps = build_episodes(
            "窗外的月亮很亮，我想起了遥远的故乡。",
            IngestParams(hmm=False),
        )
        flat = [w for e in eps for w in e]
        assert "月亮" in flat
        assert "故乡" in flat

    def test_output_feeds_learning(self):
        pytest.importorskip("jieba")
        from leapgraph.core.learning import learn_weights
        from leapgraph.model import LearningParams

        text = "月亮 故乡。" * 3
        eps = build_episodes(text)
        g = learn_weights(eps, LearningParams())
        assert g.weight("月亮", "故乡") is not None


class TestEdgeCases:
    def test_blank_tokens_dropped(self):
        def tok(text):
            return [("", "n"), ("  ", "n"), ("月亮", "n"), ("故乡", "n")]

        assert build_episodes("x", tokenizer=tok) == [["月亮", "故乡"]]

    def test_stopwords_path_is_directory(self, tmp_path):
        with pytest.raises(IngestError):
            load_stopwords(tmp_path)

    def test_text_path_is_directory(self, tmp_path):
        with pytest.raises(IngestError):
            ingest_file(tmp_path, tokenizer=tok_n)

    def test_numeric_and_date_filtered(self):
        """日期与纯数字无联想价值，且会因重复成为伪枢纽。"""
        eps = build_episodes("七月 上海 发表 一九二一年 三日", tokenizer=tok_n)
        assert eps == [["上海", "发表"]]

    def test_negative_phrases_filtered(self):
        eps = build_episodes("不到 月亮 不能 故乡 不同", tokenizer=tok_n)
        assert eps == [["月亮", "故乡"]]

    def test_metadata_words_filtered(self):
        eps = build_episodes("作者 注释 月亮 故乡", tokenizer=tok_n)
        assert eps == [["月亮", "故乡"]]
