"""文本摄入：把纯文本切分为概念片段，供 learn 直接消费。

上游是任意文本，下游是 episodes 列表。中间的四个环节决定最终图的质量：
分句、分词、过滤、去重。每环都可配置，默认值面向中文通用文本。

设计约束：
    * 核心库保持零运行时依赖——jieba 仅在调用默认分词器时延迟导入，
      未安装时给出可执行的安装提示，而不是在 import 阶段崩溃；
    * 分词器可注入，测试与替换都不需要安装 jieba；
    * 片段内按首次出现顺序去重，与 learning 层的共现统计口径一致。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from leapgraph.model import EpisodeRecord, LeapGraphError

# 分词器契约：输入一段文本，产出 (词, 词性) 序列；无词性时词性为空串。
Tokenizer = Callable[[str], Iterable[tuple[str, str]]]

# 句末标点与换行。不含英文句点，避免切碎小数与缩写。
_SENTENCE_END = re.compile(r"[。！？!?；;\n]+")
_PARAGRAPH_END = re.compile(r"\n\s*\n")

# 纯数字与日期：一九二一年、七月、三日、10月1日。这类词无联想价值，
# 且会因大量重复成为伪枢纽。
_NUMERIC = re.compile(r"^[〇零一二三四五六七八九十百千万亿两0-9０-９]+[年月日号时分秒点]?$")

# 文末注释的编号标记。注疏本用过的形式并不统一，同一本书里也可能混用：
# 《故事新编》用〔１〕，《呐喊》用（⒑）与⑷，另有全角方括号与圆括号数字。
# \d 在 str 模式下已覆盖全角数字，无需单列。
_APPENDIX_MARK = re.compile(
    r"^(?:"
    r"〔\d{1,2}〕"                    # 〔１〕
    r"|[⑴-⒇⒈-⒛]"                    # ⑴…⒇ 与 ⒈…⒛
    r"|[①-⑳]"                        # ① … ⑳
    r"|[（(][⑴-⒇⒈-⒛][）)]"           # （⒑）（⒈）(⑴)
    r"|[（(]\d{1,2}[）)]"              # （1） (12)
    r"|[\[［]\d{1,2}[］\]]"            # [1] ［１］
    r")"
)

# 全角 → 半角映射：只覆盖数字、大写字母、小写字母三段（U+FF10–FF19、
# FF21–FF3A、FF41–FF5A），统一减去 0xFEE0 得到对应 ASCII。
#
# 刻意不用 unicodedata.normalize("NFKC")：NFKC 会把中文全角标点「，。：；！？」
# 一并转成半角，而 split_units 依赖这些标点分句，整条摄入链会跟着失效。
#
# 触发场景是真实语料：鲁迅《阿Q正传》全篇写作「阿Ｑ」（283 次、半角 0 次），
# 不归一的话 jieba 会切成「阿」+「Ｑ」，两个 token 都被词性白名单丢弃，
# 主角直接从图里消失。
_FULLWIDTH_MAP: dict[int, int] = {
    code: code - 0xFEE0
    for code in (*range(0xFF10, 0xFF1A), *range(0xFF21, 0xFF3B), *range(0xFF41, 0xFF5B))
}

# 默认保留的词性前缀：名词类、动词、形容词、成语、习用语、时间词、处所词、英文
DEFAULT_POS_PREFIXES: tuple[str, ...] = ("n", "v", "a", "i", "l", "t", "s", "eng")

# 内置停用词：代词、助词、连词、介词、副词、数词与高频虚化动词。
# 只收虚词与语义空壳词；"月""酒""愁"这类实义单字一律保留。
DEFAULT_STOPWORDS: frozenset[str] = frozenset("""
我 你 他 她 它 我们 你们 他们 她们 它们 自己 别人 大家 咱们
这 那 这个 那个 这些 那些 这样 那样 这里 那里 这种 那种 这么 那么
什么 谁 哪 哪里 哪个 怎么 怎样 如何 为什么 多少
的 地 得 了 着 过 吗 呢 吧 啊 呀 哦 嗯 嘛 之 所 其 者
和 与 及 以及 或 或者 而且 并且 并 但 但是 然而 而 因为 所以 因此
如果 虽然 尽管 即使 不过 然后 于是 就是 还是 或者 另外 此外
在 从 向 往 对 对于 关于 通过 由于 为了 被 把 让 给 跟 同 按 按照
根据 除了 比 由 自 自从 随着 作为 成为
很 太 更 最 都 也 就 才 还 又 再 已经 曾 正在 一直 总 总是 只 只是
不 没 没有 别 不要 非常 特别 十分 比较 稍微 大概 也许 可能 或许
应该 必须 可以 能够 需要 想要 愿意
是 有 在 会 能 要 会 做 用 说 看 讲 想 觉得 认为 知道 表示 进行
来 去 到 上 下 里 外 中 内 前 后 出 进 回 起 开 住 掉 完
看着 看见 听见 听说 觉得 认为 表示 发现 开始 继续 出现 成为 属于
存在 发生 产生 意味 显得 变得 起来 出来 回来 进来 下来 上去 过去
像 好像 仿佛 似的 似乎 一样 一般 简直 竟然 居然 果然 仍然 依然 仍旧
总该 罢了 而已 之类 等等
不到 不出 不能 不见 不知 不肯 不敢 不用 不要 不同 不利 不平 不幸 不足
不该 不道 不准 不觉 不如 不成 不断 不过 不论 不管 不禁 不免
作者 注释 编者 出处 全文 未完 待续
现在 今天 昨天 明天 后天 前天 以后 以前 之前 之后 时候 时期
目前 最近 当时 同时 后来 起初 最后 首先 其次
一 二 三 四 五 六 七 八 九 十 百 千 万 亿 两 几 个 些 点 种 次
一个 一些 一样 一起 一定 一般 一切 其他 其它 每个 所有 全部 任何 某些
年 月 日 天 小时 分钟 秒 左右 以上 以下 之间 之中 其中 等等 等
於 于 會 們 這 那 個 為 为 為了 與 對於 關於 通過 由於 讓 給 跟 按照 根據
隨著 作為 成為 還 總 總是 沒 沒有 別 特別 比較 也許 或許 應該 必須 能夠
願意 說 講 覺得 認為 裡 內 進 開 來 時 後 見 聽 無 乃 曰 也 矣 焉 乎 哉
the of and to in is are was were be been being for on with as by at from or an
a this that these those it its we our you your they their he she his her i me
my not no yes if then than so such into over under between through during
before after above below up down out off again further once here there when
where why how all any both each few more most other some only own same too
very can will just should now do does did done have has had having would could
may might must shall
""".split())


QUALITY_STOPWORDS: frozenset[str] = frozenset("""
是不是 说成 处处 时刻 全程 意思 方式 干嘛 只求 实际 不够 无法 不会
学会 思考 告诫 犯错误 犯错 兄弟 恶心 不想 放弃 阻碍 干扰 制定 出发
帮助 完整 创造 努力 正确 活跃 脏话 乘以 我心 不唐 贪多 virtue LED
能理 确后 问谈 头脑 无脑 真好玩 好玩 摆在 静音 可换 来源 建立 记住
""".split())


class IngestError(LeapGraphError):
    """文本摄入错误：文件不可读、片段策略非法、分词器缺失。"""


@dataclass(slots=True)
class IngestParams:
    """文本摄入参数。

    属性:
        unit: 片段切分单位，``sentence`` 按句末标点，``paragraph`` 按空行。
        min_length: 词长下限，默认 1 保留单字实词（"月""愁"）。
        use_pos: 是否按词性过滤，默认开启；关闭后只靠停用词过滤。
        max_terms: 单片段词数上限，0 表示不限制；超出时按窗口切分并保留重叠。
        stopwords: 停用词集合，与调用方追加的词表合并后生效。
        userdict: jieba 自定义词典路径，按每行 ``词 [词频] [词性]`` 格式；仅默认分词器使用。
        strip_appendix: 是否剥离文末注释区，默认开启。对注疏本、校注本必要；
            对普通文本是无操作（检测不到密集注释区即原样返回）。
            关闭后注释里的书名、篇名会作为普通词参与共现。
        normalize_script: ``simplified``（默认）在分词前用 OpenCC t2s 把繁体
            转为简体，使「汤姆/湯姆」等简繁同词合并为同一概念；证据原文不改。
            ``none`` 保留原字形。默认模式需要 ``leapgraph[ingest]`` 中的
            opencc-py；自定义词典应使用简体词形。
        hmm: 是否启用 jieba HMM 未知词识别，默认开启。关闭后摄入显著更快，
            但未知专名更容易被切碎；仅默认分词器使用。
        aliases: 别名到规范概念的映射，如 {"滑鼠": "鼠标"}。别名与规范名
            都会作为保护短语识别，概念层统一保存规范名，证据原文不变。
        quality_filter: 是否启用概念质量过滤。开启后移除功能词、碎片词和
            泛化动作词；保护词不受影响。小材料模式默认开启。
        protected_terms: 调用方显式声明、必须作为完整概念保留的短语。
            默认分词器会把它们加入 jieba 词典；自定义分词器下，摄入层会
            在片段中识别这些短语并合并其组成部分。库不内置个人词表，
            保护词完全由材料所有者决定并可复现。
    """

    unit: str = "sentence"
    min_length: int = 1
    use_pos: bool = True
    max_terms: int = 0
    stopwords: frozenset[str] = field(default=DEFAULT_STOPWORDS)
    userdict: str | None = None
    strip_appendix: bool = True
    normalize_script: str = "simplified"
    hmm: bool = True
    quality_filter: bool = False
    protected_terms: frozenset[str] = field(default_factory=frozenset)
    aliases: Mapping[str, str] = field(default_factory=dict)


def load_stopwords(path: str | Path) -> frozenset[str]:
    """读取自定义停用词文件，每行一个，忽略空行与 ``#`` 注释。"""
    p = Path(path)
    if not p.exists():
        raise IngestError(f"停用词文件不存在: {p}")
    try:
        raw = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise IngestError(f"读取停用词文件失败: {p} — {exc}") from exc
    words = {
        line.strip()
        for line in raw.splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    return frozenset(words)


def normalize_fullwidth(text: str) -> str:
    """把全角数字与拉丁字母转成半角，中文标点保持不变。

    只处理 U+FF10–FF19、FF21–FF3A、FF41–FF5A 三段，避免像 NFKC 那样
    把「，。：；！？」一起转掉而破坏分句。
    """
    return text.translate(_FULLWIDTH_MAP)


def _is_appendix_entry(line: str) -> bool:
    """判断一行是否是文末注释条目的开头。

    注释条目 = 编号标记 + 至少 4 个字的正文。要求正文长度是为了排除
    正文中的引用标记（如「女娲〔２〕忽然醒来了」被硬换行顶到行首时，
    标记后面紧跟的是句子而不是注释）。
    """
    s = line.strip()
    if not _APPENDIX_MARK.match(s):
        return False
    rest = _APPENDIX_MARK.sub("", s, count=1).strip(" 　:：.、,，")
    return len(rest) >= 4


def strip_appendix(text: str) -> str:
    """剥离文末成区块排布的学术注释，返回正文部分。

    触发条件：文末存在连续 3 条以上编号注释，且注释区足够稠密
    （平均每条注释不超过 6 个非空行）。任一条件不满足即原样返回。

    为什么需要：注疏本语料常把注释整块排在文末，若不剥离，注释里的
    书名、篇名、考证用语会作为普通词进入共现统计。实测《鲁迅全集》
    中「记载」一度成为度 498 的枢纽词，任何种子扩散两步都会被拖进
    注释语义。

    保守性：只从文末往回找，不处理文首注释；检测不到密集注释区就
    不动原文，因此对普通文本是无操作。

    重要：本函数依赖原文的换行结构。若先做了段落合并（把连续行拼成一段），
    注释条目会和正文黏在一起，逐行识别随即失效。因此必须在任何段落重组
    之前调用，即 ``clean_md(strip_appendix(raw))`` 而非反过来。
    """
    lines = text.splitlines(keepends=True)
    content_idx = [i for i, line in enumerate(lines) if line.strip()]
    entries = [i for i in content_idx if _is_appendix_entry(lines[i])]
    if len(entries) < 3:
        return text

    for start in entries:
        # 第一行就是注释：说明没有正文可留，多半是识别失败，跳过。
        if start == content_idx[0]:
            continue
        tail = [i for i in content_idx if i >= start]
        n_entries = sum(1 for i in tail if _is_appendix_entry(lines[i]))
        if n_entries >= 3 and len(tail) / n_entries <= 6:
            return "".join(lines[:start])
    return text


def split_units(text: str, unit: str = "sentence") -> list[str]:
    """按句子或段落切分文本，丢弃空白单元。"""
    if unit == "sentence":
        parts = _SENTENCE_END.split(text)
    elif unit == "paragraph":
        parts = _PARAGRAPH_END.split(text)
    else:
        raise IngestError(f"未知的切分单位: {unit}（可选 sentence / paragraph）")
    return [p.strip() for p in parts if p.strip()]


_SCRIPT_CONVERTER: Callable[[str], str] | None = None


def _convert_to_simplified(text: str) -> str:
    """用 OpenCC t2s 转简体；转换器进程内缓存，延迟导入保持核心零依赖。"""
    global _SCRIPT_CONVERTER
    if _SCRIPT_CONVERTER is None:
        try:
            import opencc
        except ImportError as exc:
            raise IngestError(
                "简繁归一需要 opencc-py，请先安装：pip install 'leapgraph[ingest]'；"
                "或设置 IngestParams(normalize_script='none')"
            ) from exc
        _SCRIPT_CONVERTER = opencc.OpenCC("t2s").convert
    return _SCRIPT_CONVERTER(text)


def _make_jieba_tokenizer(
    userdict: str | None = None,
    *,
    hmm: bool = True,
    protected_terms: frozenset[str] = frozenset(),
) -> Tokenizer:
    """构造 jieba 词性分词器。延迟导入，保持核心库零依赖。"""
    try:
        import jieba
        import jieba.posseg as pseg
    except ImportError as exc:  # pragma: no cover - 未安装时的人工提示
        raise IngestError(
            "默认分词器需要 jieba，请先安装：pip install 'leapgraph[ingest]'"
        ) from exc

    if userdict:
        if not Path(userdict).exists():
            raise IngestError(f"自定义词典不存在: {userdict}")
        jieba.load_userdict(userdict)
    for term in sorted(protected_terms):
        if term.strip():
            jieba.add_word(term.strip(), freq=1_000_000, tag="n")

    def tokenize(text: str) -> Iterable[tuple[str, str]]:
        return [(word, flag) for word, flag in pseg.cut(text, HMM=hmm)]

    return tokenize


def _keep(word: str, flag: str, params: IngestParams) -> bool:
    """判定一个词是否保留为概念。"""
    if not word.strip():
        return False
    if word in params.stopwords or word.casefold() in params.stopwords:
        return False
    if params.quality_filter and word not in params.protected_terms:
        if word in QUALITY_STOPWORDS or len(word) == 1:
            return False
    if len(word) < params.min_length:
        return False
    if _NUMERIC.match(word):
        return False
    # 注入的分词器可能不产出词性，此时跳过词性过滤而非全部丢弃
    if params.use_pos and flag:
        if not any(flag.startswith(prefix) for prefix in DEFAULT_POS_PREFIXES):
            return False
    return True


def _windows(terms: Sequence[str], max_terms: int) -> list[list[str]]:
    """把超长片段切成带 25% 重叠的窗口，避免长句产生全连接噪声。"""
    overlap = max(1, max_terms // 4)
    step = max(1, max_terms - overlap)
    chunks: list[list[str]] = []
    for start in range(0, len(terms), step):
        chunk = list(terms[start : start + max_terms])
        if len(chunk) >= 2:
            chunks.append(chunk)
        if start + max_terms >= len(terms):
            break
    return chunks


def _apply_protected_terms(
    terms: list[str], unit_text: str, protected_terms: frozenset[str]
) -> list[str]:
    """把调用方声明的完整短语合并为概念，保留首次出现顺序。

    默认 jieba 分词器通常已直接产出完整短语；自定义分词器可能只产出
    组成部分。此时只要原文片段包含保护短语，就加入完整概念，并移除
    被该短语完全包含的组成部分，避免同一语义同时以碎片和整词重复计数。
    """
    present = [
        term.strip()
        for term in protected_terms
        if term.strip() and term.strip() in unit_text
    ]
    if not present:
        return terms
    present_set = set(present)
    merged = [
        term
        for term in terms
        if term in present_set
        or not any(term != protected and term in protected for protected in present)
    ]
    for term in sorted(present, key=unit_text.find):
        if term not in merged:
            merged.append(term)
    return merged


def normalize_aliases(
    concepts: Iterable[str], aliases: Mapping[str, str]
) -> tuple[str, ...]:
    """把别名归一为规范概念，并按首次出现顺序去重。"""
    result: list[str] = []
    seen: set[str] = set()
    for concept in concepts:
        canonical = aliases.get(concept, concept).strip()
        if canonical and canonical not in seen:
            seen.add(canonical)
            result.append(canonical)
    return tuple(result)


def build_episode_records(
    text: str,
    params: IngestParams | None = None,
    tokenizer: Tokenizer | None = None,
    source: str | None = None,
    source_kind: str | None = None,
) -> list[EpisodeRecord]:
    """把纯文本转成带原文出处的概念片段记录。"""
    params = params or IngestParams()
    if params.normalize_script not in {"simplified", "none"}:
        raise IngestError(
            f"未知的简繁归一模式: {params.normalize_script}"
            "（可选 simplified / none）"
        )
    aliases = {
        str(alias).strip(): str(canonical).strip()
        for alias, canonical in params.aliases.items()
        if str(alias).strip() and str(canonical).strip()
    }
    protected_terms = params.protected_terms | frozenset(aliases) | frozenset(
        aliases.values()
    )
    tokenize = (
        tokenizer
        if tokenizer is not None
        else _make_jieba_tokenizer(
            params.userdict,
            hmm=params.hmm,
            protected_terms=protected_terms,
        )
    )

    # 先归一再切分：全角字母若留到分词阶段，会被拆成单字符 token 并遭词性过滤。
    text = normalize_fullwidth(text)
    if params.strip_appendix:
        text = strip_appendix(text)

    records: list[EpisodeRecord] = []
    search_from = 0
    for unit_text in split_units(text, params.unit):
        offset = text.find(unit_text, search_from)
        if offset >= 0:
            search_from = offset + len(unit_text)
        seen: set[str] = set()
        terms: list[str] = []
        # 只转换分词输入：概念统一为简体，EpisodeRecord.text 保留原文出处。
        tokenize_text = (
            _convert_to_simplified(unit_text)
            if params.normalize_script == "simplified"
            else unit_text
        )
        for word, flag in tokenize(tokenize_text):
            cleaned = word.strip()
            if not cleaned or cleaned in seen:
                continue
            if not _keep(cleaned, flag, params):
                continue
            seen.add(cleaned)
            terms.append(cleaned)

        terms = _apply_protected_terms(terms, tokenize_text, protected_terms)
        terms = list(normalize_aliases(terms, aliases))
        if len(terms) < 2:
            continue
        windows = (
            _windows(terms, params.max_terms)
            if params.max_terms and len(terms) > params.max_terms
            else [terms]
        )
        for window in windows:
            records.append(
                EpisodeRecord(
                    id=len(records),
                    concepts=tuple(window),
                    text=unit_text,
                    source=source,
                    offset=offset if offset >= 0 else None,
                    source_kind=source_kind,
                )
            )
    return records


def build_episodes(
    text: str,
    params: IngestParams | None = None,
    tokenizer: Tokenizer | None = None,
) -> list[list[str]]:
    """把纯文本转成概念片段列表。

    返回每个片段内的概念序列（已去重、已过滤）。少于两个概念的片段
    被丢弃。需要原文出处时用 build_episode_records。
    """
    return [
        list(record.concepts)
        for record in build_episode_records(text, params, tokenizer)
    ]


def ingest_file(
    path: str | Path,
    params: IngestParams | None = None,
    tokenizer: Tokenizer | None = None,
) -> list[list[str]]:
    """读取 UTF-8 文本文件并转成概念片段。"""
    p = Path(path)
    if not p.exists():
        raise IngestError(f"文本文件不存在: {p}")
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise IngestError(f"读取文本文件失败: {p} — {exc}") from exc
    except UnicodeDecodeError as exc:
        raise IngestError(f"文本文件不是 UTF-8 编码: {p}") from exc
    return build_episodes(text, params, tokenizer)


def ingest_file_records(
    path: str | Path,
    params: IngestParams | None = None,
    tokenizer: Tokenizer | None = None,
    source_kind: str | None = None,
) -> list[EpisodeRecord]:
    """读取 UTF-8 文本文件并转成带来源路径的片段记录。"""
    p = Path(path)
    if not p.exists():
        raise IngestError(f"文本文件不存在: {p}")
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise IngestError(f"读取文本文件失败: {p} — {exc}") from exc
    except UnicodeDecodeError as exc:
        raise IngestError(f"文本文件不是 UTF-8 编码: {p}") from exc
    return build_episode_records(
        text, params, tokenizer, source=str(p), source_kind=source_kind
    )


def suggest_aliases(records: Iterable[EpisodeRecord], *, limit: int = 50) -> tuple[tuple[str, str, float], ...]:
    """建议疑似别名概念对，只建议、不自动合并。

    依据是共享字符比例与共同邻居比例。返回
    ``(概念A, 概念B, 分数)``，分数越高越值得人工确认。
    """
    from collections import Counter, defaultdict
    counts: Counter[str] = Counter()
    neighbors: dict[str, set[str]] = defaultdict(set)
    for record in records:
        concepts = tuple(dict.fromkeys(record.concepts))
        counts.update(concepts)
        for concept in concepts:
            neighbors[concept].update(c for c in concepts if c != concept)
    all_concepts = sorted(counts)
    suggestions: list[tuple[str, str, float]] = []
    for i, left in enumerate(all_concepts):
        for right in all_concepts[i + 1:]:
            if left in right or right in left:
                char_score = min(len(left), len(right)) / max(len(left), len(right))
            else:
                shared = len(set(left) & set(right))
                char_score = shared / max(len(set(left)), len(set(right))) if shared else 0.0
            if char_score < 0.5:
                continue
            union = neighbors[left] | neighbors[right]
            neighbor_score = len(neighbors[left] & neighbors[right]) / len(union) if union else 0.0
            score = round(0.65 * char_score + 0.35 * neighbor_score, 6)
            if score >= 0.45:
                suggestions.append((left, right, score))
    return tuple(sorted(suggestions, key=lambda x: (-x[2], x[0], x[1]))[:limit])
