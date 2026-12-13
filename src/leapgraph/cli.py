"""命令行适配层：解析参数、调用 LeapGraph、格式化输出、映射退出码。

本层是唯一把异常转成用户可读信息并设置退出码的地方，库使用者直接面向异常编程。

退出码约定：
    0 成功；1 未预期错误；2 输入数据/参数错误；3 版本不兼容；4 起点不存在；
    5 环境/配置缺失（如 mind 子命令没有大模型密钥）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from leapgraph import (
    CorpusError,
    DiffusionParameterError,
    DiffusionParams,
    IngestError,
    IngestParams,
    LearningParams,
    LeapGraph,
    RelatedParameterError,
    RelatedParams,
    UnknownNodeError,
    VersionMismatchError,
    WalkParams,
    __version__,
)
from leapgraph.core.walking import InvalidParameterError
from leapgraph.io.ingest import ingest_file_records, load_stopwords
from leapgraph.profiles import resolve_material_profile


def _non_negative_int(raw: str) -> int:
    """argparse 类型校验：非负整数。

    结果类的 top() 现在对负数抛 ValueError，命令行这一层要提前拦住，
    否则用户会看到 Python 调用栈而不是「参数不对」。
    """
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"需要整数，收到 {raw!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"不能为负数，收到 {value}")
    return value


def _add_source_args(parser: argparse.ArgumentParser) -> None:
    """给查询子命令加上来源视图参数，与 related 保持一致。"""
    parser.add_argument("--include-source", action="append", default=None, help="只看指定来源层，可重复")
    parser.add_argument("--exclude-source", action="append", default=None, help="排除指定来源层，可重复")


# 内置演示数据（demo 子命令使用，不依赖外部文件）
DEMO_EPISODES = [
    ["月色", "思念", "中秋", "烧烤"],
    ["月色", "思念", "中秋"],
    ["月色", "思念", "中秋"],
    ["大树", "木材", "房屋", "家"],
    ["大树", "木材", "房屋", "家"],
    ["海洋", "绵羊", "岛屿"],
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="leapgraph",
        description="从经验数据学习概念关联、执行概率跳跃与闭环检测",
    )
    parser.add_argument("--version", action="version", version=f"leapgraph {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_learn = sub.add_parser("learn", help="从经验数据学习并保存图")
    p_learn.add_argument("-i", "--input", required=True, help="经验数据 JSON 文件")
    p_learn.add_argument("-o", "--output", required=True, help="输出图 JSON 文件")
    p_learn.add_argument("--no-smoothing", action="store_true", help="关闭加一平滑")
    p_learn.add_argument(
        "--profile", choices=["default", "small"], default=None,
        help="材料规模配置；small 保留单次共现并做边稀疏化",
    )
    p_learn.add_argument(
        "--min-cooccurrence", type=int, default=None,
        help="共现次数下限，低于此值的概念对不建边；未指定时由 profile 决定",
    )
    p_learn.add_argument(
        "--max-neighbors", type=int, default=None,
        help="每节点最多保留的边数；未指定时由 profile 决定",
    )

    p_ingest = sub.add_parser("ingest", help="从纯文本提取概念片段")
    p_ingest.add_argument("-i", "--input", required=True, help="输入文本文件（UTF-8）")
    p_ingest.add_argument("-o", "--output", required=True, help="输出经验数据 JSON")
    p_ingest.add_argument(
        "--profile", choices=["default", "small"], default=None,
        help="材料规模配置；small 使用段落切分且单片段最多 12 个概念",
    )
    p_ingest.add_argument(
        "--unit", choices=["sentence", "paragraph"], default=None,
        help="片段切分单位；未指定时由 profile 决定，默认按句子",
    )
    p_ingest.add_argument(
        "--protected-term", action="append", default=[],
        help="必须作为完整概念保留的短语，可重复指定",
    )
    p_ingest.add_argument(
        "--source-kind",
        help="来源分层，如 notes/chat/list/product/research",
    )
    p_ingest.add_argument(
        "--alias", action="append", default=[], metavar="别名=规范名",
        help="概念别名归一，可重复，如 滑鼠=鼠标",
    )
    p_ingest.add_argument("--no-pos", action="store_true", help="不按词性过滤，只靠停用词")
    p_ingest.add_argument("--min-length", type=int, default=1, help="词长下限，默认 1")
    p_ingest.add_argument(
        "--max-terms", type=int, default=None,
        help="单片段最大词数，0 不限；未指定时由 profile 决定",
    )
    p_ingest.add_argument(
        "--keep-appendix", action="store_true",
        help="不剥离文末注释区；默认会剥离（注疏本、校注本建议保持默认）",
    )
    p_ingest.add_argument("--stopwords", help="自定义停用词文件，每行一个，追加到内置表")
    p_ingest.add_argument("--userdict", help="jieba 自定义词典，按行填写领域术语")
    p_ingest.add_argument(
        "--script", choices=["simplified", "none"], default="simplified",
        help="简繁归一：simplified 默认转简体合并概念，none 保留原字形",
    )
    p_ingest.add_argument(
        "--no-hmm", action="store_true",
        help="关闭 jieba HMM 未知词识别，摄入更快但未知专名更易切碎",
    )

    p_walk = sub.add_parser("walk", help="从起点执行带温度的跳跃")
    p_walk.add_argument("-g", "--graph", required=True, help="图 JSON 文件")
    p_walk.add_argument("-s", "--start", required=True, help="起点概念")
    p_walk.add_argument("-n", "--steps", type=int, default=5, help="步数，默认 5")
    p_walk.add_argument("-t", "--temperature", type=float, default=1.0, help="温度，默认 1.0")
    p_walk.add_argument("--seed", type=int, default=None, help="随机种子")
    p_walk.add_argument(
        "--repeat-penalty", type=float, default=WalkParams().repeat_penalty,
        help="近期重复访问惩罚，默认 2.0；设为 0 关闭",
    )
    p_walk.add_argument(
        "--allow-backtrack", action="store_true",
        help="允许立即回到上一个节点；默认避免，除非它是唯一邻居",
    )
    _add_source_args(p_walk)

    p_cycles = sub.add_parser("cycles", help="枚举图中的闭环")
    p_cycles.add_argument("-g", "--graph", required=True, help="图 JSON 文件")
    p_cycles.add_argument("--max-length", type=int, default=6, help="最大环长度，默认 6")
    _add_source_args(p_cycles)

    p_diffuse = sub.add_parser("diffuse", help="从种子扩散，输出全图相关度排序")
    p_diffuse.add_argument("-g", "--graph", required=True, help="图 JSON 文件")
    p_diffuse.add_argument(
        "-s", "--seed", required=True, action="append",
        help="种子概念，可重复指定多个",
    )
    p_diffuse.add_argument("-k", "--top", type=_non_negative_int, default=10, help="输出前 k 名，默认 10，不可为负")
    p_diffuse.add_argument(
        "--damping", type=float, default=DiffusionParams().damping,
        help="阻尼系数，取值 (0,1)，越大扩散越远，默认 0.96",
    )
    p_diffuse.add_argument(
        "--include-seeds", action="store_true", help="结果中包含种子本身（默认剔除）"
    )
    _add_source_args(p_diffuse)

    p_related = sub.add_parser("related", help="查询与某概念最相关的概念")
    p_related.add_argument("-g", "--graph", required=True, help="图 JSON 文件")
    p_related.add_argument("-s", "--seed", required=True, help="种子概念")
    _add_source_args(p_related)
    p_related.add_argument("-k", "--top", type=_non_negative_int, default=10, help="输出前 k 名，默认 10，不可为负")
    p_related.add_argument(
        "--damping", type=float, default=RelatedParams().damping,
        help="阻尼系数，越大扩散越远，须在 0 与 1 之间，默认 0.96",
    )
    p_related.add_argument(
        "--tol", type=float, default=RelatedParams().tol,
        help="收敛阈值，须为正数，默认 1e-6",
    )
    p_related.add_argument(
        "--evidence", action="store_true",
        help="启用证据二部图第三路信号",
    )
    p_related.add_argument(
        "--show-support", action="store_true",
        help="显示支撑片段；自动启用 --evidence",
    )

    p_complete = sub.add_parser("complete", help="多线索联想补全")
    p_complete.add_argument("-g", "--graph", required=True, help="图 JSON 文件")
    p_complete.add_argument(
        "-s", "--seed", required=True, action="append",
        help="线索概念，可重复指定多个",
    )
    p_complete.add_argument("-k", "--top", type=_non_negative_int, default=10, help="输出前 k 名")
    p_complete.add_argument("--show-support", action="store_true", help="显示支撑片段")
    _add_source_args(p_complete)

    p_explain = sub.add_parser("explain", help="查看两个概念的支撑片段")
    p_explain.add_argument("-g", "--graph", required=True, help="图 JSON 文件")
    p_explain.add_argument("-s", "--seed", required=True, help="种子概念")
    p_explain.add_argument("-c", "--candidate", required=True, help="候选概念")
    p_explain.add_argument("-k", "--top", type=_non_negative_int, default=3, help="最多显示片段数")
    _add_source_args(p_explain)

    p_alias = sub.add_parser("alias-suggest", help="建议疑似别名概念对，只建议不合并")
    p_alias.add_argument("-g", "--graph", required=True, help="图 JSON 文件")
    p_alias.add_argument("-k", "--top", type=_non_negative_int, default=20, help="输出前 k 条")

    sub.add_parser("demo", help="用内置数据跑通全流程")

    p_feedback = sub.add_parser(
        "feedback-import", help="把作者反馈 JSON 导入个人图并更新确认状态"
    )
    p_feedback.add_argument("-g", "--graph", required=True, help="个人图 JSON 文件")
    p_feedback.add_argument("-i", "--input", required=True, help="作者反馈 JSON")
    p_feedback.add_argument("-o", "--out", help="输出图 JSON；默认覆盖原图")

    p_mind = sub.add_parser(
        "mind",
        help="用大模型跑六个思维算子，展开成一张思维网络（需密钥，耗时数十秒到数分钟）",
    )
    p_mind.add_argument("seed", help="种子概念，例如 大树")
    p_mind.add_argument(
        "-g", "--graph",
        help="个人图 JSON；给定时六算子读取概念关系、证据、角色与作者反馈",
    )
    p_mind.add_argument(
        "--apply-candidates", action="store_true",
        help="把六算子提出的关系作为候选写回个人图，等待作者确认；需配合 --graph",
    )
    p_mind.add_argument(
        "--cycle", metavar="节点串",
        help='⑤闭环用的节点串，如 "养料→树木→落叶→腐朽"；不给则跳过该步',
    )
    p_mind.add_argument(
        "--depth", type=int, default=0,
        help="网状跳跃深度，0 不展开（默认）；每加一层调用次数成倍增长",
    )
    p_mind.add_argument("--branches", type=int, default=3, help="跳跃展开的分支上限，默认 3")
    p_mind.add_argument(
        "--workers", type=int, default=3, help="并发上限，免费端点建议不超过 3，默认 3"
    )
    p_mind.add_argument(
        "-o", "--out", metavar="目录",
        help="输出目录；给定时写出 mind-<种子>.md 与 mind-<种子>.json",
    )
    p_mind.add_argument(
        "--format", choices=["both", "md", "json"], default="both",
        help="配合 -o 决定写哪些格式，默认 both",
    )
    p_mind.add_argument("-q", "--quiet", action="store_true", help="不打印进度与计时，只输出结果")

    return parser


def cmd_learn(args: argparse.Namespace) -> int:
    profile = resolve_material_profile(args.profile)
    base = profile.learning_params if profile else LearningParams()
    lg = LeapGraph.from_file(args.input, LearningParams(
        smoothing=not args.no_smoothing,
        min_weight=base.min_weight,
        min_cooccurrence=(
            args.min_cooccurrence
            if args.min_cooccurrence is not None
            else base.min_cooccurrence
        ),
        max_neighbors_per_node=(
            args.max_neighbors
            if args.max_neighbors is not None
            else base.max_neighbors_per_node
        ),
        source_weights=base.source_weights,
    ))
    lg.save(args.output)
    print(f"学习完成：{len(lg.graph.nodes)} 个节点，{len(lg.graph.edges)} 条边 → {args.output}")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    stopwords = IngestParams().stopwords
    if args.stopwords:
        stopwords = stopwords | load_stopwords(args.stopwords)

    profile = resolve_material_profile(
        args.profile, protected_terms=args.protected_term
    )
    base = profile.ingest_params if profile else IngestParams()
    params = IngestParams(
        unit=args.unit or base.unit,
        min_length=args.min_length,
        use_pos=not args.no_pos,
        max_terms=args.max_terms if args.max_terms is not None else base.max_terms,
        stopwords=stopwords,
        userdict=args.userdict,
        strip_appendix=not args.keep_appendix,
        normalize_script=args.script,
        hmm=not args.no_hmm,
        protected_terms=base.protected_terms,
        aliases={
            item.split("=", 1)[0].strip(): item.split("=", 1)[1].strip()
            for item in args.alias
            if "=" in item
        },
    )
    records = ingest_file_records(args.input, params, source_kind=args.source_kind)
    episodes = [list(record.concepts) for record in records]
    if not episodes:
        print(
            "未提取到任何片段：文本可能全是停用词，或每个单元的概念不足两个",
            file=sys.stderr,
        )
        return 2

    concepts = {word for episode in episodes for word in episode}
    payload = {
        "episodes": [
            {
                "concepts": list(record.concepts),
                "text": record.text,
                "source": record.source,
                "offset": record.offset,
                "source_kind": record.source_kind,
            }
            for record in records
        ],
        "meta": {
            "source": str(args.input),
            "profile": args.profile or "default",
            "unit": params.unit,
            "max_terms": params.max_terms,
            "protected_terms": sorted(params.protected_terms),
            "aliases": dict(params.aliases),
            "source_kind": args.source_kind,
            "use_pos": not args.no_pos,
            "normalize_script": args.script,
            "hmm": not args.no_hmm,
            "episode_count": len(episodes),
            "concept_count": len(concepts),
        },
    }
    Path(args.output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"提取完成：{len(episodes)} 个片段，{len(concepts)} 个概念 → {args.output}")
    return 0


def cmd_walk(args: argparse.Namespace) -> int:
    lg = LeapGraph.load(args.graph)
    result = lg.walk(args.start, WalkParams(
        temperature=args.temperature,
        steps=args.steps,
        seed=args.seed,
        avoid_backtrack=not args.allow_backtrack,
        repeat_penalty=args.repeat_penalty,
    ), include_sources=args.include_source, exclude_sources=args.exclude_source)
    print(" → ".join(result.path))
    for i, step in enumerate(result.steps, 1):
        probs = ", ".join(f"{n}={p:.3f}" for n, p in step.candidates.items())
        print(f"  第{i}步 {step.source}: [{probs}] → 选 {step.chosen}")
    return 0


def cmd_cycles(args: argparse.Namespace) -> int:
    lg = LeapGraph.load(args.graph)
    cycles = lg.cycles(args.max_length, include_sources=args.include_source, exclude_sources=args.exclude_source)
    if not cycles:
        print("未发现闭环")
    else:
        print(f"发现 {len(cycles)} 个闭环：")
        for c in cycles:
            print("  " + " → ".join(c) + " → " + c[0])
    return 0


def cmd_diffuse(args: argparse.Namespace) -> int:
    lg = LeapGraph.load(args.graph)
    result = lg.diffuse(args.seed, DiffusionParams(damping=args.damping), include_sources=args.include_source, exclude_sources=args.exclude_source)
    seeds = "、".join(args.seed)
    rank = 1
    for node, score in result.top(args.top, exclude_seeds=not args.include_seeds):
        print(f"{rank:>3}. {node:<12} {score:.6f}")
        rank += 1
    print(
        f"\n种子：{seeds}；节点 {len(result.scores)} 个；"
        f"迭代 {result.iterations} 轮，{'已收敛' if result.converged else '未收敛'}",
        file=sys.stderr,
    )
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    print("LeapGraph 演示（内置数据）\n")
    lg = LeapGraph.from_episodes(DEMO_EPISODES)
    print(f"学习结果：{len(lg.graph.nodes)} 个节点，{len(lg.graph.edges)} 条边")
    print("\n月色的邻居：")
    for node, w in sorted(lg.graph.neighbors("月色").items(), key=lambda x: -x[1]):
        print(f"  {node}: {w:.3f}")
    print("\n从月色跳跃 5 步（种子 42）：")
    print("  " + " → ".join(lg.walk("月色", WalkParams(steps=5, seed=42)).path))
    cycles = lg.cycles()
    print(f"\n闭环：{len(cycles)} 个")
    for c in cycles[:5]:
        print("  " + " → ".join(c) + " → " + c[0])
    return 0


def _print_support(support) -> None:
    for record in support:
        label = record.source or f"片段 {record.id}"
        text = record.text or "、".join(record.concepts)
        print(f"      [{label}] {text}")


def cmd_related(args: argparse.Namespace) -> int:
    lg = LeapGraph.load(args.graph)
    params = RelatedParams(damping=args.damping, tol=args.tol)
    if args.evidence or args.show_support:
        evidence_result = (lg.source_view(args.include_source,args.exclude_source) if args.include_source or args.exclude_source else lg).related_evidence(args.seed, params)
        for rank, item in enumerate(evidence_result.top(args.top), 1):
            print(f"{rank:>3}. {item.concept:<12} {item.score:.6f}")
            if args.show_support:
                _print_support(item.support)
        print(
            f"\n种子：{args.seed}；证据片段 {len(lg.records)} 个；"
            f"候选 {len(evidence_result.ranking)} 个",
            file=sys.stderr,
        )
        return 0
    result = lg.related(args.seed, params, include_sources=args.include_source, exclude_sources=args.exclude_source)
    for rank, (node, score) in enumerate(result.top(args.top), 1):
        print(f"{rank:>3}. {node:<12} {score:.6f}")
    print(
        f"\n种子：{result.seed}；度数 {result.seed_degree}；"
        f"候选 {len(result.ranking)} 个",
        file=sys.stderr,
    )
    return 0


def cmd_complete(args: argparse.Namespace) -> int:
    lg = LeapGraph.load(args.graph)
    result = lg.complete(args.seed, include_sources=args.include_source, exclude_sources=args.exclude_source)
    for rank, item in enumerate(result.top(args.top), 1):
        print(f"{rank:>3}. {item.concept:<12} {item.score:.6f}")
        if args.show_support:
            _print_support(item.support)
    print(
        f"\n线索：{'、'.join(args.seed)}；证据片段 {len(lg.records)} 个",
        file=sys.stderr,
    )
    return 0


def cmd_explain(args: argparse.Namespace) -> int:
    lg = LeapGraph.load(args.graph)
    support = lg.explain(args.seed, args.candidate, support_limit=args.top, include_sources=args.include_source, exclude_sources=args.exclude_source)
    if not support:
        print("没有同时包含两个概念的直接支撑片段")
        return 0
    _print_support(support)
    return 0


def cmd_alias_suggest(args: argparse.Namespace) -> int:
    from leapgraph.io.ingest import suggest_aliases
    lg = LeapGraph.load(args.graph)
    for left, right, score in suggest_aliases(lg.records, limit=args.top):
        print(f"{left} <-> {right}  {score:.3f}")
    return 0


MIND_CONFIG_HELP = """\
大模型配置不完整，思维方法无法调用。

请在当前终端设置两个环境变量（缺一不可）：

  export LEAPGRAPH_MIND_KEY="你的密钥"
  export LEAPGRAPH_MIND_BASE_URL="https://你的服务/v1"

端点需为 OpenAI 兼容接口，通常以 /v1 结尾。LeapGraph 不内置默认端点，
也不会把你的概念与文本发往任何第三方服务。

设置后直接重跑本命令即可。密钥只从环境变量读取，不写入任何文件，
也不会出现在日志或报错信息里。"""


def _mind_slug(seed: str) -> str:
    """把种子概念转成安全的文件名片段。"""
    bad = set('\\/:*?"<>|')
    cleaned = "".join("_" if (c in bad or c.isspace()) else c for c in seed).strip("._")
    return (cleaned or "mind")[:40]


def _render_branch_md(node, level: int) -> str:
    """把跳跃分支渲染成 Markdown 小节。"""
    level = min(level, 6)
    out = [f"{'#' * level} {node.concept}", ""]
    if node.content.strip():
        out += [node.content.strip(), ""]
    if not node.complete:
        out += ["> 该分支输出不完整。", ""]
    for child in node.children:
        out.append(_render_branch_md(child, level + 1))
    return "\n".join(out)


def _render_mind_md(mm, meta: dict[str, str]) -> str:
    """把思维网络渲染成可归档的 Markdown。"""
    from leapgraph.mind import STEP_LABELS

    out = [f"# 思维网络 ·「{mm.seed}」", "", "| 项目 | 内容 |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in meta.items()]
    out.append("")
    for key, label in STEP_LABELS:
        r = mm.results.get(key)
        if not r:
            continue
        flag = "" if r.complete else "（输出不完整）"
        out += [f"## {label}{flag}", "", r.content.strip(), ""]
    if mm.branches:
        out += [f"## ⑦ 跳跃展开（{len(mm.branches)} 支）", ""]
        for b in mm.branches:
            out.append(_render_branch_md(b, 3))
    if mm.incomplete:
        out += ["---", "", f"> 不完整步骤：{'、'.join(mm.incomplete)}", ""]
    return "\n".join(out).rstrip() + "\n"


def cmd_mind(args: argparse.Namespace) -> int:
    # 延迟导入：只有本子命令才加载思维方法子包，其余命令不受影响。
    try:
        from leapgraph.mind import (
            LLMClient,
            LLMConfig,
            apply_candidate_relations,
            think,
            think_grounded,
        )
    except ImportError as exc:
        print(f"错误：无法加载思维方法子包（{exc}）", file=sys.stderr)
        return 5

    try:
        cfg = LLMConfig.from_env()
    except RuntimeError:
        print(MIND_CONFIG_HELP, file=sys.stderr)
        return 5

    if args.depth < 0:
        print("参数错误：--depth 不能为负", file=sys.stderr)
        return 2
    if args.workers < 1:
        print("参数错误：--workers 至少为 1", file=sys.stderr)
        return 2
    if args.apply_candidates and not args.graph:
        print("参数错误：--apply-candidates 需要配合 --graph", file=sys.stderr)
        return 2

    quiet = args.quiet
    if not quiet:
        print(f"模型 {cfg.model}（密钥 {cfg.masked_key()}）", file=sys.stderr)

    client = LLMClient(cfg, verbose=not quiet)
    started = time.perf_counter()
    personal_graph = LeapGraph.load(args.graph) if args.graph else None
    try:
        if personal_graph is not None:
            mm = think_grounded(
                client,
                personal_graph,
                args.seed,
                include_cycle=args.cycle,
                expand_depth=args.depth,
                max_branches=args.branches,
                max_workers=args.workers,
                verbose=not quiet,
            )
        else:
            mm = think(
                client,
                args.seed,
                include_cycle=args.cycle,
                expand_depth=args.depth,
                max_branches=args.branches,
                max_workers=args.workers,
                verbose=not quiet,
            )
    except KeyboardInterrupt:
        print("\n已中断，未写出任何文件。", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(f"思考失败：{exc}", file=sys.stderr)
        print("提示：免费端点可能排队或限流，稍后重试通常可恢复。", file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - started

    print(mm.render())

    if personal_graph is not None and args.apply_candidates:
        applied = apply_candidate_relations(personal_graph, mm)
        personal_graph.save(args.graph)
        print(
            f"已写入 {len(applied)} 条候选关系，等待作者确认 → {args.graph}",
            file=sys.stderr,
        )

    if not quiet:
        tail = f"完成：{elapsed:.1f}s，{client.calls} 次模型调用"
        if mm.incomplete:
            tail += f"；不完整步骤：{'、'.join(mm.incomplete)}"
        print("\n" + tail, file=sys.stderr)

    if not args.out:
        if not quiet:
            print("提示：加 -o 目录 可把结果存成 Markdown 与 JSON 文件。", file=sys.stderr)
        return 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = _mind_slug(args.seed)
    meta = {
        "种子": mm.seed,
        "模型": cfg.model,
        "生成时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "耗时": f"{elapsed:.1f}s",
        "模型调用": f"{client.calls} 次",
        "跳跃深度": str(args.depth),
        "不完整步骤": "、".join(mm.incomplete) if mm.incomplete else "无",
    }

    written: list[Path] = []
    if args.format in ("both", "md"):
        p = out_dir / f"mind-{slug}.md"
        p.write_text(_render_mind_md(mm, meta), encoding="utf-8")
        written.append(p)
    if args.format in ("both", "json"):
        p = out_dir / f"mind-{slug}.json"
        p.write_text(
            json.dumps({"meta": meta, **mm.to_dict()}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        written.append(p)

    for p in written:
        print(f"已保存 → {p}", file=sys.stderr)
    return 0



def cmd_feedback_import(args: argparse.Namespace) -> int:
    lg = LeapGraph.load(args.graph)
    result = lg.import_feedback_file(args.input)
    output = args.out or args.graph
    lg.save(output)
    print(
        f"反馈导入完成：新增 {result.imported} 条，跳过重复 {result.skipped_duplicates} 条，"
        f"新建概念标注 {result.created_concepts} 个，候选关系 {result.created_relations} 条 → {output}"
    )
    return 0


HANDLERS = {
    "learn": cmd_learn,
    "walk": cmd_walk,
    "cycles": cmd_cycles,
    "diffuse": cmd_diffuse,
    "related": cmd_related,
    "complete": cmd_complete,
    "explain": cmd_explain,
    "demo": cmd_demo,
    "ingest": cmd_ingest,
    "mind": cmd_mind,
    "feedback-import": cmd_feedback_import,
    "alias-suggest": cmd_alias_suggest,
}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    try:
        return HANDLERS[args.command](args)
    except CorpusError as exc:
        print(f"数据错误：{exc}", file=sys.stderr)
        return 2
    except IngestError as exc:
        print(f"文本错误：{exc}", file=sys.stderr)
        return 2
    except VersionMismatchError as exc:
        print(f"版本错误：{exc}", file=sys.stderr)
        return 3
    except UnknownNodeError as exc:
        print(f"起点错误：{exc}", file=sys.stderr)
        return 4
    except DiffusionParameterError as exc:
        print(f"扩散参数错误：{exc}", file=sys.stderr)
        return 4
    except RelatedParameterError as exc:
        print(f"相关度参数错误：{exc}", file=sys.stderr)
        return 4
    except InvalidParameterError as exc:
        print(f"参数错误：{exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
