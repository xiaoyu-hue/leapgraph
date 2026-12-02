"""命令行适配层：解析参数、调用 LeapGraph、格式化输出、映射退出码。

本层是唯一把异常转成用户可读信息并设置退出码的地方，库使用者直接面向异常编程。

退出码约定：
    0 成功；1 未预期错误；2 输入数据/参数错误；3 版本不兼容；4 起点不存在。
"""

from __future__ import annotations

import argparse
import json
import sys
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
from leapgraph.io.ingest import ingest_file, load_stopwords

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
        "--min-cooccurrence", type=int, default=2,
        help="共现次数下限，低于此值的概念对不建边，默认 2",
    )

    p_ingest = sub.add_parser("ingest", help="从纯文本提取概念片段")
    p_ingest.add_argument("-i", "--input", required=True, help="输入文本文件（UTF-8）")
    p_ingest.add_argument("-o", "--output", required=True, help="输出经验数据 JSON")
    p_ingest.add_argument(
        "--unit", choices=["sentence", "paragraph"], default="sentence",
        help="片段切分单位，默认按句子",
    )
    p_ingest.add_argument("--no-pos", action="store_true", help="不按词性过滤，只靠停用词")
    p_ingest.add_argument("--min-length", type=int, default=1, help="词长下限，默认 1")
    p_ingest.add_argument(
        "--max-terms", type=int, default=0,
        help="单片段最大词数，0 不限；长文建议 20",
    )
    p_ingest.add_argument(
        "--keep-appendix", action="store_true",
        help="不剥离文末注释区；默认会剥离（注疏本、校注本建议保持默认）",
    )
    p_ingest.add_argument("--stopwords", help="自定义停用词文件，每行一个，追加到内置表")
    p_ingest.add_argument("--userdict", help="jieba 自定义词典，按行填写领域术语")

    p_walk = sub.add_parser("walk", help="从起点执行带温度的跳跃")
    p_walk.add_argument("-g", "--graph", required=True, help="图 JSON 文件")
    p_walk.add_argument("-s", "--start", required=True, help="起点概念")
    p_walk.add_argument("-n", "--steps", type=int, default=5, help="步数，默认 5")
    p_walk.add_argument("-t", "--temperature", type=float, default=1.0, help="温度，默认 1.0")
    p_walk.add_argument("--seed", type=int, default=None, help="随机种子")

    p_cycles = sub.add_parser("cycles", help="枚举图中的闭环")
    p_cycles.add_argument("-g", "--graph", required=True, help="图 JSON 文件")
    p_cycles.add_argument("--max-length", type=int, default=6, help="最大环长度，默认 6")

    p_diffuse = sub.add_parser("diffuse", help="从种子扩散，输出全图相关度排序")
    p_diffuse.add_argument("-g", "--graph", required=True, help="图 JSON 文件")
    p_diffuse.add_argument(
        "-s", "--seed", required=True, action="append",
        help="种子概念，可重复指定多个",
    )
    p_diffuse.add_argument("-k", "--top", type=int, default=10, help="输出前 k 名，默认 10")
    p_diffuse.add_argument(
        "--damping", type=float, default=0.85,
        help="阻尼系数，取值 (0,1)，越大扩散越远，默认 0.85",
    )
    p_diffuse.add_argument(
        "--include-seeds", action="store_true", help="结果中包含种子本身（默认剔除）"
    )

    p_related = sub.add_parser("related", help="查询与某概念最相关的概念（自动选策略）")
    p_related.add_argument("-g", "--graph", required=True, help="图 JSON 文件")
    p_related.add_argument("-s", "--seed", required=True, help="种子概念")
    p_related.add_argument("-k", "--top", type=int, default=10, help="输出前 k 名，默认 10")
    p_related.add_argument(
        "--degree-threshold", type=int, default=4,
        help="度数达到该值时用一阶排序，低于则用扩散补全，默认 4",
    )
    p_related.add_argument(
        "--hub-penalty", type=float, default=0.5,
        help="扩散时按度数惩罚枢纽词，越大惩罚越强，默认 0.5",
    )

    sub.add_parser("demo", help="用内置数据跑通全流程")

    return parser


def cmd_learn(args: argparse.Namespace) -> int:
    lg = LeapGraph.from_file(args.input, LearningParams(
        smoothing=not args.no_smoothing,
        min_cooccurrence=args.min_cooccurrence,
    ))
    lg.save(args.output)
    print(f"学习完成：{len(lg.graph.nodes)} 个节点，{len(lg.graph.edges)} 条边 → {args.output}")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    stopwords = IngestParams().stopwords
    if args.stopwords:
        stopwords = stopwords | load_stopwords(args.stopwords)

    params = IngestParams(
        unit=args.unit,
        min_length=args.min_length,
        use_pos=not args.no_pos,
        max_terms=args.max_terms,
        stopwords=stopwords,
        userdict=args.userdict,
        strip_appendix=not args.keep_appendix,
    )
    episodes = ingest_file(args.input, params)
    if not episodes:
        print(
            "未提取到任何片段：文本可能全是停用词，或每个单元的概念不足两个",
            file=sys.stderr,
        )
        return 2

    concepts = {word for episode in episodes for word in episode}
    payload = {
        "episodes": episodes,
        "meta": {
            "source": str(args.input),
            "unit": args.unit,
            "use_pos": not args.no_pos,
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
        temperature=args.temperature, steps=args.steps, seed=args.seed
    ))
    print(" → ".join(result.path))
    for i, step in enumerate(result.steps, 1):
        probs = ", ".join(f"{n}={p:.3f}" for n, p in step.candidates.items())
        print(f"  第{i}步 {step.source}: [{probs}] → 选 {step.chosen}")
    return 0


def cmd_cycles(args: argparse.Namespace) -> int:
    lg = LeapGraph.load(args.graph)
    cycles = lg.cycles(args.max_length)
    if not cycles:
        print("未发现闭环")
    else:
        print(f"发现 {len(cycles)} 个闭环：")
        for c in cycles:
            print("  " + " → ".join(c) + " → " + c[0])
    return 0


def cmd_diffuse(args: argparse.Namespace) -> int:
    lg = LeapGraph.load(args.graph)
    result = lg.diffuse(args.seed, DiffusionParams(damping=args.damping))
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


def cmd_related(args: argparse.Namespace) -> int:
    lg = LeapGraph.load(args.graph)
    result = lg.related(args.seed, RelatedParams(
        degree_threshold=args.degree_threshold,
        hub_penalty=args.hub_penalty,
    ))
    for rank, (node, score) in enumerate(result.top(args.top), 1):
        print(f"{rank:>3}. {node:<12} {score:.6f}")
    strategy = "一阶邻居" if result.method == "neighbors" else "扩散补全"
    print(
        f"\n种子：{result.seed}；度数 {result.seed_degree}，走{strategy}；"
        f"候选 {len(result.ranking)} 个",
        file=sys.stderr,
    )
    return 0


HANDLERS = {
    "learn": cmd_learn,
    "walk": cmd_walk,
    "cycles": cmd_cycles,
    "diffuse": cmd_diffuse,
    "related": cmd_related,
    "demo": cmd_demo,
    "ingest": cmd_ingest,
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
