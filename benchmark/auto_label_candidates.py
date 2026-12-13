"""自动预标注概念关联候选。

输入 CSV 至少包含 seed、candidate、score、source_kind、evidence。
输出增加 auto_label、confidence、reasons、evidence_trust_1_5。

该工具只做可审计的规则预标注，不把结果写成作者已确认判断。
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

FUNCTION_WORDS = {
    "是不是", "说成", "处处", "时刻", "应", "全程", "意思", "懂", "不够",
    "带", "不会", "方式", "干嘛", "拿", "求", "论", "活", "功", "卒",
    "拱", "柱", "灯", "群", "virtue", "LED",
}
GENERIC_WORDS = {
    "学会", "思考", "告诫", "犯错误", "兄弟", "恶心", "不想", "放弃",
    "阻碍", "干扰", "制定", "无法", "时机", "出发", "帮助", "完整",
    "创造", "努力", "正确", "犯错",
}
CORE_CONCEPTS = {
    "辩证思维", "边界感", "分寸感", "底线", "长期主义", "闭环", "反馈",
    "风险", "规则", "行动", "系统", "故事", "认知", "价值", "理解",
    "尊重", "联想力", "终身学习", "完美主义", "真情", "人性", "整体性",
    "对立统一", "全局视角", "求同存异", "论心论迹", "达克效应",
    "斯多葛主义", "成本", "承诺", "复利", "循序渐进", "刻舟求剑",
    "均衡", "忽视", "用户", "洞察", "痛点", "需求", "路径", "商业",
    "成就感", "过程", "运营", "发言", "管理员", "刷屏", "群聊", "讨论",
    "论心", "论迹", "逻辑思维", "荣华富贵", "可贵",
}
SYNONYMS = {
    frozenset(("边界感", "分寸感")),
    frozenset(("行动", "论迹")),
    frozenset(("真情", "承诺")),
    frozenset(("长期主义", "复利")),
    frozenset(("闭环", "反馈")),
    frozenset(("风险", "成本")),
}
SCENE_WORDS = {
    "养殖区", "农家", "娱乐区", "观赏鱼", "馆区", "鱼塘", "鸡鸭",
    "指示灯", "马达", "圆形", "地柱", "发电", "可换", "老奶奶", "马路",
    "不唐", "贪多", "实际", "只求", "持续增长",
}
SOURCE_WEIGHT = {"notes": 1.0, "research": 0.9, "product": 0.75, "list": 0.55, "chat": 0.45}


def label_row(row: dict[str, str]) -> dict[str, str]:
    seed = row["seed"].strip()
    candidate = row["candidate"].strip()
    evidence = row.get("evidence", "")
    source_kind = row.get("source_kind", "")
    rank = int(row.get("rank") or 99)
    score = float(row.get("score") or 0)
    reasons: list[str] = []
    quality = 0.0

    if candidate in FUNCTION_WORDS or len(candidate) == 1:
        quality -= 3
        reasons.append("功能词或碎片词")
    if candidate in GENERIC_WORDS:
        quality -= 1.5
        reasons.append("泛化动作词")
    if candidate in SCENE_WORDS:
        quality -= 2.2
        reasons.append("局部场景词，不足以代表思维概念")
    if candidate in CORE_CONCEPTS:
        quality += 2
        reasons.append("核心概念词")
    if seed in evidence and candidate in evidence:
        quality += 1.5
        reasons.append("证据同时包含种子与候选")
    elif evidence:
        quality += 0.5
        reasons.append("存在支撑片段")
    quality += SOURCE_WEIGHT.get(source_kind, 0.5)
    reasons.append(f"来源层={source_kind or 'unknown'}")
    quality += max(0.0, 1.0 - rank / 12)
    quality += score * 0.5

    if frozenset((seed, candidate)) in SYNONYMS or seed in candidate or candidate in seed:
        label = "相似"
        confidence = 0.82
        reasons.append("同义或构词接近")
    elif quality < 0.5:
        label = "无用"
        confidence = min(0.95, 0.65 + abs(quality) / 8)
    elif candidate in CORE_CONCEPTS and rank >= 4 and quality >= 3.2:
        label = "意外但有用"
        confidence = 0.72
        reasons.append("排名靠后但概念质量与证据较强")
    elif quality >= 3.0 and candidate in CORE_CONCEPTS:
        label = "相关"
        confidence = min(0.9, 0.55 + quality / 12)
    elif quality >= 1.6:
        label = "待验证"
        confidence = 0.55
    else:
        label = "无用"
        confidence = 0.68

    trust = 5 if seed in evidence and candidate in evidence and len(evidence) >= 20 else 3 if evidence else 1
    return {
        **row,
        "label": label,
        "auto_label": label,
        "confidence": f"{confidence:.2f}",
        "reasons": "；".join(reasons),
        "evidence_trust_1_5": str(trust),
        "notes": "自动预标注，未经作者确认",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="自动预标注概念关联候选")
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    with args.input.open(newline="", encoding="utf-8") as f:
        rows = [label_row(row) for row in csv.DictReader(f)]
    fields = list(rows[0]) if rows else []
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["auto_label"]] = counts.get(row["auto_label"], 0) + 1
    print(f"已标注 {len(rows)} 条：{counts} -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
