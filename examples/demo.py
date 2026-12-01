"""端到端示例：加载经验数据 → 学习 → 跳跃 → 闭环 → 保存 → 重新加载。

运行：python3 examples/demo.py（需已安装 leapgraph）
"""

from pathlib import Path

from leapgraph import LearningParams, LeapGraph, WalkParams

BASE = Path(__file__).resolve().parent


def main() -> None:
    data_path = BASE / "episodes.json"
    out_path = BASE / "graph.json"

    lg = LeapGraph.from_file(data_path, LearningParams())
    print(f"学习完成：{len(lg.graph.nodes)} 节点，{len(lg.graph.edges)} 边")

    result = lg.walk("月色", WalkParams(steps=5, temperature=1.0, seed=42))
    print("跳跃路径：" + " → ".join(result.path))

    cycles = lg.cycles()
    print(f"闭环数：{len(cycles)}")

    lg.save(out_path)
    restored = LeapGraph.load(out_path)
    assert restored.graph.to_edges() == lg.graph.to_edges()
    print(f"保存并重新加载成功：{out_path}")


if __name__ == "__main__":
    main()
