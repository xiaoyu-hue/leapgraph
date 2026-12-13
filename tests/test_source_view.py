import pytest
from leapgraph import EpisodeRecord, LeapGraph, LearningParams

def make():
    records=[
        EpisodeRecord(0,("系统","全局视角","反思"),source_kind="notes"),
        EpisodeRecord(1,("系统","电池","发电"),source_kind="product"),
        EpisodeRecord(2,("系统","全局视角"),source_kind="research"),
    ]
    return LeapGraph.from_records(records,LearningParams(min_cooccurrence=1))

def test_exclude_product_view():
    lg=make(); view=lg.source_view(exclude=["product"])
    assert "电池" not in view.graph.nodes
    assert "电池" in lg.graph.nodes
    assert [x for x,_ in lg.related("系统",exclude_sources=["product"]).top(3)][0]=="全局视角"

def test_include_and_exclude_conflict():
    with pytest.raises(ValueError): make().source_view(include=["notes"],exclude=["product"])

def test_empty_view_rejected():
    with pytest.raises(ValueError): make().source_view(include=["chat"])

def test_source_view_all_query_entries():
    lg=make()
    assert lg.diffuse("系统",exclude_sources=["product"]).ranking
    assert lg.complete(["系统"],exclude_sources=["product"]).top(1)
    assert lg.explain("系统","全局视角",exclude_sources=["product"])
    assert not lg.explain("系统","电池",exclude_sources=["product"]) if "电池" in lg.source_view(exclude=["product"]).graph.nodes else True

def test_cycles_and_open_loops_source_view():
    records=[
        EpisodeRecord(0,("风险","成本"),source_kind="notes"),
        EpisodeRecord(1,("风险","行动"),source_kind="product"),
        EpisodeRecord(2,("甲","乙"),source_kind="notes"),
        EpisodeRecord(3,("乙","丙"),source_kind="notes"),
        EpisodeRecord(4,("甲","丙"),source_kind="product"),
    ]
    lg=LeapGraph.from_records(records,LearningParams(min_cooccurrence=1))
    lg.annotate_concept("风险",["risk"])
    lg.annotate_concept("行动",["action"])
    # 产品片段补上甲-丙边才形成环；排除产品后环消失
    assert lg.cycles()
    assert lg.cycles(exclude_sources=["product"])==[]
    # 风险的行动对策只在产品片段里；排除后显现为未闭合
    assert "risk_without_countermeasure" not in {loop.kind for loop in lg.open_loops()}
    assert "risk_without_countermeasure" in {loop.kind for loop in lg.open_loops(exclude_sources=["product"])}

def test_cli_source_view_flags(tmp_path,capsys):
    from leapgraph.cli import main
    lg=make()
    path=tmp_path/"graph.json"
    lg.save(path)
    assert main(["cycles","-g",str(path),"--exclude-source","product"])==0
    assert main(["diffuse","-g",str(path),"-s","系统","--exclude-source","product"])==0
    out=capsys.readouterr().out
    assert "电池" not in out
    assert main(["walk","-g",str(path),"-s","系统","-n","2","--seed","42","--exclude-source","product"])==0
    assert "电池" not in capsys.readouterr().out
