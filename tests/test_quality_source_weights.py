from leapgraph import EpisodeRecord, LeapGraph, LearningParams, small_material_profile
from leapgraph.io.ingest import IngestParams, build_episode_records


def tokenizer(text):
    return [("边界感","n"),("是不是","v"),("分寸感","n"),("学会","v"),("规则","n")]


def test_quality_filter_removes_function_and_generic_words():
    records = build_episode_records("边界感是不是分寸感学会规则", IngestParams(quality_filter=True, normalize_script="none"), tokenizer)
    assert records[0].concepts == ("边界感", "分寸感", "规则")


def test_small_profile_enables_quality_and_source_weights():
    profile = small_material_profile()
    assert profile.ingest_params.quality_filter
    assert profile.learning_params.source_weights["notes"] > profile.learning_params.source_weights["chat"]


def test_source_weights_change_learning():
    records = [
        EpisodeRecord(0, ("边界感", "规则"), source_kind="notes"),
        EpisodeRecord(1, ("边界感", "脏话"), source_kind="chat"),
        EpisodeRecord(2, ("规则", "行动"), source_kind="notes"),
        EpisodeRecord(3, ("脏话", "兄弟"), source_kind="chat"),
    ]
    weighted = LeapGraph.from_records(records, LearningParams(min_cooccurrence=1, source_weights={"notes":1,"chat":0.1}))
    plain = LeapGraph.from_records(records, LearningParams(min_cooccurrence=1))
    assert weighted.graph.neighbors("边界感")["规则"] != plain.graph.neighbors("边界感")["规则"]
