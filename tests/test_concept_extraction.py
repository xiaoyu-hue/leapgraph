from leapgraph import EpisodeRecord, suggest_aliases
from leapgraph.io.ingest import IngestParams, build_episode_records

def test_quality_filter_removes_fragments():
    records=build_episode_records('系统 能理 确后 全局视角',IngestParams(quality_filter=True,normalize_script='none'),tokenizer=lambda s:[(w,'n') for w in s.split()])
    assert records[0].concepts==('系统','全局视角')

def test_suggest_aliases():
    records=[EpisodeRecord(0,('边界感','分寸感')),EpisodeRecord(1,('边界','分寸感'))]
    assert suggest_aliases(records)[0][:2]==('边界','边界感')
