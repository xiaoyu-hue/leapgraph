import importlib.util
from pathlib import Path

path = Path(__file__).parents[1] / "benchmark" / "auto_label_candidates.py"
spec = importlib.util.spec_from_file_location("auto_label_candidates", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_auto_label_marks_function_word_useless():
    row = module.label_row({"seed":"边界感","candidate":"是不是","rank":"1","score":"1","source_kind":"chat","evidence":"我是不是没边界感"})
    assert row["auto_label"] == "无用"


def test_auto_label_marks_synonym_similar():
    row = module.label_row({"seed":"边界感","candidate":"分寸感","rank":"2","score":"0.9","source_kind":"chat","evidence":"没分寸感也没边界感"})
    assert row["auto_label"] == "相似"
