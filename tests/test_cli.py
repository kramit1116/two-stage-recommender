import json
from pathlib import Path

from tsr import cli


def test_report_and_baselines_run_on_synthetic_data(tmp_path: Path) -> None:
    small = ["--synthetic", "--users", "200", "--videos", "80", "--seed", "3"]
    assert cli.main(["report", *small, "--out", str(tmp_path / "r.json")]) == 0
    r = json.loads((tmp_path / "r.json").read_text())
    assert r["environment"]["data"] == "synthetic" and r["splits"]["rows"]["train"] > 0
    assert r["test_random"]["items_not_in_train"] >= 0 and set(r["splits"]) >= {"train", "val", "test_random", "test_standard"}
    assert cli.main(["baselines", *small, "--out", str(tmp_path / "b.json")]) == 0
    b = json.loads((tmp_path / "b.json").read_text())
    assert set(b["models"]) == {"popularity", "item_item", "als"}
    m = b["models"]["als"]["test_random"]
    assert {"metrics", "slices", "coverage@50", "diversity@50", "novelty@50"} <= set(m)
    assert set(b["paired_vs_popularity_test_random_recall@50"]) == {"item_item", "als"}


def test_retrieval_and_index_bench_run_on_synthetic_data(tmp_path: Path) -> None:
    small = ["--synthetic", "--users", "250", "--videos", "100", "--seed", "4"]
    assert cli.main(["retrieval", *small, "--epochs", "2", "--batch", "256", "--out", str(tmp_path / "r.json")]) == 0
    r = json.loads((tmp_path / "r.json").read_text())
    assert set(r["models"]) == {"two_tower_logq", "two_tower_plain"} and r["logq_effect_test_random_recall@50"]["n"] > 0
    assert r["index_on_real_pool"]["rows"][-1]["recall_vs_exact"] >= 0.9
    assert "mean_popularity_rank_of_top10" in r["models"]["two_tower_logq"]["test_random"]
    assert cli.main(["index-bench", "--items", "3000", "--out", str(tmp_path / "i.json")]) == 0
    i = json.loads((tmp_path / "i.json").read_text())
    assert i["synthetic"] and i["rows"][0]["ef"] == 16 and i["build_seconds"] >= 0
