"""Run the baselines end to end on a set of tables and write one JSON file (with date, commit, hardware and data checksum)."""

from __future__ import annotations

import datetime as dt
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tsr import baselines, data, evaluate, metrics


def environment(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"

    return {
        "date": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%MZ"),
        "commit": git("rev-parse", "--short", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--", ".", ":!results")),  # results files themselves do not count
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpus": __import__("os").cpu_count(),
        **(extra or {}),
    }


def data_report(t: data.Tables, s: data.Splits) -> dict[str, Any]:
    """Counts and the split dates; the leakage-relevant facts (users and items of the test sets that never appear in training)."""
    train_users, train_items = set(s.train["user_id"]), set(s.train["video_id"])
    out: dict[str, Any] = {"splits": s.dates, "users": len(t.users), "videos": len(t.videos)}
    for name, df in (("test_random", s.test_random), ("test_standard", s.test_standard)):
        out[name] = {
            "events": len(df),
            "users": int(df["user_id"].nunique()),
            "users_not_in_train": int((~df["user_id"].drop_duplicates().isin(train_users)).sum()),
            "items_not_in_train": int((~df["video_id"].drop_duplicates().isin(train_items)).sum()),
            "click_rate": round(float(df["is_click"].mean()), 4),
        }
    out["train_click_rate"] = round(float(s.train["is_click"].mean()), 4)
    out["random_vs_policy_item_overlap_top50"] = _top_overlap(s.train, s.test_random)
    return out


def _top_overlap(a: pd.DataFrame, b: pd.DataFrame, n: int = 50) -> float:
    ta = set(a["video_id"].value_counts().index[:n])
    tb = set(b["video_id"].value_counts().index[:n])
    return round(len(ta & tb) / n, 3)


def run_baselines(t: data.Tables, s: data.Splits, ks: tuple[int, ...] = (10, 50, 200), seed: int = 0) -> dict[str, Any]:
    n_users, n_items = int(t.users["user_id"].max()) + 1, int(t.videos["video_id"].max()) + 1
    popularity_all = np.bincount(s.train.loc[s.train["is_click"] == 1, "video_id"].to_numpy(), minlength=n_items).astype(float)
    category = t.videos.set_index("video_id").reindex(range(n_items))["tag"].fillna(-1).to_numpy().astype(int)
    grids: dict[str, tuple[Any, dict[str, list[Any]]]] = {
        "popularity": (baselines.Popularity, {"window_days": [3, 7, None]}),
        "item_item": (baselines.ItemItem, {"shrink": [5.0, 20.0, 50.0]}),
        "als": (baselines.ALS, {"factors": [16, 32], "reg": [0.1, 1.0], "alpha": [10.0, 40.0]}),
    }
    if n_users > 10_000:  # the real data: each ALS fit is minutes in plain numpy, so the grid is smaller (stated in the README)
        grids["als"] = (baselines.ALS, {"factors": [32], "reg": [1.0], "alpha": [10.0, 40.0], "iterations": [8]})
    out: dict[str, Any] = {"ks": list(ks), "models": {}}
    for name, (make, grid) in grids.items():
        t0 = time.time()
        params, val_score = baselines.tune(make, grid, s.train, s.val, n_users, n_items, k=50)
        # the final model sees the validation days too; the test sets are later in time than all of them
        full = pd.concat([s.train, s.val], ignore_index=True)
        model = make(**params).fit(full, n_users, n_items)
        entry: dict[str, Any] = {"params": params, "val_recall@50": round(val_score, 4), "seconds": round(time.time() - t0, 1)}
        for test_name, test in (("test_random", s.test_random), ("test_standard", s.test_standard)):
            ev = evaluate.run(model.score, test, full, n_items, ks=ks)
            entry[test_name] = {
                "metrics": evaluate.summarise(ev),
                "slices": evaluate.slices(ev, full, test, n_items),
                "coverage@50": round(metrics.coverage([lst[:50] for lst in ev.lists], n_items), 4),
                "diversity@50": round(metrics.intra_list_diversity([lst[:50] for lst in ev.lists], category), 4),
                "novelty@50": round(metrics.novelty([lst[:50] for lst in ev.lists], popularity_all), 3),
            }
            entry[f"_per_user_{test_name}"] = {k: v.tolist() for k, v in ev.per_user.items() if k == "recall@50"}
        out["models"][name] = entry
    # paired differences against popularity on the main test set
    base = out["models"]["popularity"]["_per_user_test_random"]["recall@50"]
    out["paired_vs_popularity_test_random_recall@50"] = {
        n: metrics.paired_bootstrap(np.array(m["_per_user_test_random"]["recall@50"]), np.array(base))
        for n, m in out["models"].items()
        if n != "popularity"
    }
    for m in out["models"].values():
        for key in [k for k in m if k.startswith("_per_user")]:
            del m[key]
    return out


def write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, default=float))


def run_retrieval(t: data.Tables, s: data.Splits, cfg: Any = None, ks: tuple[int, ...] = (10, 50, 200)) -> dict[str, Any]:
    """Two-tower with and without the logQ correction, against the baselines' best settings read from `baselines` results.

    The towers are trained on the train split with early stopping on val, then evaluated with history that includes val.
    """
    from tsr import encode, two_tower

    n_users, n_items = int(t.users["user_id"].max()) + 1, int(t.videos["video_id"].max()) + 1
    enc = encode.encode(t.users, t.videos, n_users, n_items)
    full = pd.concat([s.train, s.val], ignore_index=True)
    item_pop = np.bincount(s.train.loc[s.train["is_click"] == 1, "video_id"].to_numpy(), minlength=n_items).astype(float)
    out: dict[str, Any] = {"ks": list(ks), "models": {}}
    for name, logq in (("two_tower_logq", True), ("two_tower_plain", False)):
        c = two_tower.TowerConfig(**{**(cfg.__dict__ if cfg else {}), "logq": logq})
        t0 = time.time()
        retr, hist = two_tower.train(s.train, s.val, enc, n_users, n_items, c)
        retr.histories = two_tower.user_histories(full, n_users, n_items, c.hist_len)
        config = {k: v for k, v in c.__dict__.items() if k != "extra"}
        entry: dict[str, Any] = {"config": config, "training": hist, "seconds": round(time.time() - t0, 1)}
        for test_name, test in (("test_random", s.test_random), ("test_standard", s.test_standard)):
            ev = evaluate.run(retr.score, test, full, n_items, ks=ks)
            entry[test_name] = {
                "metrics": evaluate.summarise(ev),
                "slices": evaluate.slices(ev, full, test, n_items),
                "coverage@50": round(metrics.coverage([lst[:50] for lst in ev.lists], n_items), 4),
                "diversity@50": round(metrics.intra_list_diversity([lst[:50] for lst in ev.lists], enc.category), 4),
                "novelty@50": round(metrics.novelty([lst[:50] for lst in ev.lists], item_pop + 1.0), 3),
                "mean_popularity_rank_of_top10": _mean_pop_rank(ev.lists, item_pop),
            }
            entry[f"_per_user_{test_name}"] = ev.per_user["recall@50"].tolist()
        out["models"][name] = entry
        out[f"_retr_{name}"] = retr
    a, b = out["models"]["two_tower_logq"], out["models"]["two_tower_plain"]
    out["logq_effect_test_random_recall@50"] = metrics.paired_bootstrap(np.array(a["_per_user_test_random"]), np.array(b["_per_user_test_random"]))
    # the index: recall against exact search on the learned item embeddings of the corrected model
    from tsr import index as ix

    retr = out["_retr_two_tower_logq"]
    emb = retr.item_embeddings()
    users = np.array(sorted(evaluate.relevant_sets(s.test_random)))[:500]
    q = retr.user_embeddings(users)
    out["index_on_real_pool"] = {"items": int(n_items), "rows": ix.recall_vs_exact(ix.HNSWIndex(emb), emb, q, 50, [50, 100, 200, 400])}
    for m in out["models"].values():
        for key in [k for k in m if k.startswith("_per_user")]:
            del m[key]
    for key in [k for k in out if k.startswith("_retr_")]:
        del out[key]
    return out


def _mean_pop_rank(lists: list[list[int]], pop: np.ndarray) -> float:
    """Average popularity rank (0 = most popular) of the first 10 recommended items: low means the model leans on popular items."""
    rank = np.empty(len(pop), dtype=np.int64)
    rank[np.argsort(-pop, kind="stable")] = np.arange(len(pop))
    return round(float(np.mean([rank[lst[:10]].mean() for lst in lists])), 1)


def index_benchmark(n: int, dim: int = 32, queries: int = 500, efs: tuple[int, ...] = (16, 32, 64, 128, 256), m: int = 16) -> dict[str, Any]:
    """HNSW on a synthetic catalogue of `n` clustered vectors: build time, recall against exact search and latency per `ef`."""
    from tsr import index as ix

    v = ix.synthetic_catalogue(n, dim, clusters=max(10, n // 5000), seed=1)
    rng = np.random.default_rng(2)
    q = v[rng.integers(0, n, queries)] + 0.1 * rng.normal(size=(queries, dim)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    t0 = time.time()
    idx = ix.HNSWIndex(v, m=m, ef_construction=200, threads=4)
    build = time.time() - t0
    t0 = time.time()
    ix.exact_search(v, q, 50)
    exact_ms = (time.time() - t0) / queries * 1000
    return {"items": n, "dim": dim, "synthetic": True, "build_seconds": round(build, 1), "exact_ms_per_query_batched": round(exact_ms, 3),
            "rows": ix.recall_vs_exact(idx, v, q, 50, list(efs))}  # fmt: skip
