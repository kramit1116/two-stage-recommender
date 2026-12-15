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
    if n_users > 10_000:  # the real data: each ALS fit is minutes in plain numpy, so the grid is smaller (stated in the README, Limitations)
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


class AnnSource:
    """Candidate source from the two-tower: the `n` nearest items of the user vector in an HNSW index (what serving does).
    `score(users)` gives a (users, items) matrix with the similarity of those items and -inf elsewhere, so it can be used
    wherever a baseline's `score` is used. `n` is larger than the share kept later, so removing seen items leaves enough."""

    def __init__(self, retr: Any, n: int, ef: int = 200) -> None:
        from tsr import index as ix

        self.retr, self.n = retr, n
        self.items = retr.item_embeddings()
        self.index = ix.HNSWIndex(self.items, ef=max(ef, n))

    def score(self, users: np.ndarray) -> np.ndarray:
        ids, sims = self.index.search(self.retr.user_embeddings(users), self.n)
        out = np.full((len(users), len(self.items)), -np.inf)
        for r in range(len(users)):
            ok = ids[r] >= 0
            out[r, ids[r][ok]] = sims[r][ok]
        return out


def policy_picks(score: Any, users: np.ndarray, seen: dict[int, set[int]], k: int) -> np.ndarray:
    """The k items a policy would show each user: best scores first, with what the user already clicked removed.
    Every off-policy row (top 1 and top 10) uses this, so the systems are compared under the same rule."""
    picks = []
    for u in users:
        row = np.array(score(np.array([u]))[0], dtype=float, copy=True)
        row[list(seen.get(int(u), ()))] = -np.inf
        picks.append(evaluate.top_k(row[None], k)[0])
    return np.array(picks)


def run_ranking(
    t: data.Tables,
    s: data.Splits,
    ks: tuple[int, ...] = (10, 50, 200),
    n_eval_users: int = 3000,
    per_source: int = 100,
    rounds: int = 300,
    threads: int = 1,
    tower_epochs: int = 6,
) -> dict[str, Any]:
    """Ranker variants on logged impressions, then retrieval + ranking against the baselines on the random-exposure test.

    Impression metrics use every logged event of a test set (AUC of the click). The end-to-end part scores candidates
    (union of the two-tower via HNSW, ALS and popularity, top `per_source` each) for a sample of `n_eval_users` test users, as the cost of scoring
    every pair is large; the sample is the first users by id, stated in the output.
    """
    from tsr import encode, offpolicy, ranker, two_tower

    n_users, n_items = int(t.users["user_id"].max()) + 1, int(t.videos["video_id"].max()) + 1
    standard = pd.concat([t.standard_early, t.standard_late], ignore_index=True)  # the random log never feeds a feature
    fb = ranker.FeatureBuilder(t, standard)
    Xtr, Xva = fb.frame(s.train), fb.frame(s.val)
    tests = {"test_random": s.test_random, "test_standard": s.test_standard}
    Xte = {name: fb.frame(df) for name, df in tests.items()}
    out: dict[str, Any] = {"ks": list(ks), "variants": {}, "baselines_on_impressions": {}}
    for name, X in Xte.items():
        out["baselines_on_impressions"][name] = {
            "item_ctr_only": ranker.impression_metrics(X["i_ctr"].to_numpy(), tests[name]),
            "user_ctr_only": ranker.impression_metrics(X["u_ctr"].to_numpy(), tests[name]),
            "item_ctr_times_user_tag_share": ranker.impression_metrics((X["i_ctr"] * (X["u_tag_share"] + 0.05)).to_numpy(), tests[name]),
        }  # fmt: skip
    w = ranker.exposure_weights(s.train, n_items)
    rankers: dict[str, Any] = {}
    for objective in ("binary", "lambdarank"):
        for ipw in (False, True):
            key = f"{objective}{'_ipw' if ipw else ''}"
            t0 = time.time()
            cfg = ranker.RankerConfig(objective=objective, ipw=ipw, rounds=rounds, params={"num_threads": threads})
            r = ranker.Ranker(cfg).fit(Xtr, s.train, Xva, s.val, weights=w)
            rankers[key] = r
            out["variants"][key] = {
                "seconds": round(time.time() - t0, 1),
                "best_iteration": r.best_iteration,
                **{name: ranker.impression_metrics(r.score(X), tests[name]) for name, X in Xte.items()},
                "feature_importance_top10": dict(list(r.importance().items())[:10]),
            }
    from sklearn.metrics import roc_auc_score

    from tsr.neural_ranker import NeuralConfig, NeuralRanker

    t0 = time.time()
    nr = NeuralRanker(NeuralConfig()).fit(Xtr, s.train, Xva, s.val)
    rankers["neural_multitask"] = nr
    out["variants"]["neural_multitask"] = {
        "seconds": round(time.time() - t0, 1),
        "best_epoch": nr.best_epoch,
        "objectives": ["is_click", "long_view"],
        "position_tower": False,  # the logs have no slot; see results/position_sim.json for the tower on simulated slates
        **{name: ranker.impression_metrics(nr.score(X), tests[name]) for name, X in Xte.items()},
        **{f"{name}_long_view_auc": float(roc_auc_score(tests[name]["long_view"], nr.score(X, "long_view"))) for name, X in Xte.items()},
    }
    # end to end: candidates from the two-tower (through HNSW), ALS and popularity, re-ranked, scored like retrieval on the random-exposure test
    full = pd.concat([s.train, s.val], ignore_index=True)
    pop = baselines.Popularity(window_days=7).fit(full, n_users, n_items)
    als = baselines.ALS(factors=32, reg=1.0, alpha=10.0, iterations=8).fit(full, n_users, n_items)
    users = np.array(sorted(evaluate.relevant_sets(s.test_random)))[:n_eval_users]
    test = s.test_random[s.test_random["user_id"].isin(users)]
    seen = evaluate.seen_sets(full)
    tower_cfg = two_tower.TowerConfig(epochs=tower_epochs)
    enc = encode.encode(t.users, t.videos, n_users, n_items)
    t0 = time.time()
    retr, _ = two_tower.train(s.train, s.val, enc, n_users, n_items, tower_cfg)
    retr.histories = two_tower.user_histories(full, n_users, n_items, tower_cfg.hist_len)
    ann = AnnSource(retr, 2 * per_source)
    tower_seconds = round(time.time() - t0, 1)
    sources = {"two_tower_ann": ann, "als": als, "popularity": pop}
    cands = ranker.union_candidates(list(sources.values()), users, n_items, per_source, seen)
    date = int(s.test_random["date"].min())
    rel = evaluate.relevant_sets(test)
    # share of each user's clicked test items that the candidate set contains: the ceiling for any re-ranker
    cand_recall = float(np.mean([len(set(cands[int(u)].tolist()) & rel[int(u)]) / len(rel[int(u)]) for u in users if int(u) in rel]))
    by_source = {
        name: round(float(np.mean([
            len(set(c[int(u)].tolist()) & rel[int(u)]) / len(rel[int(u)]) for u in users if int(u) in rel
        ])), 4)
        for name, c in ((n, ranker.union_candidates([src], users, n_items, per_source, seen)) for n, src in sources.items())
    }  # fmt: skip
    e2e: dict[str, Any] = {
        "users": int(len(users)), "per_source": per_source, "feature_date": date, "candidate_recall": round(cand_recall, 4),
        "candidate_sources": list(sources), "candidate_recall_by_source": by_source, "two_tower_epochs": tower_epochs,
        "two_tower_seconds": tower_seconds, "serving_context": {"tab": 0, "hour": 12},
    }  # fmt: skip
    paired: dict[str, np.ndarray] = {}
    systems: dict[str, Any] = {"popularity": pop.score, "als": als.score, "two_tower_ann": ann.score}
    for key, r in rankers.items():
        mat = ranker.rerank_scores(fb, r, cands, users, n_items, date)
        lookup = {int(u): i for i, u in enumerate(users)}
        systems[f"rank_{key}"] = (lambda us, mat=mat, lookup=lookup: mat[[lookup[int(u)] for u in us]])
    for name, fn in systems.items():
        ev = evaluate.run(fn, test, full, n_items, ks=ks)
        e2e[name] = evaluate.summarise(ev)
        paired[name] = ev.per_user["recall@50"]
    e2e["paired_vs_als_recall@50"] = {n: metrics.paired_bootstrap(v, paired["als"]) for n, v in paired.items() if n != "als"}
    out["end_to_end_test_random"] = e2e
    # off-policy: what each system would earn if it showed its first choice, from the random-exposure log
    pool = int(s.test_random["video_id"].nunique())
    policies: dict[str, Any] = {}
    for name, fn in systems.items():
        def top1(us: np.ndarray, fn: Any = fn) -> np.ndarray:
            return policy_picks(fn, us, seen, 1)[:, 0]

        def top10(us: np.ndarray, fn: Any = fn) -> np.ndarray:
            return policy_picks(fn, us, seen, 10)

        policies[name] = {
            "top1": offpolicy.estimate(test, top1, pool),
            "top10_slate_click": offpolicy.slate_value(test, top10),
            "top10_slate_long_view": offpolicy.slate_value(test, top10, reward="long_view"),
        }
    out["off_policy_test_random"] = {"pool_size": pool, "users": int(len(users)), "policies": policies,
                                     "log_vs_random": offpolicy.policy_gap_naive_vs_random(full, s.test_random)}  # fmt: skip
    return out


def position_experiment(seeds: tuple[int, ...] = (0, 1, 2), eta: float = 1.0, n_train: int = 6000) -> dict[str, Any]:
    """Simulated slates with a known examination curve: does the position tower recover it, and does it rank relevance better?

    Evaluation uses slates with shuffled slots (no confounding): AUC of the model score for "this shown item is in the more
    relevant half", with and without the tower. Synthetic data; the curve is ours, so the recovery is a check of the method.
    """
    from sklearn.metrics import roc_auc_score

    from tsr import position
    from tsr.neural_ranker import NeuralConfig, NeuralRanker

    runs = []
    for seed in seeds:
        cfg = position.PositionSim(eta=eta, seed=seed)
        X, ev, _ = position.simulate(cfg, n_train)
        Xv, evv, _ = position.simulate(cfg, n_train // 4)
        Xt, _, p_rel = position.simulate(cfg, 3000, random_slots=True)
        truth = (p_rel > np.median(p_rel)).astype(int)
        nc = NeuralConfig(epochs=40, hidden=32, lr=5e-3, seed=seed)
        with_tower = NeuralRanker(nc).fit(X, ev, Xv, evv)
        without = NeuralRanker(nc).fit(X, ev.drop(columns="position"), Xv, evv.drop(columns="position"))
        curve = with_tower.exam_curve()
        assert curve is not None
        true = position.true_exam(cfg.slate, eta)
        runs.append({
            "seed": seed,
            "true_curve": [round(float(x), 3) for x in true],
            "recovered_curve": [round(float(x), 3) for x in curve[: cfg.slate]],
            "max_abs_curve_error": round(float(np.abs(curve[: cfg.slate] - true).max()), 3),
            "auc_relevance_with_tower": round(float(roc_auc_score(truth, with_tower.score(Xt))), 4),
            "auc_relevance_without_tower": round(float(roc_auc_score(truth, without.score(Xt))), 4),
        })  # fmt: skip
    return {"synthetic": True, "eta": eta, "train_requests": n_train, "slate": 10, "runs": runs}
