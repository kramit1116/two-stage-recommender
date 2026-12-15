"""Evaluate a recommender that scores the whole catalogue for a set of users, on a test log.

A user's relevant items are the videos with a positive outcome (default: a valid play, `is_click`) in the test log. Items the
user already played in training are removed from the ranking (`exclude_seen`), as a platform would not offer them again here.
Intervals come from resampling users. Slices: users new or heavy in training, and recall restricted to relevant items that
had no training interactions (new items) or that are in the tail of popularity.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from tsr import metrics

ScoreFn = Callable[[np.ndarray], np.ndarray]  # user ids -> (len(users), n_items) scores, higher is better


@dataclass
class Evaluation:
    per_user: dict[str, np.ndarray]  # metric name -> value per evaluated user, aligned with `users`
    users: np.ndarray
    lists: list[list[int]]  # top max(K) items per user


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores per row, best first."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def relevant_sets(test: pd.DataFrame, positive: str = "is_click") -> dict[int, set[int]]:
    pos = test[test[positive] == 1]
    out: dict[int, set[int]] = {}
    for u, v in zip(pos["user_id"].to_numpy(), pos["video_id"].to_numpy(), strict=True):
        out.setdefault(int(u), set()).add(int(v))
    return out


def seen_sets(train: pd.DataFrame, positive: str = "is_click") -> dict[int, set[int]]:
    return relevant_sets(train, positive)


def run(
    score: ScoreFn,
    test: pd.DataFrame,
    train: pd.DataFrame,
    n_items: int,
    ks: tuple[int, ...] = (10, 50, 200),
    exclude_seen: bool = True,
    batch: int = 512,
    item_pool: np.ndarray | None = None,
) -> Evaluation:
    """Per-user Recall@K and nDCG@K. `item_pool` limits the catalogue that may be recommended (default: all items)."""
    rel = relevant_sets(test)
    seen = seen_sets(train) if exclude_seen else {}
    users = np.array(sorted(rel))
    kmax = max(ks)
    mask = np.zeros(n_items, dtype=bool)
    mask[item_pool if item_pool is not None else np.arange(n_items)] = True
    per: dict[str, list[float]] = {f"{m}@{k}": [] for m in ("recall", "ndcg") for k in ks}
    lists: list[list[int]] = []
    for start in range(0, len(users), batch):
        us = users[start : start + batch]
        s = np.array(score(us), dtype=np.float64, copy=True)
        s[:, ~mask] = -np.inf
        for row, u in enumerate(us):
            for item in seen.get(int(u), ()):
                s[row, item] = -np.inf
        top = top_k(s, kmax)
        for row, u in enumerate(us):
            ranked = top[row].tolist()
            lists.append(ranked)
            r = rel[int(u)]
            for k in ks:
                per[f"recall@{k}"].append(metrics.recall_at_k(ranked, r, k))
                per[f"ndcg@{k}"].append(metrics.ndcg_at_k(ranked, r, k))
    return Evaluation({k: np.array(v) for k, v in per.items()}, users, lists)


def summarise(ev: Evaluation) -> dict[str, dict[str, float]]:
    return {name: metrics.bootstrap_ci(vals) for name, vals in ev.per_user.items()}


def slices(
    ev: Evaluation, train: pd.DataFrame, test: pd.DataFrame, n_items: int, k: int = 50, new_user_max: int = 2
) -> dict[str, Any]:
    """Recall@k for user slices (new, regular, heavy in training) and for relevant items that are new or in the popularity tail."""
    counts = train.groupby("user_id").size()
    n_train = counts.reindex(ev.users).fillna(0).to_numpy()
    out: dict[str, Any] = {}
    groups = {
        "new_users": n_train <= new_user_max,
        "heavy_users": n_train >= np.quantile(n_train, 0.75) if len(n_train) else n_train > 0,
    }
    groups["regular_users"] = ~groups["new_users"] & ~groups["heavy_users"]
    key = f"recall@{k}"
    for name, sel in groups.items():
        out[name] = metrics.bootstrap_ci(ev.per_user[key][sel]) if sel.any() else {"n": 0}
    item_train = np.bincount(train["video_id"].to_numpy(), minlength=n_items)
    new_items = item_train == 0
    tail = item_train <= np.quantile(item_train[item_train > 0], 0.5) if (item_train > 0).any() else new_items
    rel = relevant_sets(test)
    for name, item_mask in (("new_items", new_items), ("tail_items", tail & ~new_items), ("head_items", ~tail & ~new_items)):
        vals = []
        for u, lst in zip(ev.users, ev.lists, strict=True):
            r = {i for i in rel[int(u)] if item_mask[i]}
            if r:
                vals.append(metrics.recall_at_k(lst, r, k))
        out[name] = metrics.bootstrap_ci(np.array(vals)) if vals else {"n": 0}
    return out
