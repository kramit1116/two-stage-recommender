"""Ranking metrics and bootstrap intervals. Everything is per user; the unit of resampling is the user."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def recall_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    """Share of the relevant items found in the first k. 0 when there is nothing relevant (callers drop such users)."""
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def ndcg_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    """Binary-gain nDCG: gain 1 for a relevant item, discount 1 / log2(rank + 1), ideal list puts all relevant first."""
    if not relevant:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, item in enumerate(ranked[:k]) if item in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / ideal


def hit_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    return 1.0 if relevant.intersection(ranked[:k]) else 0.0


def bootstrap_ci(values: np.ndarray, n: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict[str, float]:
    """Mean with a percentile interval from resampling the users."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), (n, len(values)))
    means = values[idx].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "lo": float(np.quantile(means, alpha / 2)),
        "hi": float(np.quantile(means, 1 - alpha / 2)),
        "n": int(len(values)),
    }


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> dict[str, float]:
    """Mean of a - b over the same users with an interval; the interval excluding 0 is the evidence of a difference."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or len(a) == 0:
        raise ValueError("paired bootstrap needs two non-empty arrays of the same length")
    out = bootstrap_ci(a - b, n, seed)
    out["significant"] = float(out["lo"] > 0 or out["hi"] < 0)
    return out


def coverage(lists: Sequence[Sequence[int]], n_items: int) -> float:
    """Share of the catalogue that appears in at least one user's list."""
    seen: set[int] = set()
    for lst in lists:
        seen.update(lst)
    return len(seen) / n_items


def intra_list_diversity(lists: Sequence[Sequence[int]], category: np.ndarray) -> float:
    """Mean over lists of the share of item pairs in different categories (1 = all different, 0 = all the same)."""
    vals = []
    for lst in lists:
        if len(lst) < 2:
            continue
        c = category[list(lst)]
        _, counts = np.unique(c, return_counts=True)
        same = float((counts * (counts - 1)).sum())
        vals.append(1.0 - same / (len(lst) * (len(lst) - 1)))
    return float(np.mean(vals)) if vals else float("nan")


def novelty(lists: Sequence[Sequence[int]], popularity: np.ndarray) -> float:
    """Mean self-information -log2(p) of the recommended items, p being the share of interactions the item had."""
    p = np.clip(popularity / popularity.sum(), 1e-12, 1.0)
    vals = [float(-np.log2(p[list(lst)]).mean()) for lst in lists if len(lst)]
    return float(np.mean(vals)) if vals else float("nan")
