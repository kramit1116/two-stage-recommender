"""Offline estimates of how a policy would do online, from random-exposure logs.

In the random-exposure log every shown video was drawn uniformly from a pool, so the logging propensity of an event is
1 / pool_size and does not depend on the user. That is what makes these estimates unbiased for the *first* video a
policy would show. Assumptions, all stated in the README: uniform propensity inside the pool, one video per event, no
interference between users, behaviour that does not drift over the test period, and that the policy's choice for a
user is made before seeing the logged action.

Estimators (reward r, logging propensity p, policy action a*(x)):
- replay:  mean of r over the events where the shown video equals the policy's choice (equals SNIPS here, because p is
           constant); its sample size is the number of matches, which is small for a deterministic policy.
- IPS:     mean of 1[shown == a*] * r / p. Unbiased, high variance.
- SNIPS:   sum(1[shown == a*] * r / p) / sum(1[shown == a*] / p). A little biased, much lower variance.
- slate:   for a list of K videos, the mean of r over events whose shown video is in the list. That is the value of
           "show one video drawn uniformly from the list", an honest proxy for list quality; it is not the value of
           showing the list.
Intervals come from resampling users (events of one user are not independent).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd


def _cluster_bootstrap(
    users: np.ndarray, num: np.ndarray, den: np.ndarray, n: int = 1000, seed: int = 0, alpha: float = 0.05
) -> dict[str, float]:
    """Ratio estimate sum(num) / sum(den) with a percentile interval from resampling users."""
    uniq, inv = np.unique(users, return_inverse=True)
    sn = np.bincount(inv, weights=num, minlength=len(uniq))
    sd = np.bincount(inv, weights=den, minlength=len(uniq))
    total = float(sd.sum())
    est = float(sn.sum() / total) if total > 0 else float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), (n, len(uniq)))
    d = sd[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = sn[idx].sum(axis=1) / d
    r = r[np.isfinite(r)]
    lo, hi = (float(np.quantile(r, alpha / 2)), float(np.quantile(r, 1 - alpha / 2))) if len(r) else (float("nan"),) * 2
    return {"estimate": est, "lo": lo, "hi": hi, "matches": float(den.sum() if den.max(initial=0) <= 1 else np.count_nonzero(den))}


def estimate(
    log: pd.DataFrame,
    choice: Callable[[np.ndarray], np.ndarray],
    pool_size: int,
    reward: str = "is_click",
    n_boot: int = 1000,
) -> dict[str, dict[str, float]]:
    """Replay, IPS and SNIPS for a deterministic policy. `choice(users)` returns one item id per user."""
    users = log["user_id"].to_numpy()
    shown = log["video_id"].to_numpy()
    r = log[reward].to_numpy().astype(float)
    uniq = np.unique(users)
    pick = dict(zip(uniq.tolist(), choice(uniq).tolist(), strict=True))
    match = (np.array([pick[int(u)] for u in users]) == shown).astype(float)
    p = 1.0 / pool_size
    out: dict[str, dict[str, float]] = {}
    out["replay"] = _cluster_bootstrap(users, match * r, match, n_boot)
    out["snips"] = _cluster_bootstrap(users, match * r / p, match / p, n_boot)
    # IPS divides by the number of events, not by the number of matches
    ones = np.ones(len(r))
    ips = _cluster_bootstrap(users, match * r / p, ones, n_boot)
    ips["matches"] = float(match.sum())
    out["ips"] = ips
    return out


def slate_value(
    log: pd.DataFrame, lists: Callable[[np.ndarray], np.ndarray], reward: str = "is_click", n_boot: int = 1000
) -> dict[str, float]:
    """Mean reward of events whose shown video is among the policy's K videos for that user."""
    users = log["user_id"].to_numpy()
    shown = log["video_id"].to_numpy()
    r = log[reward].to_numpy().astype(float)
    uniq = np.unique(users)
    sets = {int(u): set(map(int, row)) for u, row in zip(uniq, lists(uniq), strict=True)}
    hit = np.array([int(v) in sets[int(u)] for u, v in zip(users, shown, strict=True)], dtype=float)
    return _cluster_bootstrap(users, hit * r, hit, n_boot)


def policy_gap_naive_vs_random(policy_log: pd.DataFrame, random_log: pd.DataFrame, reward: str = "is_click") -> dict[str, Any]:
    """The reason random exposure matters: the click rate of the logging policy's own log vs the random log."""
    return {
        "policy_log_rate": float(policy_log[reward].mean()),
        "random_log_rate": float(random_log[reward].mean()),
        "ratio": float(policy_log[reward].mean() / max(random_log[reward].mean(), 1e-12)),
    }
