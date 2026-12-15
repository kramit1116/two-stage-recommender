"""The baselines every neural model has to beat: popularity, item-item co-occurrence and implicit matrix factorisation.

All take the positive interactions of the training period (`is_click`, a valid play) and return scores for the whole catalogue.
They are tuned on the validation split with a small grid, the same kind of effort the neural models get (`tune`).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any, Protocol

import numpy as np
import pandas as pd
import scipy.sparse as sp

from tsr import evaluate


class Recommender(Protocol):
    def score(self, users: np.ndarray) -> np.ndarray: ...


def interactions(logs: pd.DataFrame, n_users: int, n_items: int, positive: str = "is_click") -> sp.csr_matrix:
    """Binary user-item matrix of positive events (a repeated play counts once)."""
    pos = logs[logs[positive] == 1]
    m = sp.coo_matrix((np.ones(len(pos)), (pos["user_id"].to_numpy(), pos["video_id"].to_numpy())), shape=(n_users, n_items)).tocsr()
    m.data[:] = 1.0
    return m


class Popularity:
    """Positives per item over the last `window_days` days of training (all of it when None), the same list for every user."""

    def __init__(self, window_days: int | None = None, positive: str = "is_click") -> None:
        self.window_days, self.positive = window_days, positive
        self.scores: np.ndarray = np.zeros(0)

    def fit(self, train: pd.DataFrame, n_users: int, n_items: int) -> Popularity:
        logs = train
        if self.window_days is not None:
            dates = sorted(train["date"].unique())
            logs = train[train["date"] >= dates[-min(self.window_days, len(dates))]]
        pos = logs[logs[self.positive] == 1]
        self.scores = np.bincount(pos["video_id"].to_numpy(), minlength=n_items).astype(float)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.tile(self.scores, (len(users), 1))


class ItemItem:
    """Cosine co-occurrence of items over users, shrunk by `shrink` so rare pairs do not look perfect.

    sim(i, j) = co(i, j) / (sqrt(n_i * n_j) + shrink). A user's score for item j is the sum of sim(i, j) over their items i.
    """

    def __init__(self, shrink: float = 10.0, topk: int | None = 200) -> None:
        self.shrink, self.topk = shrink, topk
        self.x: sp.csr_matrix | None = None
        self.sim: sp.csr_matrix | None = None

    def fit(self, train: pd.DataFrame, n_users: int, n_items: int) -> ItemItem:
        x = interactions(train, n_users, n_items)
        co = (x.T @ x).toarray()
        n = np.asarray(x.sum(axis=0)).ravel()
        sim = co / (np.sqrt(np.outer(n, n)) + self.shrink)
        np.fill_diagonal(sim, 0.0)
        if self.topk is not None and self.topk < n_items:  # keep each item's strongest neighbours: smaller, and less noisy
            cut = np.partition(sim, -self.topk, axis=1)[:, -self.topk][:, None]
            sim = np.where(sim >= cut, sim, 0.0)
        self.x, self.sim = x, sp.csr_matrix(sim)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        assert self.x is not None and self.sim is not None
        out: np.ndarray = (self.x[users] @ self.sim).toarray()
        return out


class ALS:
    """Implicit-feedback matrix factorisation by alternating least squares (Hu, Koren and Volinsky 2008).

    Confidence c = 1 + alpha * r for an observed interaction, preference p = 1; every unobserved cell has p = 0 and c = 1.
    Each step solves k x k systems per user (or item), using Y^T Y for the unobserved part.
    """

    def __init__(self, factors: int = 32, reg: float = 0.1, alpha: float = 20.0, iterations: int = 12, seed: int = 0) -> None:
        self.factors, self.reg, self.alpha, self.iterations, self.seed = factors, reg, alpha, iterations, seed
        self.user_f: np.ndarray = np.zeros(0)
        self.item_f: np.ndarray = np.zeros(0)

    @staticmethod
    def _solve(m: sp.csr_matrix, other: np.ndarray, reg: float, alpha: float) -> np.ndarray:
        k = other.shape[1]
        gram = other.T @ other + reg * np.eye(k)
        out = np.zeros((m.shape[0], k))
        for i in range(m.shape[0]):
            lo, hi = m.indptr[i], m.indptr[i + 1]
            if lo == hi:
                continue
            y = other[m.indices[lo:hi]]
            c = alpha * m.data[lo:hi]  # c - 1 for observed cells
            a = gram + (y.T * c) @ y
            b = ((1.0 + c)[:, None] * y).sum(axis=0)
            out[i] = np.linalg.solve(a, b)
        return out

    def fit(self, train: pd.DataFrame, n_users: int, n_items: int) -> ALS:
        x = interactions(train, n_users, n_items)
        rng = np.random.default_rng(self.seed)
        self.user_f = rng.normal(0, 0.1, (n_users, self.factors))
        self.item_f = rng.normal(0, 0.1, (n_items, self.factors))
        xt = x.T.tocsr()
        for _ in range(self.iterations):
            self.user_f = self._solve(x, self.item_f, self.reg, self.alpha)
            self.item_f = self._solve(xt, self.user_f, self.reg, self.alpha)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        out: np.ndarray = self.user_f[users] @ self.item_f.T
        return out


def tune(
    make: Callable[..., Any], grid: dict[str, list[Any]], train: pd.DataFrame, val: pd.DataFrame, n_users: int, n_items: int, k: int = 50
) -> tuple[dict[str, Any], float]:
    """Pick the setting with the best mean Recall@k on `val` (fitted on `train`). The test sets are never touched here."""
    best: tuple[dict[str, Any], float] = ({}, -1.0)
    keys = list(grid)
    for values in itertools.product(*(grid[key] for key in keys)):
        params = dict(zip(keys, values, strict=True))
        model = make(**params).fit(train, n_users, n_items)
        ev = evaluate.run(model.score, val, train, n_items, ks=(k,))
        score = float(ev.per_user[f"recall@{k}"].mean()) if len(ev.users) else 0.0
        if score > best[1]:
            best = (params, score)
    return best
