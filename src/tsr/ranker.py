"""Ranking stage: LightGBM on logged impressions with point-in-time features.

The ranker answers "how likely is this user to click this video, here and now", trained on what the logging policy
showed. Every feature of an event on date d is computed from dates before d (`tsr.features.AsOf` for the counts,
`UserTagAsOf` for the user's earlier clicks on the video's category). No retrieval score is used as a feature: a
retrieval model fitted on the training period has already seen the training clicks, so its score on a training row would
leak the label. At serving time the candidate generator only decides *which* items the ranker scores.

Two training signals are compared (binary cross entropy and LambdaRank over each user-day), with and without inverse
exposure weights (`exposure_weights`): the policy showed popular items far more often, and the weights say how much.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from tsr import data, evaluate
from tsr.features import AsOf

USER_CAT = [
    "user_active_degree", "is_live_streamer", "is_video_author", "follow_user_num_range",
    "fans_user_num_range", "friend_user_num_range", "register_days_range",
]  # fmt: skip
CATEGORICAL = ["video_type", "music_type", "tag", "tab", *USER_CAT]


def _day_number(yyyymmdd: np.ndarray) -> np.ndarray:
    d = pd.to_datetime(pd.Series(yyyymmdd).astype(str), format="%Y%m%d", errors="coerce")
    return ((d - pd.Timestamp("2000-01-01")).dt.days).to_numpy(dtype=np.float64)


class UserTagAsOf:
    """Cumulative clicks per (user, category) before each date: how much this user already likes this kind of video."""

    def __init__(self, logs: pd.DataFrame, tag_of_video: np.ndarray, n_users: int) -> None:
        self.n_tags = int(tag_of_video.max()) + 2  # index 0 is "unknown" (tag -1 maps to it)
        self.dates = np.array(sorted(logs["date"].unique()))
        nd = len(self.dates)
        day = {int(d): i for i, d in enumerate(self.dates)}
        clicks = logs[logs["is_click"] == 1]
        di = clicks["date"].map(day).to_numpy()
        ui = clicks["user_id"].to_numpy()
        ti = tag_of_video[clicks["video_id"].to_numpy()] + 1
        per_day = np.zeros((nd, n_users, self.n_tags), dtype=np.int16)
        np.add.at(per_day, (di, ui, ti), 1)
        self.cum = np.zeros((nd + 1, n_users, self.n_tags), dtype=np.int16)
        self.cum[1:] = np.cumsum(per_day, axis=0, dtype=np.int16)
        self.tag_of_video = tag_of_video

    def before(self, date: int) -> int:
        return int(np.searchsorted(self.dates, date, side="left"))

    def lookup(self, date: int, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        row = self.cum[self.before(date)]
        out: np.ndarray = row[users, self.tag_of_video[items] + 1].astype(np.float32)
        return out


class FeatureBuilder:
    """Builds the feature frame for (user, video, date, tab, hour) rows. Only standard logs feed any count."""

    def __init__(self, tables: data.Tables, standard_logs: pd.DataFrame) -> None:
        n_users, n_items = len(tables.users), len(tables.videos)
        self.asof = AsOf(standard_logs, n_users, n_items)
        videos = tables.videos.sort_values("video_id").reset_index(drop=True)
        self.tag = data.first_tag(videos["tag"]).to_numpy()
        self.utag = UserTagAsOf(standard_logs, self.tag, n_users)
        self.video_static = pd.DataFrame(
            {
                "video_type": pd.to_numeric(videos["video_type"], errors="coerce").fillna(-1).astype(int),
                "music_type": pd.to_numeric(videos["music_type"], errors="coerce").fillna(-1).astype(int),
                "tag": self.tag,
                "log_duration": np.log1p(pd.to_numeric(videos["video_duration"], errors="coerce").fillna(0)),
            }
        )
        self.upload_day = _day_number(videos["upload_dt"].to_numpy())
        users = tables.users.sort_values("user_id").reset_index(drop=True)
        self.user_static = users[USER_CAT].apply(pd.to_numeric, errors="coerce").fillna(-1).astype(int)

    def frame(self, events: pd.DataFrame) -> pd.DataFrame:
        """Features for each row of `events` (columns user_id, video_id, date, tab, hourmin), same order."""
        counts = self.asof.frame(events)
        u, v = events["user_id"].to_numpy(), events["video_id"].to_numpy()
        out = pd.concat([counts.reset_index(drop=True), self.video_static.iloc[v].reset_index(drop=True)], axis=1)
        out = pd.concat([out, self.user_static.iloc[u].reset_index(drop=True)], axis=1)
        dates = events["date"].to_numpy()
        ut = np.zeros(len(events), dtype=np.float32)
        for d in np.unique(dates):
            idx = np.flatnonzero(dates == d)
            ut[idx] = self.utag.lookup(int(d), u[idx], v[idx])
        out["u_tag_clicks"] = ut
        out["u_tag_share"] = ut / (out["u_click"].to_numpy() + 1.0)
        out["video_age_days"] = _day_number(dates) - self.upload_day[v]
        out["tab"] = events["tab"].to_numpy()
        out["hour"] = (events["hourmin"].to_numpy() // 100).astype(int) if "hourmin" in events else 0
        res: pd.DataFrame = out.reset_index(drop=True)
        return res

    def candidates(self, users: np.ndarray, items: np.ndarray, date: int, tab: int = 0, hour: int = 12) -> pd.DataFrame:
        """Rows for every (user, item) pair of a candidate grid, user-major."""
        grid = pd.DataFrame(
            {
                "user_id": np.repeat(users, len(items)),
                "video_id": np.tile(items, len(users)),
                "date": date,
                "tab": tab,
                "hourmin": hour * 100,
            }
        )
        return self.frame(grid)


def exposure_weights(train: pd.DataFrame, n_items: int, clip: float = 10.0) -> np.ndarray:
    """Inverse of the item's share of impressions, scaled to mean 1 and clipped, so the policy's favourites count less.

    The share is the empirical exposure of the item under the logging policy, a stand-in for the propensity (the real
    propensity depends on the user and the moment too, which the logs do not give).
    """
    share = np.bincount(train["video_id"].to_numpy(), minlength=n_items).astype(np.float64) + 1.0
    share /= share.sum()
    w = 1.0 / share[train["video_id"].to_numpy()]
    w /= w.mean()
    out: np.ndarray = np.minimum(w, clip)
    return out


@dataclass
class RankerConfig:
    objective: str = "binary"  # or "lambdarank"
    ipw: bool = False
    rounds: int = 400
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_data_in_leaf: int = 50
    seed: int = 0
    params: dict[str, Any] = field(default_factory=dict)


class Ranker:
    def __init__(self, cfg: RankerConfig | None = None) -> None:
        self.cfg = cfg or RankerConfig()
        self.model: lgb.Booster | None = None
        self.columns: list[str] = []
        self.best_iteration = 0

    def _dataset(self, X: pd.DataFrame, events: pd.DataFrame, weights: np.ndarray | None) -> lgb.Dataset:
        y = events["is_click"].to_numpy()
        if self.cfg.objective == "lambdarank":
            # rows must be contiguous per group: one group per user and day
            order = np.lexsort((events["user_id"].to_numpy(), events["date"].to_numpy()))
            X, y = X.iloc[order], y[order]
            keys = pd.MultiIndex.from_arrays([events["date"].to_numpy()[order], events["user_id"].to_numpy()[order]])
            group = pd.Series(1, index=keys).groupby(level=[0, 1], sort=False).sum().to_numpy()
            w = None if weights is None else weights[order]
            return lgb.Dataset(X, y, group=group, weight=w, categorical_feature=CATEGORICAL, free_raw_data=False)
        return lgb.Dataset(X, y, weight=weights, categorical_feature=CATEGORICAL, free_raw_data=False)

    def fit(
        self,
        X: pd.DataFrame,
        events: pd.DataFrame,
        X_val: pd.DataFrame,
        events_val: pd.DataFrame,
        weights: np.ndarray | None = None,
    ) -> Ranker:
        c = self.cfg
        self.columns = list(X.columns)
        params: dict[str, Any] = {
            "objective": c.objective, "learning_rate": c.learning_rate, "num_leaves": c.num_leaves,
            "min_data_in_leaf": c.min_data_in_leaf, "seed": c.seed, "verbose": -1, "num_threads": 1,
            "feature_fraction": 0.9, "bagging_fraction": 0.9, "bagging_freq": 1, **c.params,
        }  # fmt: skip
        if c.objective == "lambdarank":
            params.update(metric="ndcg", eval_at=[10], lambdarank_truncation_level=20)
        else:
            params.update(metric="binary_logloss")
        train = self._dataset(X, events, weights if c.ipw else None)
        val = self._dataset(X_val, events_val, None)
        self.model = lgb.train(
            params, train, c.rounds, valid_sets=[val], callbacks=[lgb.early_stopping(30, verbose=False)]
        )
        self.best_iteration = int(self.model.best_iteration or c.rounds)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model is not None, "fit first"
        out: np.ndarray = np.asarray(self.model.predict(X[self.columns], num_iteration=self.best_iteration))
        return out

    def importance(self) -> dict[str, float]:
        assert self.model is not None
        gain = self.model.feature_importance("gain")
        total = float(gain.sum()) or 1.0
        return {c: round(float(g) / total, 4) for c, g in sorted(zip(self.columns, gain, strict=True), key=lambda x: -x[1])}


def impression_metrics(scores: np.ndarray, events: pd.DataFrame) -> dict[str, float]:
    """AUC and the mean per-user AUC on logged impressions (labels are clicks). Scores of any scale."""
    from sklearn.metrics import roc_auc_score

    y = events["is_click"].to_numpy()
    out = {"auc": float(roc_auc_score(y, scores)), "n": float(len(y))}
    df = pd.DataFrame({"u": events["user_id"].to_numpy(), "y": y, "s": scores})
    aucs = []
    for _, g in df.groupby("u"):
        if 0 < g["y"].sum() < len(g):
            aucs.append(roc_auc_score(g["y"], g["s"]))
    out["user_auc"] = float(np.mean(aucs)) if aucs else float("nan")
    out["users_scored"] = float(len(aucs))
    return out


def rerank_scores(
    fb: FeatureBuilder,
    ranker: Ranker,
    candidates: dict[int, np.ndarray],
    users: np.ndarray,
    n_items: int,
    date: int,
) -> np.ndarray:
    """(len(users), n_items) score matrix: the ranker's score on each user's candidates, -inf elsewhere."""
    out = np.full((len(users), n_items), -np.inf)
    rows = []
    for k, u in enumerate(users):
        c = candidates.get(int(u))
        if c is None or len(c) == 0:
            continue
        rows.append(pd.DataFrame({"user_id": u, "video_id": c, "k": k}))
    if not rows:
        return out
    pairs = pd.concat(rows, ignore_index=True)
    pairs["date"], pairs["tab"], pairs["hourmin"] = date, 0, 1200
    s = ranker.score(fb.frame(pairs))
    out[pairs["k"].to_numpy(), pairs["video_id"].to_numpy()] = s
    return out


def union_candidates(
    sources: list[Any], users: np.ndarray, n_items: int, per_source: int, seen: dict[int, set[int]]
) -> dict[int, np.ndarray]:
    """Union of each source's top `per_source` items per user (seen items removed). A source has score(users)."""
    out: dict[int, set[int]] = {int(u): set() for u in users}
    for src in sources:
        s = np.array(src.score(users), dtype=np.float64, copy=True)
        for row, u in enumerate(users):
            for item in seen.get(int(u), ()):
                s[row, item] = -np.inf
        top = evaluate.top_k(s, per_source)
        for row, u in enumerate(users):
            out[int(u)].update(int(i) for i in top[row] if np.isfinite(s[row, i]))
    return {u: np.array(sorted(v), dtype=np.int64) for u, v in out.items()}
