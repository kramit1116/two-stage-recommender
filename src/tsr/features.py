"""Point-in-time features: a feature of an event on date d is computed only from events on dates before d.

The granularity is the date, not the timestamp: the logs carry a day and a time, and a whole day of events is treated as
unknown when predicting that day. That is conservative (a little information from earlier the same day is not used) and
makes leakage easy to rule out with one assertion. Features come from the *standard* logs only: the random-exposure log is a
test set and never feeds a feature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COUNTS = ("imp", "click", "long", "like")
_COLUMN = {"imp": None, "click": "is_click", "long": "long_view", "like": "is_like"}


class AsOf:
    """Cumulative counts per user and per video for every date, so a lookup is an array index."""

    def __init__(self, logs: pd.DataFrame, n_users: int, n_items: int) -> None:
        self.dates = np.array(sorted(logs["date"].unique()))
        self._day = {int(d): i for i, d in enumerate(self.dates)}
        nd = len(self.dates)
        di = logs["date"].map(self._day).to_numpy()
        ui, vi = logs["user_id"].to_numpy(), logs["video_id"].to_numpy()
        self.item = np.zeros((len(COUNTS), nd + 1, n_items), dtype=np.int32)  # [count][day index][item]; row k = before day k
        self.user = np.zeros((len(COUNTS), nd + 1, n_users), dtype=np.int32)
        for c, name in enumerate(COUNTS):
            col = _COLUMN[name]
            w = np.ones(len(logs), dtype=np.int32) if col is None else logs[col].to_numpy().astype(np.int32)
            per_item = np.zeros((nd, n_items), dtype=np.int32)
            per_user = np.zeros((nd, n_users), dtype=np.int32)
            np.add.at(per_item, (di, vi), w)
            np.add.at(per_user, (di, ui), w)
            self.item[c, 1:] = np.cumsum(per_item, axis=0)
            self.user[c, 1:] = np.cumsum(per_user, axis=0)

    def _before(self, date: int) -> int:
        """Index of the cumulative row that holds events strictly before `date`."""
        return int(np.searchsorted(self.dates, date, side="left"))

    def item_counts(self, date: int, items: np.ndarray) -> np.ndarray:
        """Shape (len(COUNTS), len(items)): counts of events on dates before `date`."""
        out: np.ndarray = self.item[:, self._before(date)][:, items]
        return out

    def user_counts(self, date: int, users: np.ndarray) -> np.ndarray:
        out: np.ndarray = self.user[:, self._before(date)][:, users]
        return out

    def frame(self, events: pd.DataFrame) -> pd.DataFrame:
        """Features for each event of `events`, computed from earlier dates only. Row order follows `events`."""
        out = {f"{kind}_{c}": np.zeros(len(events), dtype=np.int32) for kind in ("i", "u") for c in COUNTS}
        dates = events["date"].to_numpy()
        for date in np.unique(dates):
            idx = np.flatnonzero(dates == date)
            rows = events.iloc[idx]
            ic = self.item_counts(int(date), rows["video_id"].to_numpy())
            uc = self.user_counts(int(date), rows["user_id"].to_numpy())
            for k, c in enumerate(COUNTS):
                out[f"i_{c}"][idx] = ic[k]
                out[f"u_{c}"][idx] = uc[k]
        df = pd.DataFrame(out, index=events.index)
        df["i_ctr"] = (df["i_click"] + 1.0) / (df["i_imp"] + 20.0)  # shrunk towards a small prior so unseen items are not 0 or 1
        df["u_ctr"] = (df["u_click"] + 1.0) / (df["u_imp"] + 20.0)
        return df


def recent_history(logs: pd.DataFrame, users: np.ndarray, before_ms: int, n: int = 20, positive: str = "is_click") -> dict[int, list[int]]:
    """For each user the last `n` positively-interacted video ids with `time_ms < before_ms`, oldest first."""
    sel = logs[(logs["time_ms"] < before_ms) & (logs[positive] == 1) & logs["user_id"].isin(users)]
    sel = sel.sort_values("time_ms", kind="stable")
    out: dict[int, list[int]] = {}
    for u, v in zip(sel["user_id"].to_numpy(), sel["video_id"].to_numpy(), strict=True):
        out.setdefault(int(u), []).append(int(v))
    return {u: v[-n:] for u, v in out.items()}
