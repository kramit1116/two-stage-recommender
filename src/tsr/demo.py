"""Assemble the serving pipeline from trained models: two-tower user vectors and HNSW, item-item, popularity, LightGBM ranker."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tsr import baselines, data, encode, ranker, two_tower
from tsr.serve_core import IndexHolder, Recommender


class TowerUsers:
    """UserModel over a trained Retriever: the history comes from the request, so a fresh click changes the vector."""

    def __init__(self, retr: two_tower.Retriever, hist_len: int) -> None:
        self.retr, self.hist_len, self.pad = retr, hist_len, retr.n_items

    def user_vector(self, user_id: int, history: list[int]) -> np.ndarray | None:
        if not history or user_id >= len(self.retr.enc.user_x):
            return None
        row = np.full(self.hist_len, self.pad, dtype=np.int64)
        h = history[-self.hist_len :]
        row[self.hist_len - len(h) :] = h
        self.retr.histories[user_id] = row
        vec: np.ndarray = self.retr.user_embeddings(np.array([user_id]))[0].astype(np.float32)
        return vec


def build(t: data.Tables, s: data.Splits, epochs: int = 4, rounds: int = 80, serve_date: int | None = None) -> Recommender:
    n_users, n_items = int(t.users["user_id"].max()) + 1, int(t.videos["video_id"].max()) + 1
    full = pd.concat([s.train, s.val], ignore_index=True)
    cfg = two_tower.TowerConfig(epochs=epochs)
    enc = encode.encode(t.users, t.videos, n_users, n_items)
    retr, _ = two_tower.train(s.train, s.val, enc, n_users, n_items, cfg)
    retr.histories = two_tower.user_histories(full, n_users, n_items, cfg.hist_len)
    holder = IndexHolder(retr.item_embeddings(), ef=64)
    pop = baselines.Popularity(window_days=7).fit(full, n_users, n_items)
    ii = baselines.ItemItem(shrink=20.0).fit(full, n_users, n_items)
    assert ii.sim is not None
    sim = ii.sim.tocsr()

    def item_item(history: list[int], n: int) -> dict[int, float]:
        row = np.asarray(sim[history].sum(axis=0)).ravel()
        top = np.argpartition(-row, min(n, n_items - 1))[:n]
        return {int(i): float(row[i]) for i in top if row[i] > 0 and i not in history}

    standard = pd.concat([t.standard_early, t.standard_late], ignore_index=True)
    fb = ranker.FeatureBuilder(t, standard)
    r = ranker.Ranker(ranker.RankerConfig(rounds=rounds, min_data_in_leaf=20)).fit(fb.frame(s.train), s.train, fb.frame(s.val), s.val)
    date = serve_date or int(s.test_random["date"].min())

    def rank(user_id: int, items: np.ndarray, history: list[int], tab: int, hour: int) -> np.ndarray:
        if user_id >= n_users:  # a user the feature store has never seen: keep the candidate order (equal scores)
            return np.zeros(len(items))
        return r.score(fb.candidates(np.array([user_id]), items, date, tab=tab, hour=hour))

    histories = {int(u): [int(i) for i in row if i != n_items] for u, row in enumerate(retr.histories)}
    category = enc.category
    return Recommender(holder, TowerUsers(retr, cfg.hist_len), histories, np.asarray(pop.score(np.array([0]))[0]), item_item, rank, category)
