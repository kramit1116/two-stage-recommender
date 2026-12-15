"""The serving pipeline without the web layer: stages with budgets, fallbacks, caches, cold start and a swappable index.

Stages of one request: cache, candidates (ANN on the user vector, item-item from recent history, popularity), features
and ranking, a light diversity re-rank. Each stage has a budget in milliseconds. Budgets are checked between the steps of a
stage (cooperatively): a stage that has used its budget stops taking new steps and the response says so. If ranking cannot
finish in time the response keeps the candidate order (best source score first) and is marked `degraded`.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from tsr.index import HNSWIndex, recall_vs_exact


class UserModel(Protocol):
    def user_vector(self, user_id: int, history: list[int]) -> np.ndarray | None:
        """None for a user the model cannot embed (cold start)."""


class Scorer(Protocol):
    def __call__(self, user_id: int, items: np.ndarray, history: list[int], tab: int, hour: int) -> np.ndarray: ...


@dataclass
class Budgets:
    cache: float = 2.0
    candidates: float = 10.0
    features: float = 5.0
    ranking: float = 20.0
    rerank: float = 2.0
    total: float = 50.0


class TTLCache:
    """Small LRU with a time to live; keys that depend on the user's history are invalidated by `drop_user`."""

    def __init__(self, size: int = 5000, ttl: float = 30.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.size, self.ttl, self.clock = size, ttl, clock
        self._d: OrderedDict[Any, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Any) -> Any | None:
        with self._lock:
            hit = self._d.get(key)
            if hit is None or self.clock() - hit[0] > self.ttl:
                self._d.pop(key, None)
                return None
            self._d.move_to_end(key)
            return hit[1]

    def put(self, key: Any, value: Any) -> None:
        with self._lock:
            self._d[key] = (self.clock(), value)
            self._d.move_to_end(key)
            while len(self._d) > self.size:
                self._d.popitem(last=False)

    def drop_user(self, user_id: int) -> None:
        with self._lock:
            for k in [k for k in self._d if isinstance(k, tuple) and k[0] == user_id]:
                del self._d[k]


class IndexHolder:
    """The index in use. A new one is checked before it replaces the old by assigning one reference."""

    def __init__(self, vectors: np.ndarray, **kw: Any) -> None:
        self.kw = kw
        self._vectors = vectors
        self._index = HNSWIndex(vectors, **kw)
        self.version = 1
        self._lock = threading.Lock()

    def current(self) -> tuple[HNSWIndex, np.ndarray, int]:
        with self._lock:
            return self._index, self._vectors, self.version

    def swap(self, vectors: np.ndarray, min_recall: float = 0.9, probe: int = 50, min_overlap: float = 0.2) -> dict[str, Any]:
        """Build in the background (here: in the caller's thread), check the new index, then replace.

        Checks: same dimension, not fewer items (histories keep old ids), ANN recall against exact search on the *new* vectors (catches a broken
        graph), and neighbourhood overlap with the *old* index (catches broken vectors, which exact search cannot see: an
        index of noise is a perfect index of noise). Overlap is the mean share of an item's 10 nearest neighbours that the
        old and the new index agree on, for probe items present in both. A retrained model moves vectors, so the default
        threshold is loose (0.2); noise gives about 0.01.
        """
        old_n = self._vectors.shape[0]
        if vectors.shape[1] != self._vectors.shape[1]:
            raise ValueError("embedding dimension changed")
        if vectors.shape[0] < old_n:
            raise ValueError(f"new index has {vectors.shape[0]} items, the old one {old_n}: refusing")
        new = HNSWIndex(vectors, **self.kw)
        rng = np.random.default_rng(0)
        q = vectors[rng.integers(0, len(vectors), min(probe, len(vectors)))]
        rec = recall_vs_exact(new, vectors, q, min(10, len(vectors)), [64])[0]["recall_vs_exact"]
        if rec < min_recall:
            raise ValueError(f"probe recall {rec:.3f} is below {min_recall}")
        overlap = self._overlap(new, vectors, probe)
        if overlap < min_overlap:
            raise ValueError(f"neighbourhood overlap with the old index {overlap:.3f} is below {min_overlap}: the new vectors look unrelated")
        with self._lock:
            self._index, self._vectors, self.version = new, vectors, self.version + 1
        return {"version": self.version, "items": int(vectors.shape[0]), "probe_recall": float(rec), "overlap_with_old": float(overlap)}

    def _overlap(self, new: HNSWIndex, vectors: np.ndarray, probe: int, k: int = 10) -> float:
        n = min(len(vectors), self._vectors.shape[0])
        ids = np.random.default_rng(1).choice(n, size=min(probe, n), replace=False)
        old_ids, _ = self._index.search(self._vectors[ids], k + 1)
        new_ids, _ = new.search(vectors[ids], k + 1)
        shares = [len((set(o.tolist()) - {int(i)}) & (set(m.tolist()) - {int(i)})) / k for i, o, m in zip(ids, old_ids, new_ids, strict=True)]
        return float(np.mean(shares))


@dataclass
class Item:
    item_id: int
    score: float
    source: str
    reason: dict[str, Any] = field(default_factory=dict)


@dataclass
class Response:
    user_id: int
    items: list[Item]
    cold_start: bool
    degraded: list[str]
    cached: bool
    timings_ms: dict[str, float]
    index_version: int


RRF_K = 20


class Recommender:
    def __init__(
        self,
        holder: IndexHolder,
        user_model: UserModel,
        histories: dict[int, list[int]],
        popularity: np.ndarray,
        item_item: Callable[[list[int], int], dict[int, float]] | None = None,
        ranker: Scorer | None = None,
        category: np.ndarray | None = None,
        budgets: Budgets | None = None,
        cache: TTLCache | None = None,
        clock: Callable[[], float] = time.perf_counter,
        n_ann: int = 100,
        n_item_item: int = 50,
        n_pop: int = 30,
        max_history: int = 200,
        max_users: int = 1_000_000,
    ) -> None:
        self.holder, self.user_model, self.histories = holder, user_model, histories
        self.popularity, self.item_item, self.ranker, self.category = popularity, item_item, ranker, category
        self.budgets, self.cache, self.clock = budgets or Budgets(), cache or TTLCache(), clock
        self.n_ann, self.n_item_item, self.n_pop = n_ann, n_item_item, n_pop
        self.max_history, self.max_users = max_history, max_users
        self.pop_order = np.argsort(-popularity, kind="stable")
        self.stage_hook: Callable[[str], None] | None = None  # tests and metrics observe stages here

    def record_click(self, user_id: int, item_id: int) -> None:
        """Append a click to the user's history. Raises ValueError for an item that is not in the index (it would break every
        later request of that user), a negative user id, or a new user when the table of users is full. The history keeps the
        last `max_history` clicks (the models read fewer), so memory per user is bounded. New history invalidates the cache."""
        n_items = self.holder.current()[1].shape[0]
        if not 0 <= item_id < n_items:
            raise ValueError(f"item {item_id} is not in the catalogue (0 to {n_items - 1})")
        if user_id < 0:
            raise ValueError("user id must not be negative")
        if user_id not in self.histories and len(self.histories) >= self.max_users:
            raise ValueError("too many users")
        hist = self.histories.setdefault(user_id, [])
        hist.append(item_id)
        del hist[: -self.max_history]
        self.cache.drop_user(user_id)

    def _stage(self, name: str) -> None:
        if self.stage_hook:
            self.stage_hook(name)

    def recommend(self, user_id: int, k: int = 10, tab: int = 0, hour: int = 12) -> Response:
        t0 = self.clock()
        timings: dict[str, float] = {}
        degraded: list[str] = []

        def lap(name: str, since: float) -> float:
            now = self.clock()
            timings[name] = round((now - since) * 1000, 3)
            return now

        index, vectors, version = self.holder.current()
        key = (user_id, k, version, len(self.histories.get(user_id, ())), tab, hour)
        self._stage("cache")
        hit = self.cache.get(key)
        t = lap("cache", t0)
        if hit is not None:
            timings["total"] = timings["cache"]
            return Response(user_id, hit.items, hit.cold_start, hit.degraded, True, timings, version)

        # candidates
        self._stage("candidates")
        history = list(self.histories.get(user_id, ()))
        vec = self.user_model.user_vector(user_id, history) if history else None
        cold = vec is None
        budget_end = t + self.budgets.candidates / 1000
        lists: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        if vec is not None:
            ids, sims = index.search(vec[None], self.n_ann)
            lists["ann"] = [(int(i), {"similarity": round(float(sim), 4)}) for i, sim in zip(ids[0], sims[0], strict=True) if i >= 0]
        if self.item_item is not None and history and self.clock() < budget_end:
            co = sorted(self.item_item(history[-20:], self.n_item_item).items(), key=lambda x: -x[1])[: self.n_item_item]
            lists["item_item"] = [(i, {"co_occurrence": round(float(sc_), 4)}) for i, sc_ in co]
        elif self.item_item is not None and history:
            degraded.append("candidates: item-item skipped (budget)")
        seen = set(history)
        lists["popularity"] = [(int(i), {}) for i in self.pop_order[: self.n_pop + len(seen)]]
        # reciprocal rank fusion: the sources score on different scales, so only their ranks are combined
        pool: dict[int, Item] = {}
        for source, entries in lists.items():
            rank = 0
            for i, why in entries:
                if i in seen:
                    continue
                it = pool.setdefault(i, Item(i, 0.0, source, {}))
                it.score += 1.0 / (RRF_K + rank)
                it.reason[source] = why or {"rank": rank}
                rank += 1
        t = lap("candidates", t)

        # features and ranking
        items = sorted(pool.values(), key=lambda it: -it.score)
        self._stage("ranking")
        if self.ranker is not None and items:
            if (self.clock() - t0) * 1000 > self.budgets.total - self.budgets.ranking - self.budgets.rerank:
                degraded.append("ranking: skipped, no time left; candidate order kept")
            else:
                ids_arr = np.array([it.item_id for it in items])
                scores = self.ranker(user_id, ids_arr, history, tab, hour)
                if (self.clock() - t) * 1000 > self.budgets.features + self.budgets.ranking:
                    degraded.append("ranking: over budget; result kept")
                for it, s in zip(items, scores, strict=True):
                    it.reason["rank_score"] = round(float(s), 4)
                    it.score = float(s)
                items.sort(key=lambda it: -it.score)
        t = lap("ranking", t)

        # light re-rank: at most two items of the same category among the top k, when a category array is known
        self._stage("rerank")
        out = _diversify(items, k, self.category) if self.category is not None else items[:k]
        lap("rerank", t)
        timings["total"] = round((self.clock() - t0) * 1000, 3)
        resp = Response(user_id, out, cold, degraded, False, timings, version)
        if not degraded:
            self.cache.put(key, resp)
        return resp


def _diversify(items: list[Item], k: int, category: np.ndarray, per_category: int = 2) -> list[Item]:
    out: list[Item] = []
    counts: dict[int, int] = {}
    rest: list[Item] = []
    for it in items:
        c = int(category[it.item_id])
        if counts.get(c, 0) < per_category:
            out.append(it)
            counts[c] = counts.get(c, 0) + 1
        else:
            rest.append(it)
        if len(out) == k:
            return out
    return (out + rest)[:k]
