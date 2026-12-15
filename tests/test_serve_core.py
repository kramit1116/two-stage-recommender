import threading

import numpy as np
import pytest

from tsr import serve_core as sc


class FakeUsers:
    """User vector = mean of the history's item vectors; None for users without history."""

    def __init__(self, vecs: np.ndarray) -> None:
        self.vecs = vecs

    def user_vector(self, user_id: int, history: list[int]) -> np.ndarray | None:
        if not history:
            return None
        v = self.vecs[history].mean(axis=0)
        return (v / np.linalg.norm(v)).astype(np.float32)


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def world(n: int = 300, dim: int = 16, seed: int = 0):
    rng = np.random.default_rng(seed)
    vecs = rng.normal(size=(n, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    pop = rng.random(n)
    holder = sc.IndexHolder(vecs, ef=64)
    return vecs, pop, holder


def make(**kw):
    vecs, pop, holder = world()
    hist = {1: [3, 4, 5]}
    rec = sc.Recommender(holder, FakeUsers(vecs), hist, pop, category=np.arange(len(pop)) % 5, **kw)
    return rec, vecs, pop, holder, hist


def test_warm_user_gets_ann_candidates_and_never_sees_history_items() -> None:
    rec, *_ = make()
    r = rec.recommend(1, k=10)
    assert not r.cold_start and len(r.items) == 10 and not r.degraded
    assert not {3, 4, 5} & {i.item_id for i in r.items}
    assert any(i.source == "ann" for i in r.items)
    assert set(r.timings_ms) >= {"cache", "candidates", "ranking", "rerank", "total"}


def test_cold_user_gets_popularity_only_and_is_marked() -> None:
    rec, _, pop, *_ = make()
    r = rec.recommend(99, k=5)
    assert r.cold_start and {i.source for i in r.items} == {"popularity"}
    assert [i.item_id for i in r.items][0] in np.argsort(-pop)[:10]


def test_second_request_is_cached_and_a_click_invalidates_it() -> None:
    rec, *_ = make()
    a = rec.recommend(1, 10)
    assert rec.recommend(1, 10).cached
    rec.record_click(1, a.items[0].item_id)
    b = rec.recommend(1, 10)
    assert not b.cached and a.items[0].item_id not in {i.item_id for i in b.items}


def test_cache_entry_expires() -> None:
    clock = Clock()
    cache = sc.TTLCache(ttl=5, clock=clock)
    cache.put((1, 2), "x")
    clock.t = 4
    assert cache.get((1, 2)) == "x"
    clock.t = 6.1
    assert cache.get((1, 2)) is None


def test_slow_ranker_is_cut_and_the_response_says_so() -> None:
    clock = Clock()
    slow = lambda u, items, h, tab, hour: (setattr(clock, "t", clock.t + 0.08), np.arange(len(items), dtype=float))[1]  # noqa: E731
    rec, *_ = make(ranker=slow, clock=clock)
    rec.budgets = sc.Budgets(total=50)
    # the first request has time: the slow ranker runs, but it overran its budget, so the answer is marked and not cached
    r = rec.recommend(1, 5)
    assert any("over budget" in d for d in r.degraded) and not rec.recommend(1, 5).cached
    # when the candidates already used up the time, ranking is skipped and the candidate order is kept
    def burn(name: str) -> None:
        if name == "ranking":
            clock.t += 0.06
    rec.stage_hook = burn
    r2 = rec.recommend(1, 5)
    assert any("skipped" in d for d in r2.degraded)
    assert r2.items[0].reason.get("rank_score") is None


def test_ranker_decides_the_order_and_explains() -> None:
    vecs, pop, holder = world()
    reverse = lambda u, items, h, tab, hour: -items.astype(float)  # noqa: E731
    rec = sc.Recommender(holder, FakeUsers(vecs), {1: [3, 4, 5]}, pop, ranker=reverse)  # no category: no diversity step
    r = rec.recommend(1, 10)
    assert [i.item_id for i in r.items] == sorted(i.item_id for i in r.items)
    assert all("rank_score" in i.reason for i in r.items)


def test_diversity_limits_one_category() -> None:
    items = [sc.Item(i, 1.0 - i / 100, "ann") for i in range(20)]
    cat = np.zeros(20, dtype=int)
    cat[10:] = 1
    out = sc._diversify(items, 6, cat, per_category=2)
    assert len(out) == 6 and sum(cat[i.item_id] == 0 for i in out[:4]) == 2


def test_swap_refuses_a_bad_index_and_keeps_serving() -> None:
    vecs, _, holder = world()
    with pytest.raises(ValueError):
        holder.swap(vecs[:50])  # far fewer items than before
    with pytest.raises(ValueError):
        holder.swap(np.zeros((300, 8), dtype=np.float32))
    assert holder.version == 1


def test_swap_refuses_even_a_slightly_smaller_catalogue() -> None:
    vecs, _, holder = world()
    with pytest.raises(ValueError, match="refusing"):
        holder.swap(vecs[: len(vecs) - 1])  # ids >= new size would still sit in user histories
    assert holder.version == 1 and holder.current()[1].shape[0] == len(vecs)


def test_queries_during_repeated_swaps_never_fail() -> None:
    rec, vecs, *_ = make()
    errors: list[BaseException] = []
    stop = threading.Event()

    def reader() -> None:
        try:
            while not stop.is_set():
                rec.cache = sc.TTLCache(ttl=0)  # defeat the cache so every request uses the index
                r = rec.recommend(1, 10)
                assert len(r.items) == 10
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    th = [threading.Thread(target=reader) for _ in range(3)]
    for x in th:
        x.start()
    versions = set()
    for s in range(5):
        noise = np.random.default_rng(s).normal(scale=0.01, size=vecs.shape).astype(np.float32)
        new = vecs + noise
        new /= np.linalg.norm(new, axis=1, keepdims=True)
        versions.add(rec.holder.swap(new)["version"])
    stop.set()
    for x in th:
        x.join()
    assert not errors and versions == {2, 3, 4, 5, 6}


def test_swap_accepts_slightly_moved_vectors_and_refuses_noise() -> None:
    vecs, _, holder = world()
    rng = np.random.default_rng(3)

    def moved(scale: float) -> np.ndarray:
        v = vecs + scale * rng.normal(size=vecs.shape).astype(np.float32)
        return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)

    ok = holder.swap(moved(0.05))
    assert ok["version"] == 2 and ok["overlap_with_old"] > 0.5
    with pytest.raises(ValueError, match="unrelated"):
        holder.swap(moved(100.0))
    assert holder.version == 2


def test_the_request_context_reaches_the_ranker_and_is_part_of_the_cache_key() -> None:
    seen: list[tuple[int, int]] = []

    def ranker(u, items, h, tab, hour):
        seen.append((tab, hour))
        return np.arange(len(items), dtype=float)

    rec, *_ = make(ranker=ranker)
    rec.recommend(1, k=5, tab=2, hour=21)
    assert seen == [(2, 21)]
    assert rec.recommend(1, k=5, tab=2, hour=21).cached and len(seen) == 1
    assert not rec.recommend(1, k=5, tab=0, hour=21).cached and seen[-1] == (0, 21)
