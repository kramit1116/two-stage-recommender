import numpy as np
import pandas as pd
import pytest

from tsr import evaluate as ev


def frame(rows: list[tuple[int, int, int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["user_id", "video_id", "is_click"])


def test_top_k_orders_best_first() -> None:
    s = np.array([[0.1, 0.9, 0.5, 0.7], [3.0, 1.0, 2.0, 0.0]])
    assert ev.top_k(s, 3).tolist() == [[1, 3, 2], [0, 2, 1]]
    assert ev.top_k(s, 10).shape == (2, 4)


def test_run_hand_computed_with_seen_items_removed() -> None:
    train = frame([(0, 2, 1)])
    test = frame([(0, 1, 1), (0, 3, 1), (0, 0, 0), (1, 0, 1)])
    # user 0 prefers item 2 (seen: removed), then 1, then 3; user 1 prefers 3 then 0
    scores = {0: [0.0, 0.8, 0.9, 0.5], 1: [0.5, 0.1, 0.0, 0.9]}

    def fn(users: np.ndarray) -> np.ndarray:
        return np.array([scores[int(u)] for u in users])

    r = ev.run(fn, test, train, n_items=4, ks=(1, 2))
    assert r.users.tolist() == [0, 1]
    assert r.per_user["recall@1"].tolist() == [0.5, 0.0]  # user 0: top-1 is item 1 of {1, 3}; user 1: top-1 is item 3, wanted 0
    assert r.per_user["recall@2"].tolist() == [1.0, 1.0]
    assert r.lists[0][:2] == [1, 3]
    s = ev.summarise(r)
    assert s["recall@2"]["mean"] == 1.0 and s["recall@1"]["n"] == 2


def test_item_pool_limits_the_catalogue() -> None:
    test = frame([(0, 3, 1)])
    r = ev.run(lambda u: np.array([[0.0, 0.1, 0.2, 0.9]]), test, frame([]), 4, ks=(1,), item_pool=np.array([0, 1, 2]))
    assert r.per_user["recall@1"].tolist() == [0.0] and 3 not in r.lists[0]


def test_slices_split_users_and_items() -> None:
    train = frame([(0, 0, 1)] * 5 + [(1, 1, 1)] + [(2, 0, 1)] * 20)
    test = frame([(0, 0, 1), (1, 2, 1), (2, 3, 1)])  # item 2 and 3 never trained (new items)
    r = ev.run(lambda u: np.tile([0.0, 0.0, 1.0, 0.0], (len(u), 1)), test, train, 4, ks=(1,), exclude_seen=False)
    sl = ev.slices(r, train, test, 4, k=1, new_user_max=1)
    assert sl["new_users"]["n"] == 1 and sl["heavy_users"]["n"] >= 1
    assert sl["new_items"]["mean"] == pytest.approx(0.5)  # user 1 hits item 2, user 2 misses item 3
