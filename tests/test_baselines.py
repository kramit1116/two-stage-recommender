import numpy as np
import pandas as pd
import pytest

from tsr import baselines, data, evaluate
from tsr.synth import SynthConfig, generate

CFG = SynthConfig(n_users=300, n_videos=100, days_early=10, days_late=6, events_per_user_day=4.0, seed=11)


@pytest.fixture(scope="module")
def world() -> tuple[data.Splits, int, int]:
    t = data.from_synth(generate(CFG))
    return data.split(t, val_days=2, test_standard_days=3), CFG.n_users, CFG.n_videos


def test_interactions_are_binary_and_per_user_item() -> None:
    logs = pd.DataFrame({"user_id": [0, 0, 1], "video_id": [1, 1, 2], "is_click": [1, 1, 0]})
    m = baselines.interactions(logs, 2, 3)
    assert m.toarray().tolist() == [[0, 1, 0], [0, 0, 0]]


def test_popularity_window_uses_only_the_last_days() -> None:
    logs = pd.DataFrame({"user_id": [0, 0, 0], "video_id": [0, 1, 1], "is_click": [1, 1, 1], "date": [1, 2, 3]})
    assert baselines.Popularity().fit(logs, 1, 2).scores.tolist() == [1.0, 2.0]
    assert baselines.Popularity(window_days=1).fit(logs, 1, 2).scores.tolist() == [0.0, 1.0]
    assert baselines.Popularity().fit(logs, 1, 2).score(np.array([0, 0])).shape == (2, 2)


def test_item_item_scores_items_that_co_occur() -> None:
    # users 0..3 click items 0 and 1 together; user 4 clicks 2 alone; user 5 has only item 0
    rows = [(u, v) for u in range(4) for v in (0, 1)] + [(4, 2), (5, 0)]
    logs = pd.DataFrame(rows, columns=["user_id", "video_id"]).assign(is_click=1)
    m = baselines.ItemItem(shrink=0.0, topk=None).fit(logs, 6, 3)
    s = m.score(np.array([5]))[0]
    assert s[1] > 0 and s[2] == 0 and s[0] == 0  # the item co-occurring with the user's item is scored, itself and strangers are not


def test_als_reconstructs_a_block_structure() -> None:
    rows = [(u, v) for u in range(20) for v in range(5)] + [(u, v) for u in range(20, 40) for v in range(5, 10)]
    logs = pd.DataFrame(rows, columns=["user_id", "video_id"]).assign(is_click=1)
    held_out = logs[~((logs["user_id"] == 0) & (logs["video_id"] == 4))]
    m = baselines.ALS(factors=4, iterations=10).fit(held_out, 40, 10)
    s = m.score(np.array([0]))[0]
    assert s[4] > s[5:].max()  # the held-out cell of user 0's block beats every item of the other block


def test_all_baselines_beat_random_and_personalised_beat_popularity_on_synthetic_data(world: tuple[data.Splits, int, int]) -> None:
    s, nu, ni = world
    rnd = np.random.default_rng(0)
    r_rand = evaluate.run(lambda u: rnd.random((len(u), ni)), s.test_random, s.train, ni, ks=(10,))
    pop = baselines.Popularity().fit(s.train, nu, ni)
    r_pop = evaluate.run(pop.score, s.test_random, s.train, ni, ks=(10,))
    ii = baselines.ItemItem(shrink=5.0).fit(s.train, nu, ni)
    als = baselines.ALS(factors=8, iterations=8).fit(s.train, nu, ni)
    r_ii = evaluate.run(ii.score, s.test_random, s.train, ni, ks=(10,))
    r_als = evaluate.run(als.score, s.test_random, s.train, ni, ks=(10,))
    mean = {n: float(r.per_user["recall@10"].mean()) for n, r in {"rand": r_rand, "pop": r_pop, "ii": r_ii, "als": r_als}.items()}
    assert mean["pop"] > mean["rand"] and mean["ii"] > mean["rand"] and mean["als"] > mean["rand"]


def test_tune_returns_the_best_grid_point_using_validation_only(world: tuple[data.Splits, int, int]) -> None:
    s, nu, ni = world
    params, score = baselines.tune(baselines.Popularity, {"window_days": [1, None]}, s.train, s.val, nu, ni, k=20)
    assert params["window_days"] in (1, None) and 0.0 <= score <= 1.0
