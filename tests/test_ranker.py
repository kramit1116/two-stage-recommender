import numpy as np
import pandas as pd
import pytest

from tsr import baselines, data, evaluate, ranker, synth


@pytest.fixture(scope="module")
def world():
    d = synth.generate(synth.SynthConfig(n_users=300, n_videos=150, days_early=10, days_late=4))
    t = data.from_synth(d)
    s = data.split(t)
    standard = pd.concat([t.standard_early, t.standard_late], ignore_index=True)
    fb = ranker.FeatureBuilder(t, standard)
    return t, s, fb


def test_user_tag_counts_only_use_earlier_dates() -> None:
    logs = pd.DataFrame(
        {
            "user_id": [0, 0, 0, 1],
            "video_id": [0, 1, 0, 0],
            "date": [1, 2, 3, 2],
            "is_click": [1, 1, 1, 1],
        }
    )
    tags = np.array([5, 5])  # both videos share a category
    ut = ranker.UserTagAsOf(logs, tags, n_users=2)
    one = lambda date, u, v: float(ut.lookup(date, np.array([u]), np.array([v]))[0])  # noqa: E731
    assert one(1, 0, 0) == 0  # nothing before the first day
    assert one(2, 0, 1) == 1  # the click of day 1
    assert one(3, 0, 0) == 2  # days 1 and 2, not day 3 itself
    assert one(3, 1, 0) == 1
    assert one(99, 0, 0) == 3


def test_features_do_not_see_the_event_day(world) -> None:
    t, s, fb = world
    row = s.val.iloc[:200].copy()
    base = fb.frame(row)
    # changing labels of the same day or later must not change a single feature
    future = pd.concat([t.standard_early, t.standard_late], ignore_index=True)
    future.loc[future["date"] >= row["date"].min(), "is_click"] = 1 - future["is_click"]
    changed = ranker.FeatureBuilder(t, future).frame(row)
    first_day = row["date"].to_numpy() == row["date"].min()
    pd.testing.assert_frame_equal(base[first_day].reset_index(drop=True), changed[first_day].reset_index(drop=True))


def test_exposure_weights_downweight_popular_items(world) -> None:
    t, s, _ = world
    w = ranker.exposure_weights(s.train, len(t.videos))
    assert w.mean() == pytest.approx(1.0, rel=0.3) and w.max() <= 10.0
    pop = s.train["video_id"].map(s.train["video_id"].value_counts()).to_numpy()
    assert np.corrcoef(pop, w)[0, 1] < -0.3


@pytest.mark.parametrize("objective", ["binary", "lambdarank"])
def test_ranker_beats_chance_on_held_out_impressions(world, objective: str) -> None:
    t, s, fb = world
    cfg = ranker.RankerConfig(objective=objective, rounds=60, min_data_in_leaf=20)
    Xtr, Xva, Xte = fb.frame(s.train), fb.frame(s.val), fb.frame(s.test_random)
    r = ranker.Ranker(cfg).fit(Xtr, s.train, Xva, s.val)
    m = ranker.impression_metrics(r.score(Xte), s.test_random)
    assert m["auc"] > 0.55
    assert "u_tag_clicks" in r.importance() and r.best_iteration >= 1


def test_ranker_is_deterministic(world) -> None:
    t, s, fb = world
    Xtr, Xva = fb.frame(s.train), fb.frame(s.val)
    cfg = ranker.RankerConfig(rounds=30, min_data_in_leaf=20)
    a = ranker.Ranker(cfg).fit(Xtr, s.train, Xva, s.val).score(Xva)
    b = ranker.Ranker(cfg).fit(Xtr, s.train, Xva, s.val).score(Xva)
    assert np.array_equal(a, b)


def test_rerank_scores_only_candidates_and_plugs_into_evaluation(world) -> None:
    t, s, fb = world
    n_items = len(t.videos)
    Xtr, Xva = fb.frame(s.train), fb.frame(s.val)
    r = ranker.Ranker(ranker.RankerConfig(rounds=30, min_data_in_leaf=20)).fit(Xtr, s.train, Xva, s.val)
    pop = baselines.Popularity().fit(s.train, len(t.users), n_items)
    users = np.array(sorted(s.test_random["user_id"].unique())[:20])
    seen = evaluate.seen_sets(s.train)
    cands = ranker.union_candidates([pop], users, n_items, per_source=15, seen=seen)
    assert all(len(c) <= 15 for c in cands.values())
    date = int(s.test_random["date"].min())
    scores = ranker.rerank_scores(fb, r, cands, users, n_items, date)
    finite = np.isfinite(scores)
    for row, u in enumerate(users):
        assert set(np.flatnonzero(finite[row])) == set(cands[int(u)].tolist())
    test = s.test_random[s.test_random["user_id"].isin(users)]
    ev = evaluate.run(lambda us: scores[: len(us)] if len(us) == len(users) else scores, test, s.train, n_items, ks=(10,))
    assert 0.0 <= ev.per_user["recall@10"].mean() <= 1.0


def test_policy_picks_never_show_an_item_the_user_already_clicked() -> None:
    from tsr import report

    scores = np.array([[0.9, 0.8, 0.7, 0.6, 0.5], [0.1, 0.2, 0.3, 0.4, 0.5]])
    seen = {0: {0, 1}, 1: set()}
    picks = report.policy_picks(lambda us: scores[[int(u) for u in us]], np.array([0, 1]), seen, 2)
    assert picks[0].tolist() == [2, 3] and picks[1].tolist() == [4, 3]
    assert report.policy_picks(lambda us: scores[[int(u) for u in us]], np.array([0]), seen, 1)[0, 0] == 2
