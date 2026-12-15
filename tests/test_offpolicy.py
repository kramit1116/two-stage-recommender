import numpy as np
import pandas as pd
import pytest

from tsr import offpolicy as op


def log(rows: list[tuple[int, int, int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["user_id", "video_id", "is_click"])


def test_hand_computed_replay_ips_snips() -> None:
    # pool of 4 videos, policy always picks video 2; events matching it: (u0, r=1) and (u1, r=0)
    df = log([(0, 2, 1), (0, 1, 1), (1, 2, 0), (1, 3, 1), (2, 0, 1)])
    out = op.estimate(df, lambda u: np.full(len(u), 2), pool_size=4, n_boot=50)
    assert out["replay"]["estimate"] == pytest.approx(0.5)  # (1 + 0) / 2
    assert out["snips"]["estimate"] == pytest.approx(0.5)  # equal weights cancel
    assert out["ips"]["estimate"] == pytest.approx((1 * 4 + 0 * 4) / 5)  # sum(match * r / p) / n_events
    assert out["replay"]["matches"] == 2


def test_no_match_gives_nan_not_zero() -> None:
    df = log([(0, 1, 1), (1, 1, 0)])
    out = op.estimate(df, lambda u: np.full(len(u), 3), pool_size=5, n_boot=20)
    assert np.isnan(out["replay"]["estimate"]) and np.isnan(out["snips"]["estimate"])


def test_estimates_recover_the_truth_on_simulated_random_exposure() -> None:
    """Known click probabilities per (user group, video); uniform logging; two policies of known value."""
    rng = np.random.default_rng(0)
    n_items, n_users = 20, 400
    ctr = rng.uniform(0.05, 0.6, size=n_items)
    good = np.full(n_users, int(np.argmax(ctr)))  # best video for everybody
    bad = np.full(n_users, int(np.argmin(ctr)))
    users = rng.integers(0, n_users, 60000)
    shown = rng.integers(0, n_items, 60000)  # uniform: propensity 1 / n_items
    clicks = (rng.random(60000) < ctr[shown]).astype(int)
    df = pd.DataFrame({"user_id": users, "video_id": shown, "is_click": clicks})
    for name, pol, truth in (("good", good, ctr.max()), ("bad", bad, ctr.min())):
        res = op.estimate(df, lambda u, p=pol: p[u], n_items, n_boot=300)
        for method in ("replay", "snips", "ips"):
            e = res[method]
            assert e["lo"] - 0.02 <= truth <= e["hi"] + 0.02, (name, method, e, truth)
    assert op.estimate(df, lambda u: good[u], n_items, n_boot=50)["replay"]["estimate"] > 2 * op.estimate(
        df, lambda u: bad[u], n_items, n_boot=50
    )["replay"]["estimate"]


def test_policy_logs_overstate_what_random_exposure_shows() -> None:
    """If the logging policy shows likely clicks, its own click rate is no estimate for a random policy."""
    rng = np.random.default_rng(1)
    ctr = rng.uniform(0.05, 0.6, size=30)
    shown_policy = np.argsort(-ctr)[rng.integers(0, 5, 20000)]  # the policy shows the 5 best videos
    shown_random = rng.integers(0, 30, 20000)
    pol = log([(0, int(v), int(rng.random() < ctr[v])) for v in shown_policy])
    rand = log([(0, int(v), int(rng.random() < ctr[v])) for v in shown_random])
    gap = op.policy_gap_naive_vs_random(pol, rand)
    assert gap["ratio"] > 1.3


def test_slate_value_counts_only_events_inside_the_list() -> None:
    df = log([(0, 1, 1), (0, 2, 0), (0, 3, 1), (1, 1, 0), (1, 4, 1)])
    lists = {0: [1, 3], 1: [4, 1]}  # hits: (0,1) (0,3) (1,1) (1,4); the event (0,2) is outside
    v = op.slate_value(df, lambda u: np.array([lists[int(x)] for x in u]), n_boot=20)
    assert v["estimate"] == pytest.approx((1 + 1 + 0 + 1) / 4)
    assert v["matches"] == 4
