import numpy as np
import pandas as pd

from tsr import data
from tsr.features import AsOf, recent_history
from tsr.synth import SynthConfig, generate


def log(rows: list[tuple[int, int, int, int, int]]) -> pd.DataFrame:
    """rows: (date, user, video, click, long_view)"""
    df = pd.DataFrame(rows, columns=["date", "user_id", "video_id", "is_click", "long_view"])
    df["is_like"] = 0
    df["time_ms"] = np.arange(len(df)) * 1000
    return df


def test_counts_use_only_earlier_dates_hand_computed() -> None:
    logs = log([(20220401, 0, 0, 1, 1), (20220401, 1, 0, 0, 0), (20220402, 0, 1, 1, 0), (20220403, 0, 0, 1, 0)])
    a = AsOf(logs, n_users=2, n_items=2)
    # on 04-01 nothing is known; on 04-02 item 0 has 2 impressions and 1 click; on 04-03 item 0 has 2/1 and item 1 has 1/1
    assert a.item_counts(20220401, np.array([0, 1])).tolist() == [[0, 0], [0, 0], [0, 0], [0, 0]]
    assert a.item_counts(20220402, np.array([0, 1]))[:2].tolist() == [[2, 0], [1, 0]]
    assert a.item_counts(20220403, np.array([0, 1]))[:2].tolist() == [[2, 1], [1, 1]]
    assert a.user_counts(20220403, np.array([0, 1]))[:2].tolist() == [[2, 1], [2, 0]]
    # a date after the last log sees everything
    assert a.item_counts(20220410, np.array([0]))[0].tolist() == [3]


def test_frame_never_sees_the_event_itself_or_its_day() -> None:
    logs = log([(20220401, 0, 0, 1, 1), (20220401, 0, 0, 1, 1), (20220402, 0, 0, 0, 0)])
    f = AsOf(logs, 1, 1).frame(logs)
    assert f["i_imp"].tolist() == [0, 0, 2] and f["u_click"].tolist() == [0, 0, 2]
    assert f["i_ctr"].iloc[0] == 1 / 20  # unseen: the prior, not 0 or 1


def test_features_of_the_test_period_do_not_depend_on_the_test_labels() -> None:
    d = generate(SynthConfig(n_users=120, n_videos=60, days_early=6, days_late=4, events_per_user_day=3.0, seed=4))
    t = data.from_synth(d)
    std = pd.concat([t.standard_early, t.standard_late])
    a = AsOf(std, 120, 60)
    f1 = a.frame(t.random)
    flipped = t.random.copy()
    flipped["is_click"] = 1 - flipped["is_click"]
    pd.testing.assert_frame_equal(f1, a.frame(flipped))  # features of random-log events never use the random log


def test_recent_history_is_ordered_and_cut_at_the_time() -> None:
    logs = log([(1, 0, 5, 1, 0), (1, 0, 6, 0, 0), (1, 0, 7, 1, 0), (1, 1, 9, 1, 0)])
    h = recent_history(logs, np.array([0, 1]), before_ms=4000, n=2)
    assert h == {0: [5, 7], 1: [9]}
    assert recent_history(logs, np.array([0]), before_ms=2000, n=5) == {0: [5]}
