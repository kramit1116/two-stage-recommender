import numpy as np
import pandas as pd

from tsr.schema import LOG_COLUMNS, USER_COLUMNS, VIDEO_COLUMNS
from tsr.synth import SynthConfig, generate

CFG = SynthConfig(n_users=200, n_videos=120, days_early=6, days_late=3, events_per_user_day=3.0, seed=7)


def test_schema_and_determinism() -> None:
    a, b = generate(CFG), generate(CFG)
    assert list(a.standard_early.columns) == LOG_COLUMNS
    assert list(a.users.columns) == USER_COLUMNS and list(a.videos.columns) == VIDEO_COLUMNS
    pd.testing.assert_frame_equal(a.standard_early, b.standard_early)
    pd.testing.assert_frame_equal(a.random, b.random)
    assert not a.standard_early.equals(generate(SynthConfig(**{**CFG.__dict__, "seed": 8})).standard_early)


def test_periods_and_flags() -> None:
    d = generate(CFG)
    assert (d.standard_early["is_rand"] == 0).all() and (d.standard_late["is_rand"] == 0).all() and (d.random["is_rand"] == 1).all()
    assert d.standard_early["date"].max() < d.standard_late["date"].min()
    assert d.random["date"].min() >= d.standard_late["date"].min()
    assert d.standard_early["time_ms"].is_monotonic_increasing
    assert len(d.random) > 0 and len(d.random) < len(d.standard_late)


def test_random_exposure_is_uniform_and_the_policy_is_not() -> None:
    d = generate(SynthConfig(n_users=800, n_videos=100, days_early=8, days_late=6, events_per_user_day=5.0, seed=3))
    avail = d.random["video_id"].value_counts(normalize=True)
    pol = d.standard_early["video_id"].value_counts(normalize=True)
    # the standard policy concentrates on few videos; the random log spreads out much more evenly
    assert pol.iloc[:10].sum() > 1.5 * avail.iloc[:10].sum()
    assert pol.iloc[:10].sum() > 0.2


def test_clicks_depend_on_taste_and_tab() -> None:
    d = generate(SynthConfig(n_users=800, n_videos=100, days_early=3, days_late=6, events_per_user_day=6.0, seed=5))
    r = d.random
    aff = np.einsum("ij,ij->i", d.truth["user_factors"][r["user_id"]], d.truth["video_factors"][r["video_id"]])
    hi, lo = r["is_click"][aff > np.quantile(aff, 0.8)].mean(), r["is_click"][aff < np.quantile(aff, 0.2)].mean()
    assert hi > lo + 0.15
    by_tab = r.groupby("tab")["is_click"].mean()
    assert by_tab.idxmax() == 3 and by_tab.idxmin() == 2


def test_funnel_is_consistent() -> None:
    d = generate(CFG).standard_early
    assert (d["long_view"] <= d["is_click"]).all() and (d["is_like"] <= d["long_view"]).all()
    assert d["video_id"].between(0, 119).all() and d["user_id"].between(0, 199).all()
