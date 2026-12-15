from pathlib import Path

import pandas as pd
import pytest

from tsr import data, schema
from tsr.synth import SynthConfig, generate

CFG = SynthConfig(n_users=150, n_videos=80, days_early=8, days_late=9, events_per_user_day=3.0, seed=2)


def tables() -> data.Tables:
    return data.from_synth(generate(CFG))


def test_split_is_by_time_and_has_no_overlap() -> None:
    s = data.split(tables(), val_days=2, test_standard_days=3)
    assert s.train["date"].max() < s.val["date"].min()
    assert s.val["date"].max() < s.test_standard["date"].min()
    assert s.test_random["is_rand"].eq(1).all() and s.train["is_rand"].eq(0).all()
    assert s.dates["rows"]["train"] == len(s.train)
    assert s.test_standard["date"].nunique() == 3 and s.val["date"].nunique() == 2


def test_split_needs_enough_days() -> None:
    t = tables()
    with pytest.raises(ValueError, match="too few days"):
        data.split(t, val_days=50)


def test_load_raw_checks_columns(tmp_path: Path) -> None:
    t = tables()
    t.users.to_csv(tmp_path / schema.FILE_USERS, index=False)
    t.videos.to_csv(tmp_path / schema.FILE_VIDEOS_BASIC, index=False)
    t.standard_early.to_csv(tmp_path / schema.FILE_STANDARD_EARLY, index=False)
    t.standard_late.to_csv(tmp_path / schema.FILE_STANDARD_LATE, index=False)
    t.random.drop(columns=["is_click"]).to_csv(tmp_path / schema.FILE_RANDOM, index=False)
    with pytest.raises(ValueError, match="is_click"):
        data.load_raw(tmp_path)
    t.random.to_csv(tmp_path / schema.FILE_RANDOM, index=False)
    back = data.load_raw(tmp_path)
    pd.testing.assert_frame_equal(back.random.reset_index(drop=True), t.random.reset_index(drop=True), check_dtype=False)


def test_md5_of_a_file(tmp_path: Path) -> None:
    p = tmp_path / "x"
    p.write_bytes(b"abc")
    assert data.md5(p) == "900150983cd24fb0d6963f7d28e17f72"
