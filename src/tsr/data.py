"""Loading, downloading and splitting by time.

The tables of KuaiRand-Pure are read from CSV (or taken from the synthetic generator), checked for the columns this project
uses, and split into train, validation and two test sets by date:

- train: standard-policy logs of the first period, except the last `val_days` days;
- val: those last days (used to tune and to stop training);
- test_random: the random-exposure log (the main test: unbiased exposure, propensity 1 / pool size);
- test_standard: the last `test_standard_days` days of the standard logs of the later period (a second test, policy-driven).

Nothing from a later period is used to build features for an earlier one (`tsr.features`).
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from tsr import schema
from tsr.synth import SynthData

ZENODO_RECORD = "10439422"
ARCHIVE_NAME = "KuaiRand-Pure.tar.gz"
LICENCE = "CC BY-SA 4.0 (KuaiRand, Gao et al.; zenodo record 10439422)"


@dataclass
class Tables:
    users: pd.DataFrame
    videos: pd.DataFrame
    standard_early: pd.DataFrame
    standard_late: pd.DataFrame
    random: pd.DataFrame


@dataclass
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test_random: pd.DataFrame
    test_standard: pd.DataFrame
    dates: dict[str, Any]  # the cut dates and counts, saved in results/data_report.json


def from_synth(d: SynthData) -> Tables:
    return Tables(d.users, d.videos, d.standard_early, d.standard_late, d.random)


def _check(df: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: expected columns {missing} are missing; columns found: {sorted(df.columns)[:40]}")


def load_raw(directory: Path) -> Tables:
    """Read the CSV files of the archive from `directory` (the folder that holds `log_standard_...csv`)."""
    users = pd.read_csv(directory / schema.FILE_USERS)
    videos = pd.read_csv(directory / schema.FILE_VIDEOS_BASIC)
    _check(users, ["user_id"], "users")
    _check(videos, ["video_id"], "videos")
    for col in schema.USER_CATEGORICAL:
        if col not in users.columns:
            users[col] = 0
    for col in schema.VIDEO_COLUMNS:
        if col not in videos.columns:
            videos[col] = 0
    videos["tag"] = first_tag(videos["tag"])
    logs = []
    for name in (schema.FILE_STANDARD_EARLY, schema.FILE_STANDARD_LATE, schema.FILE_RANDOM):
        df = pd.read_csv(directory / name)
        _check(df, schema.LOG_REQUIRED, name)
        for col in schema.LOG_COLUMNS:
            if col not in df.columns:
                df[col] = 0
        logs.append(df[schema.LOG_COLUMNS])
    return Tables(users[schema.USER_COLUMNS], videos[schema.VIDEO_COLUMNS], *logs)


def first_tag(tags: pd.Series) -> pd.Series:
    """The real file holds a comma-separated list of tags per video ("20,43"); the first one is used as the category."""
    return pd.to_numeric(tags.astype(str).str.split(",").str[0], errors="coerce").fillna(-1).astype(int)


def split(t: Tables, val_days: int = 3, test_standard_days: int = 7) -> Splits:
    early_dates = sorted(t.standard_early["date"].unique())
    if len(early_dates) <= val_days:
        raise ValueError("the first period has too few days for the validation split")
    val_from = early_dates[-val_days]
    train = t.standard_early[t.standard_early["date"] < val_from]
    val = t.standard_early[t.standard_early["date"] >= val_from]
    late_dates = sorted(t.standard_late["date"].unique())
    ts_from = late_dates[-min(test_standard_days, len(late_dates))]
    test_standard = t.standard_late[t.standard_late["date"] >= ts_from]
    dates = {
        "train": [int(train["date"].min()), int(train["date"].max())],
        "val": [int(val["date"].min()), int(val["date"].max())],
        "test_random": [int(t.random["date"].min()), int(t.random["date"].max())],
        "test_standard": [int(test_standard["date"].min()), int(test_standard["date"].max())],
        "rows": {"train": len(train), "val": len(val), "test_random": len(t.random), "test_standard": len(test_standard)},
        "val_days": val_days,
        "test_standard_days": test_standard_days,
    }
    return Splits(
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        t.random.reset_index(drop=True),
        test_standard.reset_index(drop=True),
        dates,
    )


def md5(path: Path) -> str:
    h = hashlib.md5()  # the checksum the dataset's host publishes; not used for security
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _retry(fn: Callable[[], Any], attempts: int = 5, wait: float = 10.0) -> Any:
    """Zenodo answers slowly now and then (a Kaggle run died on a read timeout): try again with a growing pause."""
    for k in range(attempts):
        try:
            return fn()
        except (TimeoutError, OSError) as e:
            if k == attempts - 1:
                raise
            print(f"download step failed ({e!r}); retry {k + 1}/{attempts - 1}", flush=True)
            time.sleep(wait * (k + 1))
    raise AssertionError("unreachable")


def download(out: Path) -> dict[str, str]:
    """Download the archive from Zenodo and verify the md5 the host publishes in its record. Returns the record of what was done."""
    out.mkdir(parents=True, exist_ok=True)

    def get_record() -> Any:
        with urllib.request.urlopen(f"https://zenodo.org/api/records/{ZENODO_RECORD}", timeout=120) as r:  # noqa: S310
            return json.load(r)

    record = _retry(get_record)
    files = {f["key"]: f for f in record["files"]}
    if ARCHIVE_NAME not in files:
        raise RuntimeError(f"{ARCHIVE_NAME} is not in zenodo record {ZENODO_RECORD}; files: {sorted(files)}")
    f = files[ARCHIVE_NAME]
    expected = str(f["checksum"]).removeprefix("md5:")
    target = out / ARCHIVE_NAME
    _retry(lambda: urllib.request.urlretrieve(f["links"]["self"], target))  # noqa: S310
    got = md5(target)
    if got != expected:
        target.unlink()
        raise RuntimeError(f"md5 mismatch for {ARCHIVE_NAME}: expected {expected}, got {got}")
    return {"file": ARCHIVE_NAME, "md5": got, "record": ZENODO_RECORD, "licence": LICENCE}
