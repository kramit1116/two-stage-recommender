"""Turn the user and video tables into small integer feature matrices for the models (index 0 is "unknown")."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tsr import schema


@dataclass
class Encoded:
    user_x: np.ndarray  # (n_users, n_user_cols) int64
    item_x: np.ndarray  # (n_items, n_item_cols) int64
    user_card: list[int]  # number of distinct codes per column, including 0
    item_card: list[int]
    user_cols: list[str]
    item_cols: list[str]
    category: np.ndarray  # per item, the tag (used for diversity)


def _codes(values: pd.Series, max_card: int | None = None) -> tuple[np.ndarray, int]:
    codes, uniques = pd.factorize(values.fillna(-1).astype(str), sort=True)  # real columns mix numbers and labels such as UNKNOWN
    out = codes.astype(np.int64) + 1
    card = len(uniques) + 1
    if max_card is not None and card > max_card:  # a high-cardinality id such as an author: hash into buckets
        out = (out % (max_card - 1)) + 1
        card = max_card
    return out, card


def encode(users: pd.DataFrame, videos: pd.DataFrame, n_users: int, n_items: int, author_buckets: int = 2048) -> Encoded:
    u = users.set_index("user_id").reindex(range(n_users))
    v = videos.set_index("video_id").reindex(range(n_items))
    ucols, ux, ucard = [], [], []
    for col in schema.USER_CATEGORICAL:
        c, k = _codes(u[col])
        ucols.append(col)
        ux.append(c)
        ucard.append(k)
    icols, ix, icard = [], [], []
    for col in schema.VIDEO_CATEGORICAL:
        c, k = _codes(v[col], author_buckets if col == "author_id" else None)
        icols.append(col)
        ix.append(c)
        icard.append(k)
    dur = np.log2(np.clip(v["video_duration"].fillna(0).to_numpy(dtype=float), 1, None))
    bucket = np.clip(dur.astype(np.int64) - 8, 0, 11) + 1  # log2 buckets from about 256 ms upwards
    icols.append("duration_bucket")
    ix.append(bucket)
    icard.append(13)
    tag = v["tag"].fillna(-1).to_numpy().astype(np.int64)
    return Encoded(np.stack(ux, axis=1), np.stack(ix, axis=1), ucard, icard, ucols, icols, tag)
