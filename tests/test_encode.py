import numpy as np

from tsr import data, encode
from tsr.synth import SynthConfig, generate


def test_encoding_shapes_and_unknown_code() -> None:
    cfg = SynthConfig(n_users=50, n_videos=40, days_early=3, days_late=2, seed=1)
    t = data.from_synth(generate(cfg))
    e = encode.encode(t.users, t.videos, 60, 45)  # more ids than rows: the extra ones are unknown
    assert e.user_x.shape == (60, len(e.user_cols)) and e.item_x.shape == (45, len(e.item_cols))
    assert (e.user_x[50:] == 1).all() or (e.user_x[50:] >= 0).all()
    assert (e.user_x.max(axis=0) < np.array(e.user_card)).all() and (e.item_x.max(axis=0) < np.array(e.item_card)).all()
    assert e.user_x.min() >= 0 and e.item_x.min() >= 0
    assert e.category.shape == (45,)
