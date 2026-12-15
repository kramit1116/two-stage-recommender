import numpy as np
import pandas as pd
import pytest
import torch

from tsr import data, encode, evaluate
from tsr import two_tower as tt
from tsr.synth import SynthConfig, generate

CFG = SynthConfig(n_users=300, n_videos=100, days_early=10, days_late=6, events_per_user_day=5.0, seed=21)


def test_examples_have_causal_history() -> None:
    logs = pd.DataFrame({"user_id": [0, 0, 0, 1], "video_id": [5, 6, 7, 9], "time_ms": [30, 10, 20, 5], "is_click": [1, 1, 1, 1]})
    ex = tt.build_examples(logs, n_items=10, hist_len=3)
    # user 0 sorted by time: 6 (t=10), 7 (t=20), 5 (t=30)
    assert ex["item"].tolist() == [6, 7, 5, 9]
    assert ex["hist"].tolist() == [[10, 10, 10], [10, 10, 6], [10, 6, 7], [10, 10, 10]]


def test_user_histories_take_the_last_items_oldest_first() -> None:
    logs = pd.DataFrame({"user_id": [0, 0, 0], "video_id": [5, 6, 7], "time_ms": [1, 2, 3], "is_click": [1, 1, 1]})
    h = tt.user_histories(logs, 2, 10, 2)
    assert h.tolist() == [[6, 7], [10, 10]]


def test_logq_correction_changes_the_loss_for_popular_items_only() -> None:
    u = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    v = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    items = torch.tensor([0, 1, 2, 3])
    log_q = torch.log(torch.tensor([0.5, 0.25, 0.2, 0.05]))
    plain = tt.sampled_softmax_loss(u, v, items, torch.tensor(10.0), None)
    fixed = tt.sampled_softmax_loss(u, v, items, torch.tensor(10.0), log_q)
    assert float(plain) != float(fixed)
    # with equal q the correction is a constant shift of every logit: no change
    same = tt.sampled_softmax_loss(u, v, items, torch.tensor(10.0), torch.full((4,), -1.0))
    assert float(same) == pytest.approx(float(plain), abs=1e-5)


def test_duplicate_items_in_a_batch_are_not_negatives_for_each_other() -> None:
    u = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    v = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    items = torch.tensor([7, 7])
    loss = tt.sampled_softmax_loss(u, v, items, torch.tensor(5.0), None)
    assert float(loss) == pytest.approx(0.0, abs=1e-4)  # the only other candidate is the same item, which is masked


def test_training_beats_popularity_on_the_synthetic_random_log() -> None:
    from tsr import baselines

    t = data.from_synth(generate(CFG))
    s = data.split(t, val_days=2, test_standard_days=3)
    enc = encode.encode(t.users, t.videos, CFG.n_users, CFG.n_videos)
    cfg = tt.TowerConfig(epochs=6, batch=256, n_uniform=32, seed=0)
    retr, hist = tt.train(s.train, s.val, enc, CFG.n_users, CFG.n_videos, cfg)
    assert hist[0]["loss"] > hist[-1]["loss"]
    full = pd.concat([s.train, s.val])
    retr.histories = tt.user_histories(full, CFG.n_users, CFG.n_videos, cfg.hist_len)
    r = evaluate.run(retr.score, s.test_random, full, CFG.n_videos, ks=(10,))
    pop = baselines.Popularity().fit(full, CFG.n_users, CFG.n_videos)
    rp = evaluate.run(pop.score, s.test_random, full, CFG.n_videos, ks=(10,))
    assert r.per_user["recall@10"].mean() > rp.per_user["recall@10"].mean()


def test_training_is_deterministic_for_a_seed() -> None:
    t = data.from_synth(generate(SynthConfig(n_users=120, n_videos=60, days_early=6, days_late=3, events_per_user_day=4.0, seed=5)))
    s = data.split(t, val_days=2, test_standard_days=2)
    enc = encode.encode(t.users, t.videos, 120, 60)
    cfg = tt.TowerConfig(epochs=2, batch=128, n_uniform=16, seed=3)
    a, _ = tt.train(s.train, s.val, enc, 120, 60, cfg)
    b, _ = tt.train(s.train, s.val, enc, 120, 60, cfg)
    np.testing.assert_allclose(a.item_embeddings(), b.item_embeddings(), atol=1e-6)
