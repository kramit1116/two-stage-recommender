import numpy as np
import pytest

from tsr import data, demo, synth


@pytest.fixture(scope="module")
def service():
    d = synth.generate(synth.SynthConfig(n_users=300, n_videos=150, days_early=10, days_late=4))
    t = data.from_synth(d)
    return demo.build(t, data.split(t), epochs=2, rounds=20), t


def test_trained_pipeline_serves_warm_and_cold_users(service) -> None:
    rec, t = service
    warm = next(u for u, h in rec.histories.items() if len(h) >= 3)
    r = rec.recommend(warm, 10)
    assert len(r.items) == 10 and not r.cold_start
    assert not set(rec.histories[warm]) & {i.item_id for i in r.items}
    assert all("rank_score" in i.reason for i in r.items)
    assert {"ann", "item_item", "popularity"} >= {i.source for i in r.items}
    cold = rec.recommend(len(t.users) + 5, 5)
    assert cold.cold_start and len(cold.items) == 5


def test_a_click_moves_the_user_vector(service) -> None:
    rec, _ = service
    warm = next(u for u, h in rec.histories.items() if len(h) >= 3)
    before = rec.user_model.user_vector(warm, rec.histories[warm])
    after = rec.user_model.user_vector(warm, [*rec.histories[warm], 0, 1, 2])
    assert before is not None and after is not None and not np.allclose(before, after)
