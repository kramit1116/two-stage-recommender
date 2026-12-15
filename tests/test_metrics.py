import math

import numpy as np
import pytest

from tsr import metrics as m


def test_recall_and_ndcg_hand_computed() -> None:
    ranked = [5, 3, 9, 1, 7]
    rel = {3, 7, 8}
    assert m.recall_at_k(ranked, rel, 2) == pytest.approx(1 / 3)
    assert m.recall_at_k(ranked, rel, 5) == pytest.approx(2 / 3)
    # hits at rank 2 and 5: dcg = 1/log2(3) + 1/log2(6); ideal for 3 relevant items in k=5: 1 + 1/log2(3) + 1/2
    dcg = 1 / math.log2(3) + 1 / math.log2(6)
    ideal = 1 + 1 / math.log2(3) + 0.5
    assert m.ndcg_at_k(ranked, rel, 5) == pytest.approx(dcg / ideal)
    assert m.ndcg_at_k([1, 2], {1}, 5) == pytest.approx(1.0)
    assert m.ndcg_at_k([2, 1], {1}, 5) == pytest.approx(1 / math.log2(3))
    assert m.recall_at_k(ranked, set(), 5) == 0.0 and m.hit_at_k(ranked, {9}, 2) == 0.0 and m.hit_at_k(ranked, {9}, 3) == 1.0


def test_bootstrap_interval_covers_the_mean_and_shrinks_with_data() -> None:
    rng = np.random.default_rng(0)
    small = bootstrap = m.bootstrap_ci(rng.random(50))
    big = m.bootstrap_ci(rng.random(5000))
    assert small["lo"] < small["mean"] < small["hi"]
    assert big["hi"] - big["lo"] < small["hi"] - small["lo"] and bootstrap["n"] == 50


def test_paired_bootstrap_detects_a_real_difference_and_not_noise() -> None:
    rng = np.random.default_rng(1)
    a = rng.random(400)
    assert m.paired_bootstrap(a + 0.2, a)["significant"] == 1.0
    assert m.paired_bootstrap(a + rng.normal(0, 0.01, 400), a)["significant"] == 0.0
    with pytest.raises(ValueError):
        m.paired_bootstrap(np.ones(3), np.ones(4))


def test_coverage_diversity_novelty() -> None:
    assert m.coverage([[0, 1], [1, 2]], 10) == pytest.approx(0.3)
    cat = np.array([0, 0, 1, 2])
    assert m.intra_list_diversity([[0, 1]], cat) == 0.0
    assert m.intra_list_diversity([[0, 2, 3]], cat) == 1.0
    assert m.intra_list_diversity([[0, 1, 2]], cat) == pytest.approx(1 - 2 / 6)
    pop = np.array([8.0, 4.0, 2.0, 2.0])  # shares 0.5, 0.25, 0.125, 0.125
    assert m.novelty([[0]], pop) == pytest.approx(1.0) and m.novelty([[2]], pop) == pytest.approx(3.0)
