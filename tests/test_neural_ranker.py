import numpy as np
from sklearn.metrics import roc_auc_score

from tsr import position
from tsr.neural_ranker import NeuralConfig, NeuralRanker


def fit(positional: bool, seed: int = 0):
    cfg = position.PositionSim(eta=1.0, seed=seed)
    X, ev, _ = position.simulate(cfg, 6000)
    Xv, evv, _ = position.simulate(position.PositionSim(eta=1.0, seed=seed), 1500)
    if not positional:
        ev, evv = ev.drop(columns="position"), evv.drop(columns="position")
    r = NeuralRanker(NeuralConfig(epochs=40, hidden=32, lr=5e-3, seed=seed)).fit(X, ev, Xv, evv)
    return r, cfg


def test_position_tower_recovers_the_true_examination_curve() -> None:
    r, cfg = fit(True)
    curve, truth = r.exam_curve(), position.true_exam(cfg.slate, cfg.eta)
    assert curve is not None
    assert np.abs(curve[: cfg.slate] - truth).max() < 0.2  # relative to slot 0, the curve 1, 1/2, 1/3, ... is found
    assert curve[1] > curve[4] > curve[9]


def test_ranking_by_relevance_is_better_with_the_tower_than_without_it() -> None:
    cfg = position.PositionSim(eta=1.0)
    Xt, evt, p_rel = position.simulate(cfg, 3000, random_slots=True)  # slots shuffled: no confounding in the evaluation sample
    with_tower, _ = fit(True)
    without, _ = fit(False)
    truth = (p_rel > np.median(p_rel)).astype(int)  # which half of the shown items is truly more relevant
    auc_with = roc_auc_score(truth, with_tower.score(Xt))
    auc_without = roc_auc_score(truth, without.score(Xt))
    assert auc_with > auc_without + 0.01 and auc_with > 0.8, (auc_with, auc_without)


def test_both_objectives_are_scored_and_without_position_there_is_no_curve() -> None:
    r, _ = fit(False)
    X, _, _ = position.simulate(position.PositionSim(), 200, random_slots=True)
    assert r.exam_curve() is None
    a, b = r.score(X), r.score(X, "long_view")
    assert a.shape == b.shape == (len(X),) and not np.allclose(a, b)
