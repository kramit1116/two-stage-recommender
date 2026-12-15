"""A position-bias simulator with a known truth, to test that the position tower recovers it.

The real logs have no slot, so the claim "position bias is handled" cannot be checked on them. Here the examination curve is
chosen by us: a user looks at slot p with probability e(p) = (1 + p)^-eta and clicks a looked-at item with probability
sigmoid(relevance). The logging policy fills the slots by its own noisy estimate of relevance, so position and relevance are
correlated (the confounding that makes a naive model learn "first slot is good"). Features are noisy copies of the latent user and
item vectors; what the experiment checks is the *curve* and the *ranking of relevance*, not the realism of the features.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PositionSim:
    n_users: int = 400
    n_items: int = 300
    slate: int = 10
    pool: int = 40
    eta: float = 1.0
    policy_noise: float = 1.0
    seed: int = 0


def true_exam(slate: int, eta: float) -> np.ndarray:
    return (1.0 + np.arange(slate)) ** -eta


def simulate(cfg: PositionSim, n_requests: int, random_slots: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Returns (features, events, true relevance probability per row). With `random_slots` the slate order is shuffled, which
    is the unconfounded sample used for evaluation. The latent vectors depend only on `cfg.seed`, so the training log and the
    evaluation log describe the same world."""
    world = np.random.default_rng(cfg.seed)
    u_vec = world.normal(size=(cfg.n_users, 4))
    i_vec = world.normal(size=(cfg.n_items, 4))
    rng = np.random.default_rng(cfg.seed + (7919 if random_slots else 1))
    exam = true_exam(cfg.slate, cfg.eta)
    users = rng.integers(0, cfg.n_users, n_requests)
    rows = []
    for u in users:
        pool = rng.choice(cfg.n_items, cfg.pool, replace=False)
        rel = (i_vec[pool] @ u_vec[u]) * 0.8 - 0.5
        chosen = np.argsort(-(rel + cfg.policy_noise * rng.normal(size=cfg.pool)))[: cfg.slate]
        if random_slots:
            chosen = rng.permutation(chosen)
        for p, j in enumerate(chosen):
            rows.append((u, pool[j], p, rel[j]))
    ev = pd.DataFrame(rows, columns=["user_id", "video_id", "position", "rel_logit"])
    p_rel = 1.0 / (1.0 + np.exp(-ev["rel_logit"].to_numpy()))
    look = rng.random(len(ev)) < exam[ev["position"].to_numpy()]
    click = (look & (rng.random(len(ev)) < p_rel)).astype(int)
    ev["is_click"] = click
    ev["long_view"] = (click & (rng.random(len(ev)) < 0.5)).astype(int)
    u_idx, i_idx = ev["user_id"].to_numpy(), ev["video_id"].to_numpy()
    noise = 0.3 * rng.normal(size=(len(ev), 8))
    feats = np.concatenate([u_vec[u_idx], i_vec[i_idx]], axis=1) + noise
    X = pd.DataFrame(np.concatenate([feats, u_vec[u_idx] * i_vec[i_idx]], axis=1), columns=[f"f{k}" for k in range(12)])
    return X, ev.drop(columns="rel_logit"), p_rel
