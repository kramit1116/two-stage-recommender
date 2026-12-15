"""Two-tower retrieval model with a logQ-corrected sampled softmax.

user tower: embeddings of the user's categorical features plus an attention pooling over the item ids of their recent positive
history, then an MLP. item tower: embeddings of item id and categorical features, then an MLP. Both outputs are L2-normalised;
the score is the dot product divided by a temperature.

Training uses the other items of the batch as negatives. An item appears as a negative in proportion to how often it is a positive
in the data, so plain in-batch softmax pushes popular items down too hard. The correction (Yi et al., 2019) subtracts log q_j from
the logit of item j, q_j being the probability of drawing item j into the batch. `logq=False` switches it off (the ablation).
A share of uniformly drawn items can be added as extra negatives (mixed negatives); their q is 1 / n_items.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from tsr import encode


@dataclass
class TowerConfig:
    dim: int = 32
    hist_len: int = 20
    id_dim: int = 32
    feat_dim: int = 8
    hidden: int = 64
    temperature: float = 0.1
    learn_temperature: bool = True
    lr: float = 3e-3
    batch: int = 1024
    epochs: int = 8
    logq: bool = True
    n_uniform: int = 128  # extra uniformly sampled negatives per batch; 0 for in-batch only
    weight_decay: float = 1e-6
    seed: int = 0
    patience: int = 2
    extra: dict[str, Any] = field(default_factory=dict)


class ItemTower(nn.Module):
    def __init__(self, n_items: int, card: list[int], cfg: TowerConfig) -> None:
        super().__init__()
        self.id = nn.Embedding(n_items, cfg.id_dim)
        self.feat = nn.ModuleList(nn.Embedding(c, cfg.feat_dim) for c in card)
        self.mlp = nn.Sequential(nn.Linear(cfg.id_dim + cfg.feat_dim * len(card), cfg.hidden), nn.ReLU(), nn.Linear(cfg.hidden, cfg.dim))

    def forward(self, ids: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        parts = [self.id(ids)] + [emb(x[:, i]) for i, emb in enumerate(self.feat)]
        return F.normalize(self.mlp(torch.cat(parts, dim=-1)), dim=-1)


class UserTower(nn.Module):
    def __init__(self, n_items: int, card: list[int], cfg: TowerConfig) -> None:
        super().__init__()
        self.feat = nn.ModuleList(nn.Embedding(c, cfg.feat_dim) for c in card)
        self.hist = nn.Embedding(n_items + 1, cfg.id_dim, padding_idx=n_items)  # separate table: history items are inputs, not targets
        self.att = nn.Linear(cfg.id_dim, 1)
        self.pad = n_items
        self.mlp = nn.Sequential(nn.Linear(cfg.id_dim + cfg.feat_dim * len(card), cfg.hidden), nn.ReLU(), nn.Linear(cfg.hidden, cfg.dim))

    def forward(self, x: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        e = self.hist(hist)  # (B, L, d)
        w = self.att(torch.tanh(e)).squeeze(-1).masked_fill(hist == self.pad, -1e9)
        a = torch.softmax(w, dim=1) * (hist != self.pad).any(dim=1, keepdim=True)  # a user with no history pools to zeros
        pooled = (a.unsqueeze(-1) * e).sum(dim=1)
        parts = [pooled] + [emb(x[:, i]) for i, emb in enumerate(self.feat)]
        return F.normalize(self.mlp(torch.cat(parts, dim=-1)), dim=-1)


class TwoTower(nn.Module):
    def __init__(self, enc: encode.Encoded, n_items: int, cfg: TowerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.user = UserTower(n_items, enc.user_card, cfg)
        self.item = ItemTower(n_items, enc.item_card, cfg)
        self.log_inv_temp = nn.Parameter(torch.tensor(math.log(1.0 / cfg.temperature)), requires_grad=cfg.learn_temperature)

    @property
    def inv_temp(self) -> torch.Tensor:
        return self.log_inv_temp.exp().clamp(max=100.0)


def build_examples(logs: pd.DataFrame, n_items: int, hist_len: int, positive: str = "is_click") -> dict[str, np.ndarray]:
    """One example per positive event: user, target item, and the user's previous positive items (padded with `n_items`)."""
    pos = logs[logs[positive] == 1].sort_values(["user_id", "time_ms"], kind="stable")
    users, items = pos["user_id"].to_numpy(), pos["video_id"].to_numpy()
    n = len(pos)
    hist = np.full((n, hist_len), n_items, dtype=np.int64)
    start = np.r_[0, np.flatnonzero(users[1:] != users[:-1]) + 1]
    first_of = np.repeat(start, np.diff(np.r_[start, n]))  # index where each row's user begins
    pos_in_user = np.arange(n) - first_of
    for lag in range(1, hist_len + 1):  # column hist_len - lag holds the item `lag` events before
        ok = pos_in_user >= lag
        hist[ok, hist_len - lag] = items[np.flatnonzero(ok) - lag]
    return {"user": users.astype(np.int64), "item": items.astype(np.int64), "hist": hist}


def user_histories(logs: pd.DataFrame, n_users: int, n_items: int, hist_len: int, positive: str = "is_click") -> np.ndarray:
    """The last `hist_len` positive items of every user in `logs`, oldest first, padded with `n_items` on the left."""
    pos = logs[logs[positive] == 1].sort_values(["user_id", "time_ms"], kind="stable")
    out = np.full((n_users, hist_len), n_items, dtype=np.int64)
    users, items = pos["user_id"].to_numpy(), pos["video_id"].to_numpy()
    for u, grp in pd.Series(items).groupby(users):
        h = grp.to_numpy()[-hist_len:]
        out[int(u), hist_len - len(h) :] = h  # type: ignore[call-overload]
    return out


def item_frequencies(items: np.ndarray, n_items: int) -> np.ndarray:
    """Sampling probability q_j of each item as a batch member: its share of the training positives, with add-one smoothing."""
    counts = np.bincount(items, minlength=n_items).astype(float) + 1.0
    return counts / counts.sum()


def sampled_softmax_loss(
    u: torch.Tensor, v_pos: torch.Tensor, items: torch.Tensor, inv_temp: torch.Tensor, log_q: torch.Tensor | None,
    v_extra: torch.Tensor | None = None, extra_items: torch.Tensor | None = None, extra_log_q: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cross entropy of each user against the batch's items (and the extra uniform ones); the diagonal is the positive.

    Another row's item equal to this row's own positive is masked out (a false negative), not treated as a negative.
    """
    logits = inv_temp * (u @ v_pos.T)  # (B, B)
    cand = items
    if log_q is not None:
        logits = logits - log_q.unsqueeze(0)
    if v_extra is not None and extra_items is not None:
        extra = inv_temp * (u @ v_extra.T)
        if extra_log_q is not None:
            extra = extra - extra_log_q.unsqueeze(0)
        logits = torch.cat([logits, extra], dim=1)
        cand = torch.cat([items, extra_items])
    same = items.unsqueeze(1) == cand.unsqueeze(0)
    diag = torch.zeros_like(same)
    diag[torch.arange(len(items)), torch.arange(len(items))] = True
    logits = logits.masked_fill(same & ~diag, -1e9)
    return F.cross_entropy(logits, torch.arange(len(items), device=u.device))


class Retriever:
    """A trained two-tower model plus what is needed to score: encoded features and the user histories to use."""

    def __init__(self, model: TwoTower, enc: encode.Encoded, n_items: int, histories: np.ndarray) -> None:
        self.model, self.enc, self.n_items, self.histories = model, enc, n_items, histories
        self._items: np.ndarray | None = None

    @torch.no_grad()
    def item_embeddings(self) -> np.ndarray:
        self.model.eval()
        ids = torch.arange(self.n_items)
        out = self.model.item(ids, torch.from_numpy(self.enc.item_x))
        self._items = np.asarray(out.numpy())
        return self._items

    @torch.no_grad()
    def user_embeddings(self, users: np.ndarray) -> np.ndarray:
        self.model.eval()
        x = torch.from_numpy(self.enc.user_x[users])
        h = torch.from_numpy(self.histories[users])
        return np.asarray(self.model.user(x, h).numpy())

    def score(self, users: np.ndarray) -> np.ndarray:
        items = self._items if self._items is not None else self.item_embeddings()
        out: np.ndarray = self.user_embeddings(users) @ items.T
        return out


def train(
    train_logs: pd.DataFrame, val_logs: pd.DataFrame, enc: encode.Encoded, n_users: int, n_items: int, cfg: TowerConfig,
    log: Any = None,
) -> tuple[Retriever, list[dict[str, float]]]:
    """Train on `train_logs`; after each epoch measure Recall@50 on `val_logs` and keep the best epoch's weights."""
    from tsr import evaluate

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    ex = build_examples(train_logs, n_items, cfg.hist_len)
    n = len(ex["user"])
    if n == 0:
        raise ValueError("no positive training events")
    q = item_frequencies(ex["item"], n_items)
    log_q = torch.from_numpy(np.log(q)).float()
    model = TwoTower(enc, n_items, cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    ux, ix = torch.from_numpy(enc.user_x), torch.from_numpy(enc.item_x)
    val_hist = user_histories(train_logs, n_users, n_items, cfg.hist_len)
    best: dict[str, torch.Tensor] | None = None
    best_score, bad, history = -1.0, 0, []
    uniform_log_q = math.log(1.0 / n_items)
    for epoch in range(cfg.epochs):
        model.train()
        t0 = time.time()
        order = rng.permutation(n)
        total, batches = 0.0, 0
        for start in range(0, n - cfg.batch + 1, cfg.batch):
            b = order[start : start + cfg.batch]
            users, items = torch.from_numpy(ex["user"][b]), torch.from_numpy(ex["item"][b])
            u = model.user(ux[users], torch.from_numpy(ex["hist"][b]))
            v = model.item(items, ix[items])
            extra_items = extra_v = extra_q = None
            if cfg.n_uniform:
                extra_items = torch.from_numpy(rng.integers(0, n_items, cfg.n_uniform))
                extra_v = model.item(extra_items, ix[extra_items])
                extra_q = torch.full((cfg.n_uniform,), uniform_log_q)
            loss = sampled_softmax_loss(
                u, v, items, model.inv_temp, log_q[items] if cfg.logq else None, extra_v, extra_items, extra_q if cfg.logq else None
            )
            opt.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            opt.step()
            total += float(loss.detach())
            batches += 1
        retr = Retriever(model, enc, n_items, val_hist)
        ev = evaluate.run(retr.score, val_logs, train_logs, n_items, ks=(50,))
        score = float(ev.per_user["recall@50"].mean()) if len(ev.users) else 0.0
        rec = {"epoch": epoch, "loss": total / max(1, batches), "val_recall@50": score, "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        if log:
            log(rec)
        if score > best_score:
            best_score, bad = score, 0
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best is not None:
        model.load_state_dict(best)
    return Retriever(model, enc, n_items, val_hist), history
