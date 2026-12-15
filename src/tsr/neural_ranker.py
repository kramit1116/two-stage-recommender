"""A small neural ranker with several objectives and an optional position-bias tower.

Same input as the LightGBM ranker (the point-in-time feature frame of `tsr.ranker.FeatureBuilder`). Categorical columns get
embeddings, numeric columns are log-scaled and standardised, then a shared MLP feeds one head per objective (click, long view).

Position bias. If the training events carry a `position` column, the click probability is modelled as
P(click) = P(relevant | features) * P(examined | position), the position-based model: the first factor is the relevance head, the
second a tower that sees only the slot. Both are learned together from clicks, and only the relevance head is used to rank, so a
slot that was seen more often no longer looks more relevant. The factors are identified only up to a constant (the product is
what is observed), so the examination curve is reported relative to slot 0. The KuaiRand logs have no slot, so on the real data
this tower is off; `tsr.position` tests it on a simulation whose true curve is known.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from tsr.ranker import CATEGORICAL

OBJECTIVES = ("is_click", "long_view")


@dataclass
class NeuralConfig:
    hidden: int = 64
    emb: int = 6
    lr: float = 3e-3
    epochs: int = 12
    batch: int = 2048
    weight_decay: float = 1e-5
    long_view_weight: float = 0.5
    max_positions: int = 50
    patience: int = 3
    seed: int = 0


class _Net(nn.Module):
    def __init__(self, vocab: list[int], n_num: int, cfg: NeuralConfig, positional: bool) -> None:
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(v, cfg.emb) for v in vocab)
        d = len(vocab) * cfg.emb + n_num
        self.body = nn.Sequential(nn.Linear(d, cfg.hidden), nn.ReLU(), nn.Linear(cfg.hidden, cfg.hidden), nn.ReLU())
        self.heads = nn.ModuleList(nn.Linear(cfg.hidden, 1) for _ in OBJECTIVES)
        self.exam = nn.Embedding(cfg.max_positions, 1) if positional else None
        if self.exam is not None:
            nn.init.constant_(self.exam.weight, 2.0)  # start from "every slot is examined with probability 0.88"

    def forward(self, cat: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        z = torch.cat([e(cat[:, j]) for j, e in enumerate(self.embs)] + [num], dim=1)
        h = self.body(z)
        out: torch.Tensor = torch.cat([head(h) for head in self.heads], dim=1)  # relevance logits, one column per objective
        return out


class NeuralRanker:
    """Same interface as `tsr.ranker.Ranker` (`fit`, `score`), plus `exam_curve`."""

    def __init__(self, cfg: NeuralConfig | None = None) -> None:
        self.cfg = cfg or NeuralConfig()
        self.net: _Net | None = None
        self.columns: list[str] = []
        self.cat_cols: list[str] = []
        self.num_cols: list[str] = []
        self.vocab: list[int] = []
        self.mu = np.zeros(0)
        self.sd = np.ones(0)
        self.history: list[dict[str, float]] = []
        self.best_epoch = 0

    # -- input handling
    def _prepare(self, X: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
        cols = [np.clip(X[c].to_numpy().astype(np.int64) + 1, 0, v - 1) for c, v in zip(self.cat_cols, self.vocab, strict=True)]
        cat = np.stack(cols, axis=1) if cols else np.zeros((len(X), 0), dtype=np.int64)
        num = X[self.num_cols].to_numpy(dtype=np.float64)
        num = np.sign(num) * np.log1p(np.abs(num))
        num = np.nan_to_num((num - self.mu) / self.sd)
        return torch.from_numpy(cat), torch.from_numpy(num.astype(np.float32))

    def fit(
        self, X: pd.DataFrame, events: pd.DataFrame, X_val: pd.DataFrame, events_val: pd.DataFrame, weights: np.ndarray | None = None,
    ) -> NeuralRanker:
        c = self.cfg
        torch.manual_seed(c.seed)
        self.columns = list(X.columns)
        self.cat_cols = [k for k in CATEGORICAL if k in X.columns]
        self.num_cols = [k for k in X.columns if k not in self.cat_cols]
        self.vocab = [int(X[k].max()) + 3 for k in self.cat_cols]
        raw = X[self.num_cols].to_numpy(dtype=np.float64)
        raw = np.sign(raw) * np.log1p(np.abs(raw))
        self.mu, self.sd = np.nanmean(raw, axis=0), np.nanstd(raw, axis=0) + 1e-6
        positional = "position" in events.columns
        net = _Net(self.vocab, len(self.num_cols), c, positional)
        opt = torch.optim.Adam(net.parameters(), lr=c.lr, weight_decay=c.weight_decay)
        cat, num = self._prepare(X)
        cat_v, num_v = self._prepare(X_val)
        y = torch.tensor(events[list(OBJECTIVES)].to_numpy(dtype=np.float32))
        y_v = torch.tensor(events_val[list(OBJECTIVES)].to_numpy(dtype=np.float32))
        pos = torch.tensor(np.clip(events["position"].to_numpy(), 0, c.max_positions - 1)) if positional else None
        pos_v = torch.tensor(np.clip(events_val["position"].to_numpy(), 0, c.max_positions - 1)) if positional else None
        w = None if weights is None else torch.tensor(weights, dtype=torch.float32)
        lw = torch.tensor([1.0, c.long_view_weight])
        best, bad, best_state = float("inf"), 0, None
        gen = torch.Generator().manual_seed(c.seed)
        for epoch in range(c.epochs):
            net.train()
            order = torch.randperm(len(y), generator=gen)
            for s in range(0, len(order), c.batch):
                b = order[s : s + c.batch]
                loss = self._loss(net, cat[b], num[b], y[b], None if pos is None else pos[b], lw, None if w is None else w[b])
                opt.zero_grad()
                loss.backward()  # type: ignore[no-untyped-call]
                opt.step()
            net.eval()
            with torch.no_grad():
                val = float(self._loss(net, cat_v, num_v, y_v, pos_v, lw, None))
            self.history.append({"epoch": epoch, "val_loss": round(val, 5)})
            if val < best - 1e-5:
                best, bad, best_state, self.best_epoch = val, 0, {k: v.clone() for k, v in net.state_dict().items()}, epoch
            else:
                bad += 1
                if bad >= c.patience:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self.net = net
        return self

    @staticmethod
    def _loss(
        net: _Net, cat: torch.Tensor, num: torch.Tensor, y: torch.Tensor, pos: torch.Tensor | None, lw: torch.Tensor, w: torch.Tensor | None,
    ) -> torch.Tensor:
        logits = net(cat, num)
        p = torch.sigmoid(logits)
        if net.exam is not None and pos is not None:
            p = p * torch.sigmoid(net.exam(pos))  # P(click) = P(relevant) * P(examined | slot), both objectives are seen only if examined
        p = p.clamp(1e-6, 1 - 1e-6)
        per = F.binary_cross_entropy(p, y, reduction="none")
        if w is not None:
            per = per * w[:, None]
        return (per * lw).sum(dim=1).mean()

    # -- use
    def score(self, X: pd.DataFrame, objective: str = "is_click") -> np.ndarray:
        """Relevance score for ranking: the logit of the chosen head, with the position factor left out."""
        assert self.net is not None, "fit first"
        cat, num = self._prepare(X[self.columns])
        with torch.no_grad():
            out = self.net(cat, num)
        return np.asarray(out[:, OBJECTIVES.index(objective)].numpy(), dtype=np.float64)

    def exam_curve(self) -> np.ndarray | None:
        """P(examined | slot) relative to slot 0 (the product with relevance is all the data identifies)."""
        if self.net is None or self.net.exam is None:
            return None
        with torch.no_grad():
            e = torch.sigmoid(self.net.exam.weight[:, 0]).numpy().astype(np.float64)
        return np.asarray(e / e[0])

    def importance(self) -> dict[str, Any]:
        return {}
