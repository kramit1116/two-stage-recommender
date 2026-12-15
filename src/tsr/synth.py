"""A synthetic stand-in with the schema of KuaiRand-Pure, including random exposure and a planted popularity skew.

It exists so that every code path runs without the real data (tests, CI, the demo). Its numbers say nothing about the
real dataset. What it plants on purpose, so tests can check that the code finds it:

- users and videos have latent taste vectors; a click depends on their dot product (so personalisation helps);
- video popularity is heavy-tailed, and the standard policy shows popular videos and well-matching videos more often
  (so logs from the policy are biased towards what the policy believed, and popularity is a strong baseline there);
- the random-exposure log shows a video drawn uniformly from the pool (so it is unbiased and its propensity is 1/N);
- the presentation context `tab` shifts the click probability independently of the video (a bias for the bias tower).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tsr.schema import LOG_COLUMNS

DIM = 8
N_TABS = 4
TAB_EFFECT = np.array([0.0, 0.5, -0.4, 0.9])  # added to the click logit by presentation context


@dataclass(frozen=True)
class SynthConfig:
    n_users: int = 600
    n_videos: int = 300
    days_early: int = 14  # standard logs, first period (train and validation)
    days_late: int = 7  # standard logs and random logs of the same dates (test period)
    events_per_user_day: float = 4.0
    random_share: float = 0.15  # share of late-period events that are random exposures
    seed: int = 0
    first_date: int = 20220408  # 8 April 2022, as in KuaiRand-Pure


@dataclass
class SynthData:
    users: pd.DataFrame
    videos: pd.DataFrame
    standard_early: pd.DataFrame
    standard_late: pd.DataFrame
    random: pd.DataFrame
    truth: dict[str, np.ndarray]  # latent factors and popularity, for tests and the simulator


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _date(first: int, offset: int) -> int:
    ts = pd.Timestamp(str(first)) + pd.Timedelta(days=offset)
    return int(ts.strftime("%Y%m%d"))


def generate(cfg: SynthConfig | None = None) -> SynthData:
    cfg = cfg or SynthConfig()
    rng = np.random.default_rng(cfg.seed)
    uf = rng.normal(0, 1, (cfg.n_users, DIM)) / np.sqrt(DIM) * 2.0
    vf = rng.normal(0, 1, (cfg.n_videos, DIM)) / np.sqrt(DIM) * 2.0
    pop = rng.zipf(1.6, cfg.n_videos).astype(float)
    pop = np.minimum(pop, 200.0)
    pop /= pop.sum()  # heavy-tailed exposure weight
    quality = rng.normal(0, 0.5, cfg.n_videos)

    users = pd.DataFrame(
        {
            "user_id": np.arange(cfg.n_users),
            "user_active_degree": rng.integers(0, 4, cfg.n_users),
            "is_live_streamer": (rng.random(cfg.n_users) < 0.02).astype(int),
            "is_video_author": (rng.random(cfg.n_users) < 0.05).astype(int),
            "follow_user_num_range": rng.integers(0, 6, cfg.n_users),
            "fans_user_num_range": rng.integers(0, 6, cfg.n_users),
            "friend_user_num_range": rng.integers(0, 5, cfg.n_users),
            "register_days_range": rng.integers(0, 7, cfg.n_users),
            "onehot_feat0": rng.integers(0, 3, cfg.n_users),
            "onehot_feat1": rng.integers(0, 8, cfg.n_users),
            "onehot_feat2": rng.integers(0, 20, cfg.n_users),
            "onehot_feat3": rng.integers(0, 5, cfg.n_users),
        }
    )
    tag = rng.integers(0, 12, cfg.n_videos)
    upload_offset = rng.integers(-300, cfg.days_early + cfg.days_late, cfg.n_videos)  # days relative to the first log date
    videos = pd.DataFrame(
        {
            "video_id": np.arange(cfg.n_videos),
            "author_id": rng.integers(0, max(10, cfg.n_videos // 5), cfg.n_videos),
            "video_type": rng.integers(0, 3, cfg.n_videos),
            "upload_dt": [_date(cfg.first_date, int(o)) for o in upload_offset],
            "video_duration": rng.integers(5_000, 120_000, cfg.n_videos),
            "tag": tag,
            "music_type": rng.integers(0, 5, cfg.n_videos),
        }
    )
    # a video does not exist before its upload date; early uploads are all before the data starts
    first_seen_day = np.maximum(0, upload_offset)
    dur = videos["video_duration"].to_numpy()

    def affinity(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        out: np.ndarray = np.einsum("ij,ij->i", uf[u], vf[v])
        return out

    def make(days: range, share_random: float, policy_strength: float, rand_only: bool) -> pd.DataFrame:
        rows = []
        for day in days:
            n_ev = rng.poisson(cfg.events_per_user_day, cfg.n_users)
            users_ev = np.repeat(np.arange(cfg.n_users), n_ev)
            if len(users_ev) == 0:
                continue
            avail = first_seen_day <= day
            for chunk_users in np.array_split(users_ev, max(1, len(users_ev) // 4000)):
                n = len(chunk_users)
                if rand_only:
                    v = rng.choice(np.flatnonzero(avail), n)
                    is_rand = np.ones(n, dtype=int)
                else:
                    # the policy: a candidate sample, then a pick that prefers popular and well-matching videos
                    cand = rng.choice(np.flatnonzero(avail), (n, 6))
                    score = policy_strength * np.einsum("nd,nkd->nk", uf[chunk_users], vf[cand]) + 3.0 * np.log(pop[cand] * cfg.n_videos + 1e-9)
                    pick = np.argmax(score + rng.gumbel(size=score.shape), axis=1)
                    v = cand[np.arange(n), pick]
                    is_rand = np.zeros(n, dtype=int)
                tab = rng.integers(0, N_TABS, n)
                logit = -2.2 + 1.0 * affinity(chunk_users, v) + quality[v] + TAB_EFFECT[tab]
                click = (rng.random(n) < _sigmoid(logit)).astype(int)
                frac = np.clip(rng.beta(2, 2, n) + 0.3 * click, 0, 1.6)
                play = (frac * dur[v]).astype(int)
                long_view = ((click == 1) & (frac > 0.8)).astype(int)
                like = ((long_view == 1) & (rng.random(n) < _sigmoid(-1.0 + affinity(chunk_users, v)))).astype(int)
                sec = rng.integers(0, 86_400, n)
                hour_min = (sec // 3600) * 100 + (sec % 3600) // 60
                base = pd.Timestamp(str(_date(cfg.first_date, day))).value // 1_000_000
                zeros = np.zeros(n, dtype=int)
                rows.append(
                    pd.DataFrame(
                        {
                            "user_id": chunk_users, "video_id": v, "date": _date(cfg.first_date, day), "hourmin": hour_min,
                            "time_ms": base + sec * 1000, "is_click": click, "is_like": like,
                            "is_follow": ((like == 1) & (rng.random(n) < 0.05)).astype(int), "is_comment": zeros,
                            "is_forward": zeros, "is_hate": ((click == 0) & (rng.random(n) < 0.002)).astype(int),
                            "long_view": long_view, "play_time_ms": play, "duration_ms": dur[v], "profile_stay_time": zeros,
                            "comment_stay_time": zeros, "is_profile_enter": zeros, "is_rand": is_rand, "tab": tab,
                        }
                    )
                )
        out = pd.concat(rows, ignore_index=True)[LOG_COLUMNS] if rows else pd.DataFrame(columns=LOG_COLUMNS)
        return out.sort_values("time_ms", kind="stable").reset_index(drop=True)

    early = make(range(0, cfg.days_early), 0.0, 1.0, rand_only=False)
    late_days = range(cfg.days_early, cfg.days_early + cfg.days_late)
    late = make(late_days, 0.0, 1.0, rand_only=False)
    rand_cfg_events = cfg.events_per_user_day * cfg.random_share / max(1e-9, 1 - cfg.random_share)
    saved = cfg.events_per_user_day
    object.__setattr__(cfg, "events_per_user_day", rand_cfg_events)
    try:
        rnd = make(late_days, 1.0, 1.0, rand_only=True)
    finally:
        object.__setattr__(cfg, "events_per_user_day", saved)
    truth = {"user_factors": uf, "video_factors": vf, "popularity": pop, "quality": quality}
    return SynthData(users, videos, early, late, rnd, truth)
