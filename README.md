# two-stage-recommender

Retrieval then ranking for short-video recommendation, evaluated on the one public dataset where part of the exposure was
random: KuaiRand-Pure. The point of the project is the evaluation, not a leaderboard number: time splits, a
random-exposure test set, bootstrap intervals, baselines built first, point-in-time features, off-policy estimates, and a
serving stack with latency budgets.

**Status: retrieval, ranking, off-policy estimates and serving are built and measured. The honest result is that the learned
models barely beat popularity.** A neural multi-task ranker and a position-bias simulator were in the design and are not built.

![Candidate inspector at 1440 px, synthetic data](docs/img/inspector-1440.png)

The screenshot is the demo UI running on the synthetic generator (`--synthetic`), not on KuaiRand: the real data is not
downloadable in the session and the demo was not run on it.

## Data and splits

KuaiRand-Pure (downloaded by `make data` from zenodo, md5-checked, never committed; check the licence on the dataset page before reuse). 27,285 users, 7,583 videos.
Splits are by day (`results/real/data_report.json`): train 2022-04-09..18 (1.08 M events), validation 04-19..21,
test_random 04-22..05-08 (1.19 M events where the video was inserted at random, click rate 17.6%), test_standard 05-02..08
(112,755 events from the normal recommender, click rate 44.3%). The two test sets measure different things: `test_random` is
unbiased by the old policy, `test_standard` rewards agreeing with it. The top-50 items of the two sets do not overlap at all.

## Results

Everything below is read from `results/real/` (Kaggle CPU kernel `kaggle/real`, 2026-12-15, commits in each file's
`environment`). Intervals are 95% bootstrap over users.

### Retrieval, recall@50 (higher is better)

| Model | test_random | test_standard |
|---|---|---|
| Popularity | 0.0126 (0.0118 to 0.0135) | 0.143 |
| Item-item | 0.0134 (0.0125 to 0.0142) | 0.184 |
| ALS | 0.0133 (0.0124 to 0.0142) | 0.202 |
| Two-tower, no logQ | 0.0126 (0.0117 to 0.0135) | 0.092 |
| Two-tower, logQ correction | 0.0141 (0.0132 to 0.0151) | 0.195 |

- The logQ correction helps: on test_random, logQ minus plain two-tower is +0.0015 recall@50 (paired interval 0.0004 to 0.0026,
  significant). Against popularity the two-tower with logQ is ahead by 0.0015 on the point estimates, but the intervals overlap,
  and the paired gaps of item-item and ALS to popularity (+0.0008, +0.0007) include zero. So the real gain over simple
  baselines on random exposure is small and not clearly established; this is reported as it is, not as a win.
- On `test_standard` the logQ model reaches 0.195 against 0.092 without it, close to ALS (0.202). That test rewards agreeing with
  the old policy, so it says less about quality.
- Recall is low everywhere because a user's random-exposure positives are few and the catalogue is 7.5k items.

### End to end (retrieval candidates, then LightGBM), test_random, 3,000 users, recall@50

| System | recall@50 | ndcg@10 |
|---|---|---|
| Popularity | 0.0112 | 0.0027 |
| ALS | 0.0151 | 0.0027 |
| Candidates, LightGBM binary | 0.0125 | 0.0026 |
| Candidates, LightGBM binary with exposure weights | 0.0112 | 0.0023 |
| Candidates, LightGBM lambdarank | 0.0127 | 0.0029 |
| Candidates, LightGBM lambdarank with exposure weights | 0.0122 | 0.0025 |

The candidate generator reaches only 4.25% recall over the union of sources at 100 per source, and the rankers do not
beat ALS. The ranker is not the bottleneck: the features it sees are mostly counts and the context `tab`
(`feature_importance_top10` in `results/real/ranking.json`: `tab` carries 50% of the gain).
Per-impression AUC of the binary ranker is 0.683 on test_random and 0.753 on test_standard; lambdarank is worse in AUC
(0.569) but better in per-user AUC (0.583 vs 0.570), which is what ranking needs. These are AUC on impressions the logging
policy chose to show, so they are not comparable with recall above.

### Off-policy estimate of a top-10 slate (replay on random logs)

Click value of the top-10 slate, estimated only on the users whose logged random video falls inside the slate:

| Policy | click value | matches |
|---|---|---|
| Popularity | 0.445 (0.367 to 0.534) | 146 |
| ALS | 0.529 (0.405 to 0.644) | 68 |
| LightGBM binary | 0.341 (0.276 to 0.411) | 185 |
| LightGBM binary, exposure weights | 0.365 (0.289 to 0.438) | 167 |
| LightGBM lambdarank | 0.356 (0.277 to 0.429) | 180 |

Read with care: each row is estimated on a different, small set of matches, the intervals overlap, and the replay estimate is
conditional on the logged video being in the slate. It does not show that popularity beats the rankers; it shows that this
data cannot separate the policies. The logging propensity is 1 / pool size only for the random-exposure rows
(`src/tsr/offpolicy.py` explains the assumption); IPS on the first slot is far noisier (match counts of 6 to 25).

### Index and serving

- HNSW on the real 7,583 items: recall vs exact 0.998 at ef=100, p50 0.10 ms (`results/real/retrieval.json`). On a
  **synthetic** one-million-item catalogue (32 dimensions, not real embeddings): recall 0.954 at ef=128 with p50 0.27 ms,
  0.990 at ef=256 (`results/real/index_bench_1m.json`).
- Serving on synthetic data, one process (`results/serve_bench_synthetic.json`): 122 requests/s with one thread, total p95 10.6 ms.
  Four threads in one process were slower (76 requests/s, 596 of 600 responses hit a stage budget and degraded): the path is
  Python-bound. Several worker processes were not measured. No real-data serving numbers exist.

## Quickstart

```
make install                 # numpy, pandas, torch, lightgbm, hnswlib, fastapi, dev tools
make check                   # ruff, mypy --strict, pytest (synthetic data, CPU)
python -m tsr.cli baselines --synthetic --out /tmp/baselines.json
python -m tsr.serve --synthetic          # demo UI and API on http://127.0.0.1:8000
make data                    # KuaiRand-Pure then drop --synthetic from the commands above
```

The real-data numbers come from `kaggle/real/run.py`, which runs `download`, `report`, `baselines`, `retrieval` and `ranking`.

## Architecture

```
request -> cache -> candidates (two-tower + HNSW, item-item, ALS, popularity; rank fusion)
        -> ranking (LightGBM, point-in-time features) -> rerank/dedupe -> response
 each stage has a time budget; a stage that misses it is skipped and the response is marked degraded
 new users: popularity + category fallback; index hot swap without dropping requests
```

Modules: `tsr.data` (split), `tsr.features` (point-in-time), `tsr.two_tower`, `tsr.index`, `tsr.ranker`, `tsr.offpolicy`,
`tsr.serve_core` / `serve_app` (stages, FastAPI, metrics, JSON logs). Design and rejected options: `docs/design.md`.
Bias and what random exposure fixes: `docs/bias.md`.

## Limitations

- One dataset, one seed per model, 3,000 evaluation users for the end-to-end and off-policy rows.
- Two-tower margin over popularity is small; ranking does not improve recall over the candidates. No claim of a good recommender.
- Position bias is not measured: the data has no slot positions. The multi-task neural ranker with a bias tower and a position-bias
  simulator from the design are not built; the exposure weights are a stand-in propensity, not a logged one.
- The million-item index benchmark uses random vectors.
- Throughput was measured on synthetic data only, single process.
- The demo screenshots are from synthetic data.

MIT licence, Amit Kumar Verma.
