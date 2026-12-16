# Design

Status: written before any code (2026-12-14). The build updates it when a decision changes, and section 10
records what failed.

## 1. The problem

Large platforms cannot score every item for every request. They first retrieve a few hundred candidates
cheaply, then rank those with a richer model, within a latency budget. Both stages are easy to get subtly
wrong: retrieval models trained with in-batch negatives over-penalise popular items; logged feedback only covers
what the old system chose to show; offline metrics on random splits leak the future.

This project builds that two-stage system on a public dataset, compares it honestly with simple baselines,
evaluates it with time splits, confidence intervals and slices, estimates how it would do in an A/B test from
logged random-exposure data, and serves it with a per-stage latency budget.

Fixed assumptions:

- Public data only, with its licence recorded. CPU is enough for the main dataset; Kaggle runs the real-data
  jobs because the sandboxed development environment cannot download it (section 3.1).
- The neural models must beat the baselines or the README says they do not.
- Single-machine serving; scaling is described, not built.

## 2. Dataset

**KuaiRand-Pure** (short-video recommendation logs from Kuaishou, CC BY-SA 4.0, zenodo record 10439422, with an
md5 checksum): 27,285 users, 7,551 candidate videos, about 1.4 million interactions over a month, with user and
video features and twelve feedback signals (click/valid play, long view, like, follow, comment, forward, hate,
play time ...).

Why this one: it contains **random-exposure logs** (`is_rand = 1`): for some requests the platform showed a
video drawn at random from the candidate pool instead of the recommendation policy's choice. That gives an
unbiased test set and a known logging propensity, which makes an honest off-policy estimate possible. Rejected:
MovieLens (no exposure information, ratings not clicks, licence forbids redistribution), MIND (non-commercial
research licence, no random exposure), ContentWise Impressions (has positions but a non-commercial licence),
KuaiRand-27K/1K (tens of GB; the Pure subset keeps exactly the pool that had random exposure).

What it lacks, stated plainly: **slot positions**. It has the presentation context (`tab`, the screen where the
video was shown) but not the rank in a list. So position bias is handled in two parts (section 3.4).

## 3. Architecture

```
 data: download (md5) -> parquet -> time split -> features (point in time)
 offline:
   baselines: popularity | item-item | matrix factorisation
   retrieval: two-tower (PyTorch) -> item embeddings -> HNSW index (recall vs exact)
   ranking:   LightGBM -> multi-task neural ranker (click, long view, like) with a bias tower
   evaluation: Recall@K, nDCG@K, CIs, slices, coverage, diversity; off-policy estimate on random logs;
               simulator with a known position-bias click model
 serving (FastAPI):
   request -> [cache] -> candidates (ANN + item-item + popularity; cold-start path)
           -> features (in-memory store) -> rank -> light re-rank (diversity) -> response with reasons
   per-stage budget and fallbacks; index hot swap; metrics per stage
 demo UI: pick a user, see the list and why each item was chosen
```

### 3.1 Running without the data locally

The development environment's network policy blocks the dataset host. On any normal machine `make data` downloads KuaiRand-Pure
and the whole pipeline runs on CPU. Real-data training and evaluation run in a Kaggle CPU kernel
(GPU only if the two-tower training needs it) through `jobs/`, and return metrics files and small artefacts
(item embeddings are about 2 MB). Tests and CI use a synthetic generator with the same schema, including random
exposure and a planted popularity skew, so every code path runs without the data. Data and weights are never
committed.

### 3.2 Splits and evaluation

- **Time split:** the standard (policy-driven) logs from the first two weeks are split by time into train and
  validation; the random-exposure logs that follow are the main test set, and the last days of standard logs a
  second test set. Exact dates are fixed in M1 and recorded.
- **Point in time:** every feature for an interaction is computed only from events before its timestamp (user
  history, item counts); a test compares a few hand-computed rows.
- **Metrics:** Recall@K and nDCG@K (K = 10, 50, and 200 for retrieval), with bootstrap 95 % intervals over users,
  paired for model differences. Slices: new users (few events before the cut-off), new items (no training events),
  heavy users, popular vs tail items. Catalogue coverage, intra-list diversity (by category) and novelty.
- **Offline A/B estimate:** on random-exposure logs the logging policy is uniform over the pool, so the replay
  estimator (keep events where the new policy's top choice equals the random item) and IPS/SNIPS give unbiased
  estimates of click and long-view rates for each policy, with intervals. Assumptions stated: uniform propensity
  within the pool, one item per event, no interference between users, behaviour stationary over the test period.
- **Simulated A/B with position bias:** a simulator draws users' true preferences from a model fitted on the data
  and shows ranked lists with a position-based click model with known examination probabilities. It checks
  whether the ranker's position-bias handling recovers the true ordering, which real logs cannot show here.

### 3.3 Retrieval

- Two towers: user (features, embedding of recent history by attention pooling over item ids) and item (id,
  author, category, duration, upload age). Dot product of L2-normalised vectors with a learned temperature.
- **Corrected in-batch negatives:** sampled softmax over the batch with the logQ correction (subtract the log of
  each item's sampling probability, estimated by streaming frequency), so popular items are not punished for
  appearing often as negatives. Mixed negatives: in-batch plus a share of uniformly sampled items. An ablation
  shows the effect of the correction on Recall@K and on popular vs tail slices.
- **Index:** HNSW (hnswlib), with recall against exact search reported over `ef` values. The real pool is small
  (7.5k items), where exact search is already fast, so the index is also benchmarked on a synthetic one-million-
  item set of embeddings to show the recall/latency trade-off where it matters. Both are reported, labelled.

### 3.4 Ranking

- **LightGBM** (binary and lambdarank) on candidates from retrieval with user, item, cross and retrieval-score
  features.
- **Neural ranker:** small multi-task network (shared bottom with per-task towers, or MMoE if it helps on
  validation) for click/valid play, long view and like; the final score is a weighted sum of calibrated task
  probabilities, weights chosen on validation for a stated objective.
- **Bias handling:** (a) exposure bias: training on policy-driven logs learns the old policy's choices; evaluation
  on random logs measures the real effect, and inverse-propensity weighting with propensities estimated from the
  logs is compared with no weighting. (b) presentation bias: a shallow bias tower takes `tab` (and position in the
  simulator) during training and is dropped at serving, so the main towers learn relevance without the context
  effect. Explained with numbers in `docs/bias.md`.

### 3.5 Baselines (built first)

Popularity over a recent window, item-item co-occurrence (cosine with shrinkage), matrix factorisation (implicit
ALS). Tuned on validation with the same budget of effort as the neural models.

### 3.6 Serving

- Stages and default budgets (p95, measured and adjusted in M7): cache lookup, candidates 10 ms, features 5 ms,
  ranking 20 ms, re-rank 2 ms, total 50 ms. A stage that exceeds its budget is cut short and the response uses the
  best order available so far (marked in the response and counted in metrics).
- Candidates are merged from ANN (user embedding), item-item (from recent history) and popularity.
- **Cold start:** users without history get popularity within their feature segment, then the user tower from
  features only; new items enter through the item tower from their features and a small exploration share.
- **Caching:** user embeddings and final lists with short TTLs, invalidated when the user's history changes.
- **Index refresh without downtime:** a new index is built in the background, checked (count, a recall probe),
  then swapped by replacing one reference; requests in flight keep the old one. A test queries continuously
  during swaps and requires zero errors.
- Health, readiness, JSON logs and Prometheus histograms per stage.

### 3.7 Demo UI

Pick a user (or "new user" with chosen features), see their recent history and the recommended list. For each
item: which candidate source found it, its retrieval similarity to the closest history items, the ranker's top
feature contributions and task probabilities. Captions are in Chinese as in the dataset; categories are shown
as given. Restrained palette, keyboard usable, 390/820/1440 px.

## 4. Choices and rejected options

| Decision | Chosen | Rejected and why |
|---|---|---|
| Dataset | KuaiRand-Pure | see section 2 |
| Retrieval loss | sampled softmax with logQ correction | BPR with uniform negatives: weaker on large catalogues and ignores the sampling bias; plain in-batch softmax: penalises popular items |
| ANN | hnswlib HNSW | FAISS IVF-PQ: better at billions, needs training and tuning for a 7.5k pool; ScaNN: harder to install |
| Ranker | LightGBM, then a small multi-task network | deep CTR models (DCN, DIN) first: harder to beat baselines with honestly on 1.4M events |
| Off-policy | replay and SNIPS on random logs | doubly robust: needs a reward model and adds assumptions; may be added if variance is high |
| Feature store | in-memory, built from parquet | Feast/Redis: right for many services, unnecessary for one |
| Serving | one FastAPI process with per-stage budgets | separate retrieval and ranking services: realistic at scale, but adds network hops to a 50 ms budget here |

## 5. Measurements (all into `results/` with date, hardware, commit and data checksum)

Recall@K and nDCG@K for every model on both test sets with intervals and slices; coverage, diversity, novelty;
ANN recall vs exact and latency; off-policy estimates with intervals; simulator results; serving p50/p95 per
stage and throughput at several concurrency levels.

## 6. Risks

| Risk | Effect | What we do |
|---|---|---|
| Neural models do not beat strong baselines on a small dataset | weaker headline | that is a valid result; README says so, with the numbers |
| Random-exposure events are few per user | wide intervals | report intervals; pool slices where needed |
| Leakage through features computed over the whole log | inflated metrics | point-in-time feature builder with tests |
| Small item pool makes ANN trivial | unconvincing retrieval story | synthetic one-million-item benchmark, labelled |
| No slot positions in the data | position bias only simulated | stated plainly; simulator with known ground truth |
| Dataset host blocked in the development environment | real runs only in Kaggle | synthetic data for tests; Kaggle CPU kernel for real numbers |

## 7. Milestones, each with a check

| # | Milestone | Check that proves it |
|---|---|---|
| M0 | Scaffold: package, pyproject with pinned tools, ruff, mypy, pytest, Makefile; synthetic data generator with the real schema | `make check` passes; generator deterministic |
| M1 | Data download with md5, parquet, time split, point-in-time features; Kaggle kernel that runs the pipeline | split dates and counts in `results/data_report.json`; point-in-time test |
| M2 | Baselines and evaluation library (metrics, bootstrap, slices, coverage, diversity) | metric unit tests against hand-computed cases; baseline results on real data |
| M3 | Two-tower with logQ correction, ablation, HNSW index | recall vs exact and the ablation saved; Recall@K compared with baselines |
| M4 | LightGBM and multi-task ranker with bias tower and IPW | ranking results on both test sets with intervals |
| M5 | Off-policy estimates and position-bias simulator | estimator unit tests on synthetic logs with known truth; results saved |
| M6 | Serving: stages, budgets, fallbacks, cache, cold start, hot index swap, metrics | integration tests; zero errors during swaps under load |
| M7 | Latency and throughput benchmarks, demo UI | `results/serving.json`; Playwright on the demo at 390/820/1440 px |
| M8 | README with screenshot, diagram, results and limits; CI | every README number traceable to `results/`; CI green in under 10 minutes |

## 8. Interview angles the design must support

Why two stages; what logQ correction fixes; why recall against exact search matters; how random exposure makes
off-policy estimates unbiased and what the replay estimator assumes; how the bias tower separates context from
relevance; why time splits; what to do when the neural model loses to item-item.

## 9. Open questions (decided during the build, recorded here)

- Exact split dates (M1).
- Shared bottom or MMoE (M4).
- Whether the two-tower training needs a GPU (M3).

## 10. What failed

- The first real-data kernel run failed on a read timeout while downloading from zenodo; retries were added.
- On the real data the learned models barely beat popularity on random exposure (recall@50 0.0141 two-tower with logQ against
  0.0126 popularity, overlapping intervals), and the LightGBM rankers did not improve recall over the candidates. The README says so.
- Exposure weights did not help the ranker on the real data.
- Four serving threads in one Python process were slower than one: the serving path is Python-bound.
- Not built: the multi-task neural ranker with a bias tower and the position-bias simulator (section 3.4, M4 and M5).

## Fix round 1 (after the first review)

- **Neural ranker.** `tsr.neural_ranker`: embeddings for the categorical columns, log-scaled numerics, a shared two-layer MLP, one head per objective (click, long view; the like label is too rare in the logs to train a head on). Simpler than MMoE on purpose: two objectives that are strongly related do not need expert gating. It is compared with LightGBM in the rerun of `run_ranking`; no claim is made before that result is in.
- **Position bias.** Implemented as the position-based click model P(click) = P(relevant) x P(examined | slot), trained jointly, ranking with the first factor. Rejected, not tried: an additive logit tower (the product form matches the click model the simulator uses, which is also the standard position-based model), and inverse propensity weights from the item-exposure share (they weight items, not slots). The simulator draws the logging slate from a noisy relevance score so that slot and relevance are confounded; the check is that the learned curve matches the true one and that ranking by relevance improves on slates with shuffled slots. Real logs have no slot, so the tower is off there.
- **Candidates.** The two-tower, searched through HNSW exactly as serving does (`report.AnnSource`), is now one of three sources next to ALS and popularity. Candidate recall is reported per source so the contribution of each is visible.
- **Serving safety.** Clicks are validated against the catalogue and bounded per user and in total; the swap route is closed without a token; a new index must resemble the old one (recall against exact search cannot catch bad vectors, since an exact search of noise is also perfect). The overlap threshold is loose (0.2) because a retrained model moves its vectors.
- **Off-policy rows.** One function (`policy_picks`) removes already-clicked items for every policy and every slate size.
