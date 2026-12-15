# Progress

## Done
- Design (docs/design.md).
- M0 scaffold; synthetic generator with the KuaiRand-Pure schema, random exposure and planted skew (`tsr.synth`, tests).
- M1 loader with column checks, download with the host's md5, split by time, point-in-time counts with leakage tests (`tsr.data`, `tsr.features`).
- M2 metrics (hand-computed tests), full-catalogue evaluation with seen-item removal and slices, baselines (popularity, item-item, ALS) with a validation-only tuner.
- M3 part 1: two-tower with attention-pooled history and logQ-corrected sampled softmax (+ plain variant for the ablation), HNSW index and recall against exact search.
- Kaggle kernel `kaggle/real` (CPU): download, data report, baselines, retrieval, HNSW benchmark on one million synthetic vectors.
- First real run (2026-12-15): the download works (md5 0820331067a3784d9691136f772b35a7, 75 s), the data report ran; baselines failed on the real `tag` column (comma lists) and
  would have failed on text labels in the user table. Fixed and covered by a test; rerun submitted (job branch claude/job-two-stage-recommender-3).

## Facts from the real data report (results come from the kernel, not guessed)
- Split: train 2022-04-09..04-18 (1,079,797 events), val 04-19..04-21 (61,315), random-exposure test 04-22..05-08 (1,186,059 events, all 27,285 users), second test the last 7 days of the later standard log (112,755).
- Click rate: train 0.465, random log 0.176, later standard log 0.443: the policy shows what is likely to be played; random exposure does not.
- Test users not seen in training: 1,312 of 27,285 (random log); items not seen in training: 53 of 7,583.

## Observations on the synthetic generator (not real results)
- The two-tower reaches the same validation recall as ALS on policy-driven validation but loses on the random-exposure test (0.07 against 0.11 Recall@50): validation on
  policy logs rewards leaning on what the policy showed. The logQ-corrected model leans towards popular items (mean popularity rank of its top 10: 11 against 162 for the plain one).
  Early stopping on policy-driven validation therefore picks popularity-leaning epochs. If the same happens on the real data, the README says so.

## Next
1. Collect the kernel (`kaggle-collect` tsr-real), save raw files in `results/real/`, read baselines and retrieval, fill the README tables.
2. M4 ranking: LightGBM (binary and lambdarank) on retrieved candidates with point-in-time features; multi-task neural ranker with bias tower; IPW comparison.
3. M5 off-policy estimators with unit tests on synthetic logs with known truth; position-bias simulator.
4. M6 serving (stages, budgets, fallbacks, cache, cold start, hot index swap, metrics); M7 benchmarks and demo UI; M8 README, CI, interview notes.

## Known problems
- zenodo.org is blocked in the build session: real-data runs go through a Kaggle kernel (design 3.1).
- History of this project is short so far (about 20 commits); the remaining milestones add the rest as separate steps.

## Update 2026-12-15 (build run 3)
- M4 `tsr.ranker`: point-in-time features (counts, user-category clicks), LightGBM binary and lambdarank, exposure weights, candidate union and rerank; tests include a leakage test (features of a day do not change when later labels change).
- M5 `tsr.offpolicy`: replay, IPS, SNIPS with user-cluster intervals, slate value; tested against a simulation with known truth.
- `tsr.cli ranking` runs ranker variants, retrieval plus ranking against ALS/popularity and off-policy estimates (kernel `kaggle/real` now runs it too).
- M6 `tsr.serve_core` (stages, budgets, rank fusion, cache, cold start, index hot swap) and `tsr.serve_app` (FastAPI, metrics, JSON logs), `tsr.demo` builds it from trained models.
- Serving benchmark on the synthetic data (`results/serve_bench_synthetic.json`): one thread 122 requests/s, total p95 10.6 ms; four threads in one process are SLOWER (76 requests/s, 596 of 600 responses degraded): the pipeline is Python-bound, so threads do not scale. Serve with several worker processes; not yet measured.
- real-data kernel run 2 failed on a read timeout while downloading from zenodo; retries added, rerun submitted (job branch -5).

## Next
1. Collect kernel tsr-real (job -5), save out/*.json to results/real/, fill README.
2. Demo UI (M7), README, CI, docs/bias.md, interview notes in the control repo.

## Real-data run collected (2026-12-15)
- Kernel tsr-real, KuaiRand-Pure, CPU: baselines, retrieval (two-tower with and without logQ), HNSW benchmark on 1M items. Raw files in `results/real/`.
  Commit of the kernel code: 14b099a (before the ranking step was added, so `ranking.json` is not in this run).
- Retrieval on the random-exposure test (recall@50): two-tower+logQ 0.0141, two-tower plain 0.0126, popularity 0.0126, item-item 0.0134, ALS 0.0133.
  The two-tower beats popularity only slightly and the gap is within the confidence intervals for several rows: reported as it is, not as a win.
- Next: resubmit the kernel with the ranking step and collect `ranking.json`.

## Build finished (2026-12-15)
- Real ranking and off-policy results saved to `results/real/ranking.json` (kernel commit a8a73bb). README, docs/bias.md, ci.yml added; CI run 49571161896 green on claude/ci at 2a1aa34 (found and fixed: prometheus-client missing from the serve extra).
- Not built: multi-task neural ranker with bias tower, position-bias simulator (README Limitations). Demo screenshots are synthetic data.

## Fix round 1 (review 0f7953b)
- R1 click validation + bounds (R6), R2 swap route closed without token and overlap check, R5 same seen-mask for all slates, R7 tab/hour reach the ranker, R8 `ef_effective`, R9/R10 README lines, R4 neural multi-task ranker + position tower + simulator (`results/position_sim.json`), R3 two-tower via HNSW as candidate source in `run_ranking`.
- Kernel tsr-real (ranking step only) submitted via job branch -10: collect, copy `out/ranking.json` to `results/real/ranking.json`, replace the two "Pending rerun" sections of the README (end-to-end table with per-source candidate recall and the neural ranker, off-policy slate table with `rank_lambdarank_ipw`).
- R11 history: new work is in small commits.

## Rerun collected (2026-12-15)
- Kernel tsr-real (ranking only, kernel commit 9378276) collected from job branch -11; `results/real/ranking.json` replaced. README end-to-end and off-policy sections now carry the new numbers (the two "Pending rerun" notes are gone). Result: two-tower alone is level with ALS (0.0149 vs 0.0151 recall@50); no ranker beats ALS; exposure weights lower recall. Reported as is.
- Next: push claude/ci once, then hand over to recheck.
