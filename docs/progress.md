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
