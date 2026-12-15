# Bias in the data, and what this project does about it

## What the logs contain
In KuaiRand-Pure most events come from the platform's recommender (`test_standard`: click rate 44.3%). A smaller part of
the log was exposed at random: a video was inserted without regard to the user (`test_random`: click rate 17.6%). The two
sets share no top-50 items (`results/real/data_report.json`, `random_vs_policy_item_overlap_top50: 0.0`).

## Biases that matter here
- **Exposure bias.** Users only click what was shown, and what was shown was chosen by an older model. A model trained on
  policy logs learns the policy. On `test_standard` the logQ two-tower reaches recall@50 0.195, close to ALS at 0.202; on
  `test_random` all learned models are within about 0.002 of popularity. The first number rewards agreeing with the old policy.
- **Popularity bias.** In-batch negatives are popular items more often. The logQ correction subtracts each item's log sampling
  probability so popular items are not punished; the ablation is in `results/real/retrieval.json` (plain 0.0126, logQ 0.0141,
  paired gain 0.0015, interval 0.0004 to 0.0026).
- **Selection in the ranker's features.** Counts such as `u_ctr` are computed only from earlier days (`tsr.features`, tested:
  features of a day do not change when later labels change). The context `tab` carries about half of the gain, which is a context
  effect, not item relevance.
- **Position bias.** The dataset has no slot positions, so it cannot be measured on it. The method is tested on simulated slates with a known examination curve (`tsr.position`, `results/position_sim.json`): see the README.

## What is used
1. A random-exposure test set, so evaluation does not reward copying the old policy.
2. Exposure weights in the ranker (`exposure_weights`): inverse of the item's empirical exposure share, clipped at 10. This is a
   stand-in propensity, not a logged one. On the real data it did not improve recall@50 (rankers with weights 0.0105 and 0.0115
   against 0.0134 and 0.0127 without; the weighted binary ranker is significantly below ALS, the unweighted one is not), so no benefit is claimed.
3. Replay, IPS and SNIPS on the random log, where the propensity is 1 / pool size and does not depend on the user
   (`tsr.offpolicy`, tested against simulations with known truth). The replay estimate uses only the users whose logged video falls in
   the evaluated slate, so each policy is judged on a different small subset (135 to 190 users); the intervals are wide.

## What is not done
Position bias on real traffic (needs logged slots), doubly robust estimation, and any claim about online performance.
