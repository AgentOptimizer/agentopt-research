# FrontierHarness Eval v1.1 task means

The frozen matrix in `task_mean/` covers 110 model–harness pairings and 62
tasks. Five models ran with 22 configurations of 18 harnesses on 45
Terminal-Bench 2.1 and 17 Terminal-Bench 4 tasks, four attempts per cell.

A run contributes to a cell only when its verifier score, wall-clock time and
model cost are all available. Each of the three matrices averages the same
runs in that cell, including valid zeros. All 6,820 cells have at least two
complete runs. Of the 27,280 source runs, 27,072 contribute and 208 have no
model cost. The source audit lists those 208 runs in `missing_cost_trials.csv`.

| Complete runs used for all three means | Configuration-task cells |
|---:|---:|
| 4 | 6,617 |
| 3 | 198 |
| 2 | 5 |

`accuracy_matrix.csv` contains the mean official verifier score,
`latency_matrix_seconds.csv` the mean end-to-end wall-clock seconds, and
`cost_matrix_usd.csv` the mean model USD per retained run (sandbox charges
excluded). The published scoring rule counts flagged passes and timeouts as
failures. [Configuration IDs](task_mean/configs.json) and
[task IDs](task_mean/questions.json) identify the rows and columns.

For replay, use the same 110 x 62 task means for both objective settings.
The [count matrix](task_mean/cost_observation_counts.csv) gives the common
denominator. Charge each observed cell its mean model USD multiplied by its
own count. Summing those charges gives the exhaustive acquisition budget for
the retained data. The generic three-objective loader reads deployment means;
a budgeted runner must account for acquisition charges separately.

## Regeneration

Run `python data/extract_frontier_harness_eval_matrices.py` from the repository
root to write the task means and audit under `experiments/data/frontier_harness_eval_v1_1/`.
Pass `--output-dir PATH` to set the destination and `--snapshot PATH` to read
a local JSON or gzipped JSON snapshot. The extractor verifies version
`1xhh2cu`'s SHA-256 against
`03465cdb1b8cdeeee334e2b5be337b34112c432ff4cc068f44dc396c63b37ad8`.

[Official evaluation data](https://frontierharness.org/api/live) ·
[Scoring code](https://frontierharness.org/js/live.js)
