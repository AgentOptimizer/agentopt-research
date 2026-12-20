# FrontierHarness Eval v1.1 task means

The frozen matrix in `task_mean/` covers 110 model–harness pairings and 62
tasks. Five models ran with 22 configurations of 18 harnesses on 45
Terminal-Bench 2.1 and 17 Terminal-Bench 4 tasks, four attempts per cell.

| Matrix | Per-task statistic | Number of cells by available attempts |
|---|---|---|
| `accuracy_matrix.csv` | Mean verifier score | 6,820 with four |
| `latency_matrix_seconds.csv` | Mean end-to-end wall-clock seconds | 6,820 with four |
| `cost_matrix_usd.csv` | Mean model USD per priced attempt | 6,617 with four, 198 with three, five with two |

A metric uses every numeric observation in its own cell, including zeros.
An empty observation set produces a blank. All three matrices have a numeric
mean in every cell. Model costs exclude sandbox charges. The 203 partially
priced cells have an observed deployment-cost mean and an unknown total
historical cost for acquiring all four scores. The missing-cost audit identifies
all 208 unpriced attempts. `cost_observation_counts.csv` records the cost
denominator for each cell. The published scoring rule turns 196 flagged
passes into failures. Timeouts in this snapshot score zero.

[`configs.json`](task_mean/configs.json) maps rows to harness and model IDs.
[`questions.json`](task_mean/questions.json) maps columns to shared task IDs.
The three-objective matrix loader accepts `data/frontier_harness_eval_v1_1/task_mean`.
Its cost field is the observed mean per run; full four-attempt acquisition
costs require separate accounting.

## Regeneration

Run `python data/extract_frontier_harness_eval_matrices.py` from the repository
root to write the task means and audit under `experiments/data/frontier_harness_eval_v1_1/`.
Pass `--output-dir PATH` to set the destination and `--snapshot PATH` to read
a local JSON or gzipped JSON snapshot. The extractor verifies version
`1xhh2cu`'s SHA-256 against
`03465cdb1b8cdeeee334e2b5be337b34112c432ff4cc068f44dc396c63b37ad8`.

[Official evaluation data](https://frontierharness.org/api/live) ·
[Scoring code](https://frontierharness.org/js/live.js)
