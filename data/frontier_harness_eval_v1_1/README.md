# FrontierHarness Eval v1.1 replay matrices

The three frozen matrix directories and the missing-cost audit are included
here. Each row identifies one model and harness configuration. The task set
contains 45 Terminal-Bench 2.1 tasks and 17 Terminal-Bench 4 tasks.
For complete per-attempt quality, USD cost and end-to-end duration, load
`data/frontier_harness_eval_v1_1/complete_cost_attempts` with
`experiments.combined_objective.three_objective_metrics.load_three_objective_benchmark`.

Run this command from the repository root with Python 3.12 or later. The
extractor uses the Python standard library.

```sh
python data/extract_frontier_harness_eval_matrices.py
```

The extractor downloads the [official live API](https://frontierharness.org/api/live)
response and verifies its SHA-256 before writing output. The pinned response
has version `1xhh2cu` and SHA-256
`03465cdb1b8cdeeee334e2b5be337b34112c432ff4cc068f44dc396c63b37ad8`.
It contains 27,280 scored attempts across 5 models and 22 configurations of
18 harnesses, with 62 tasks and 4 attempts per task and combination. A changed
API response causes the command to stop at the checksum check.

The default output is `experiments/data/frontier_harness_eval_v1_1/`, which
Git ignores. Use `--output-dir PATH` to choose another directory. The extractor
reads the source response in memory and writes the matrices and cost audit.

| Output directory | Shape | Observation unit |
| --- | ---: | --- |
| `attempts/` | 110 × 248 | One task and attempt |
| `task_mean/` | 110 × 62 | One task, averaged over four attempts |
| `complete_cost_attempts/` | 110 × 76 | One task and attempt for the 19 tasks with complete model costs |

Rows identify harness configuration and model pairs. Columns identify scored
observations. Each directory includes `configs.json` and `questions.json` to
map the matrix labels to published configuration, task and attempt identifiers.

- `accuracy_matrix.csv` contains verifier scores. The upstream
  [scoring code](https://frontierharness.org/js/live.js) counts flagged passes
  and timeouts as failures. In the pinned response, this changes 196 flagged
  passes to failures.
- `latency_matrix_seconds.csv` uses `real_seconds`, the end-to-end duration
  of each attempt in seconds.
- `cost_matrix_usd.csv` uses the published model cost in USD per attempt.
  Sandbox charges are separate. Unknown costs are blank. A task-mean cost
  is blank if any of its four attempts has unknown cost.

The cost audit identifies 208 attempts with unknown model costs. For a replay
that requires a cost for every observation, use `complete_cost_attempts/`.
This subset keeps all 110 combinations across 19 tasks and charges each
revealed attempt once. Revealing one cell of `task_mean/` instead exposes four
attempts and costs four times its per-attempt mean. For held-out evaluation,
split by task ID so the four attempts for a task stay on the same side.
