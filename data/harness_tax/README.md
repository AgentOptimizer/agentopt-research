# HarnessTax SWE-bench Lite task means

Each matrix in `swe_bench_lite_task_mean/` has 21 model-harness pairings and
30 tasks. Claude Code, Codex and Pi each ran seven models with three selected
attempts per task. Configuration and task IDs are in `configs.json` and
`questions.json`.

| File | Per-task measurement |
|---|---|
| `accuracy_matrix.csv` | Mean of the three binary verdicts. |
| `cost_matrix_usd.csv` | Mean standardized USD per run. |
| `acquisition_cost_matrix_usd.csv` | Total standardized USD paid to reveal all three verdicts. |
| `reported_cost_matrix_usd.csv` | Mean of the numeric provider amounts, including reported lower bounds. |
| Input, output, cache creation and cache read token matrices | Mean tokens per run in each published category. |
| `turn_count_matrix.csv` | Mean turns per run using the harness's native definition. |
| `task_records.csv` | Source run IDs, number of source runs, number of numeric provider amounts and number flagged as lower bounds. |

Every score, standardized cost, turn count and token mean uses three observations.
One provider amount is unavailable. Its cell uses the two published amounts.
Across all runs, 22 provider amounts are lower bounds. A metric stays blank
when a cell has no numeric observations. The release has no common per-run
latency measure.

Regenerate with `python data/extract_harness_tax_matrices.py --download`, or
pass `--source-root PATH` for a local pinned source. The extractor verifies
the publication outcomes, source revision and artifact hashes.

Run the task-mean pilot from the repository root:

```sh
python -m experiments.combined_objective.run_harness_tax_task_mean_pilot --seed 42 --batch-size 2 --budget-fraction 0.30
```

The pilot caps observed configuration-task cells at 30% of the matrix. Each
two-task warm-start batch reveals six historical verdicts. Full acquisition
at the standardized rates costs USD 1,184.16614684.

### Twenty-seed research comparison

The research comparison evaluates CC-Gittins, EGE-SH, APE-k, qNEHVI, random
configurations, and random questions on the **same 21 x 30 task-mean matrices**.
Every method uses seeds **42--61**. Adaptive batches contain two task cells;
CC-Gittins and qNEHVI start with two questions per configuration. APE-k retains
its native one-question initial design, and EGE-SH retains its round allocation.
Random baselines sample nested prefixes of configurations or questions.

CC-Gittins uses the paper's two exact-axis controllers, independent warm/tail
orders, round-robin scheduling, direction-local multiplier relaxation, beta=1
LCB/UCB recommendation, and a 129-point DP grid. Both quality and cost prior
variances are estimated from the warm observations. qNEHVI uses 64 Monte Carlo
samples and refits every 32 adaptive batches. Failed acquisitions are audited;
a qNEHVI run that substitutes another acquisition rule is excluded.

```bash
python -m experiments.combined_objective.run_harness_tax_comparison --workers 4
python -m experiments.combined_objective.plot_harness_tax_comparison
```

Each method produces a continuous trajectory with an observation cap of the
full matrix; native CC-Gittins stopping is retained. Curves show **0--30% of
exhaustive historical acquisition cost**, at 0.5-percentage-point checkpoints.
Each checkpoint uses the latest completed recommendation whose spend does not
exceed the target. There is no backfill before the first recommendation;
terminal recommendations are carried forward. Full-matrix evaluation costs
include all three runs per task. This is a USD-aligned comparison, distinct
from a cap on the number of observed cells.

HV regret, GD, and IGD use a common diagnostic space of mean success and
`c_ref / (c_ref + mean_deployment_cost)`, with `c_ref` equal to the full-data
median positive configuration cost. GD and IGD score every returned point,
including points dominated under full-data evaluation. Precision and recall
compare configuration identities with the exact full-matrix Pareto set.
Full-data truth is used for these offline diagnostics only. Curves show means
and +/-2 standard errors over available seeds; the error bands describe search
randomness on this frozen matrix rather than uncertainty over new tasks.

All 120 runs, acquisition ledgers, input/source hashes, per-seed checkpoints,
aggregate CSVs, and figures are saved locally in the ignored
`experiments/combined_objective/results/harness_tax_task_mean_20seed/`
directory. An interrupted suite can reuse completed, protocol-matching runs;
incompatible existing files are not overwritten. The comparison reads frozen
records without executing a coding harness or issuing model API requests.

## Attribution

Pan, M. Z., Yang, S., Arabzadeh, N., Chiang, W.-L., Stoica, I., and Zaharia, M.
(2026). [HarnessTax: How Much Does Harness Matter for Coding Agents?](https://arena.ai/blog/coding-agents-harness-tax)

The source compilation and metadata are CC BY 4.0. SWE-bench task text, code
fragments, and model outputs retain the upstream licenses and terms described
in the [source dataset card](https://huggingface.co/datasets/melissapan/swe-bench-lite-agent-traces-v14/blob/2cdf7f3c08052508330cf99dc600c6a00ea89bff/README.md).
