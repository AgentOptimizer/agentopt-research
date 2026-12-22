# AgentOpt Research

<p align="center">
  <img width="900" alt="BIRD Dev evaluation-cost savings and Pareto-frontier recommendations across 20 seeds" src="docs/assets/bird_dev_cost_frontier_20seed_10pct.png" />
</p>

Offline model-selection algorithms and frozen benchmark matrices for accuracy,
deployment cost, latency, and token usage. The repository implements
**Cost-Coupled Gittins (CC-Gittins)** for multi-objective Pareto recommendation, with experiments on quality–cost and quality–cost–latency trade-offs.

## Method

In the two-objective quality–cost setting, CC-Gittins (G0) uses the exact deployment and quality axes, `((0, 1), (1, 0))`, with real
per-arm continuation costs, 1:1 round-robin scheduling, independent per-direction
eta decay, and finite-LCB recommendations.

The canonical two-objective G0–G9 configurations and four ablation families are defined in
[`gittins_ablation_v2.py`](experiments/combined_objective/gittins_ablation_v2.py).
See the [experiment guide](experiments/README.md) for full runs, Slurm submission,
validation, plots, and the acquisition setting for reproducing saved results.
For the three cost-aware baselines, see the
[installation and replay commands](experiments/README.md#cost-aware-pareto-baselines).

Acquisition and stopping use posterior predictions of each configuration's
complete benchmark mean. Recommendation applies quality-LCB and cost-UCB scores
to predictions of those same benchmark means. The Gaussian posterior supplies
predictions only for questions not yet evaluated.

## Setup and quick start

Requires Python 3.10+. Run from the repository root:

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest

# Two-objective CC-Gittins, seed 42, on the committed complete QA matrices
.venv/bin/python -m experiments.combined_objective.run_two_direction_ablation \
  --benchmarks hotpotqa mathqa
```

No model API calls or local lookup pickles are needed for this replay.
Results go to
`experiments/combined_objective/results/two_axis_full_benchmark_mean_seed42_independent/exact_axes/<benchmark>/result.json`.
The full observation budget is an upper limit; the policy may stop earlier.
For the canonical eight-benchmark × 20-seed ablation grid, use the task wrapper
in the [experiment guide](experiments/README.md#retained-ablations).

An exploratory three-objective run adds cumulative server-side LLM latency
on MathQA and HotpotQA, using four controllers: quality, balanced quality–latency, latency, and deployment cost:

```bash
.venv/bin/python -m experiments.combined_objective.run_three_objective_gittins \
  --benchmarks mathqa hotpotqa --seed 42
```

See the [latency pilot protocol](experiments/README.md#three-objective-latency-pilot)
for objective scaling, three-dimensional recommendations, and output plots.

`import agentopt` needs only `numpy` and `pydantic`. The `dev` extra installs
SciPy, JAX, Matplotlib, and pytest for replay and tests. Other extras
cover scalar Gittins (`gittins`), Bayesian baselines (`bayesian`), and the full
optional dependency set (`all`); see [pyproject.toml](pyproject.toml).

## Acquisition configuration

The two- and three-objective command-line runners default to
`--acquisition-target finite_benchmark_mean`. Their dynamic programs use the
benchmark-mean variance reductions, zero uncertainty at completion, and actual
batch sizes and proportional prices, including a shorter final batch.

Use `--acquisition-target latent_mean` to reproduce latent-mean acquisition.
The low-level Python simulators retain `acquisition_target="latent_mean"` as
their API default; pass `"finite_benchmark_mean"` explicitly for the benchmark-mean
policy. Both modes support the same recommendation rules. New results record
`acquisition_target`; historical results without this field use `latent_mean`.
Use a separate output directory for each setting. Saved results are not
interchangeable across acquisition settings.

## Data

| Benchmark | Replay input | Configurations × questions |
|---|---|---|
| HotpotQA | [`data/hotpotqa/`](data/hotpotqa/) | 100 × 200 (10 planners × 10 solvers) |
| MathQA | [`data/mathqa/`](data/mathqa/) | 100 × 200 (10 answer models × 10 critics) |
| Six SCOPE benchmarks | [`data/scope/`](data/scope/) | Varies by benchmark |
| HarnessTax SWE-bench Lite v14 | [Task means](data/harness_tax/README.md) | 21 × 30 |
| HarnessTax Terminal-Bench 2.0 | [Task means](data/harness_tax/README.md#terminal-bench-20) | 24 × 30 |
| FrontierHarness Eval v1.1 | [Task means](data/frontier_harness_eval_v1_1/README.md) | 110 × 62 |
| Finding the Right Fit | [ALE-CLI, Terminal-Bench 4, TUA-Bench](data/finding_the_right_fit/README.md) | 22 × 99, 22 × 63, 22 × 120, respectively |

Each QA directory contains six complete per-question CSV matrices: accuracy,
USD cost, cumulative server latency in seconds, input tokens, output tokens,
and total tokens, plus metadata and latency provenance manifests. Server
latency sums successful invocation response metrics and excludes client,
network, tool, and worker-queue time. Four MathQA context-overflow cells
contain successful-call lower bounds. These matrices have one row per
configuration and one column per question. See [data/README.md](data/README.md)
for formats, limitations, and regeneration.

Aggregated GPQA/BFCL summaries and lookup pickles live locally under
`experiments/data/`, which is gitignored. The aggregated CSV columns are
`Rank`, `Model`, `Accuracy`, `Server Latency (s)`, `Wall Latency (s)`, and
`Cost ($)`; that schema does not apply to the per-question matrices above.

## Repository layout

```text
data/                          # Committed QA and SCOPE response matrices
src/agentopt/
├── model_selection/           # Gittins, Pareto identification, and baseline algorithms
├── base_models.py             # Shared types
└── model_price.py / .json      # Pricing table
experiments/
├── combined_objective/        # Two- and three-objective runners, ablations, and Pareto baselines
├── single_objective/          # Accuracy-only baseline replays
└── data/                      # Local lookup pickles and aggregated CSVs
```

This repository focuses on offline research; live proxy and evaluation harnesses
are stubbed or omitted. Generated results and plots are local outputs.
