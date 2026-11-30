# HarnessTax SWE-bench Lite response matrices

This dataset exposes the **21 model-harness combinations, 30 tasks, and three
replicates** in the selected HarnessTax SWE-bench Lite v14 publication population.
It supports offline quality-cost model/harness selection using the existing
AgentOpt matrix loader. It contains 1,890 selected outcomes, of which 1,379 are
resolved (72.96%).

Source: [melissapan/swe-bench-lite-agent-traces-v14](https://huggingface.co/datasets/melissapan/swe-bench-lite-agent-traces-v14).
The immutable HF revision is `2cdf7f3c08052508330cf99dc600c6a00ea89bff`;
source hashes and publication authorities are recorded in `metadata.json`.

## Configurations and observations

Two aligned views support different evaluation units:

| Directory | Shape | Observation unit |
|---|---|---|
| `swe_bench_lite_task_mean/` | **21 x 30** | One task, with score and deployment cost averaged over its three runs. |
| `swe_bench_lite/` | **21 x 90** | One selected run, identified by task ID and replicate. |

Each row is one **harness and model pairing**, rather than two model roles in
one workflow. The three harnesses are Claude Code, Codex, and Pi. The seven
model labels and IDs are those in the publisher's records:

| Model label | Model ID |
|---|---|
| Fable 5 | `claude-fable-5` |
| Haiku 4.5 | `claude-haiku-4-5-20251001` |
| Kimi K3 | `kimi-k3` |
| GPT-5.6 Luna | `gpt-5.6-luna` |
| Opus 4.8 | `claude-opus-4-8` |
| GPT-5.6 Sol | `gpt-5.6-sol` |
| Sonnet 4.6 | `claude-sonnet-4-6` |

`swe_bench_lite/` has **21 rows and 90 columns**. A column identifies one
`(task_id, replicate)` pair, ordered by task ID and then replicate 1, 2, 3.
`questions.json` maps each numerical column ID to that pair. The 90 columns
represent three attempts on each of 30 tasks, not 90 independent tasks.
Uncertainty estimates across tasks should retain this grouping.

`task_summary.csv` provides a **21 x 30 task-level view** in long form: one row
per configuration-task pair, containing three-attempt mean success, mean cost
per attempt, and the sum of the three costs. Attempt-level matrices keep
individual runs. Task-mean replay treats all three runs as one acquisition and
accounts for their combined evaluation cost.

## Three-replicate task means

`swe_bench_lite_task_mean/` groups records by configuration and task ID, checks
that replicates 1, 2, and 3 are all present, and orders tasks consistently across
all 21 configurations. Each score is one of **0, 1/3, 2/3, or 1**.

| File | Value per configuration-task cell |
|---|---|
| `accuracy_matrix.csv` | Arithmetic mean of the three binary verdicts. |
| `cost_matrix_usd.csv` | Mean standardized deployment cost per single run. |
| `acquisition_cost_matrix_usd.csv` | Sum of the three standardized costs paid to reveal the mean score. |
| `task_records.csv` | Three source attempt IDs, observation IDs, binary outcomes, and costs for each cell. |
| `questions.json` | Column-to-task mapping and the three replicate numbers. |
| `metadata.json` | Aggregation semantics, source revision, dimensions, cost totals, and file hashes. |

The 630 task cells cover all 1,890 selected runs. Averaging does not change a
configuration's full-benchmark mean score or mean deployment cost. Exhaustive
acquisition still accounts for the published historical total of
**USD 1,184.16614684**. Loading only the mean-cost matrix into a generic replay
would undercount this acquisition expense by a factor of three; use the task-mean
runner below to retain both units.

## Matrix files

Every matrix starts with `model_name`, followed by `question_0` through
`question_89`. Configuration names and coordinates are stored in `configs.json`.

| File | Value per selected attempt |
|---|---|
| `accuracy_matrix.csv` | Published `resolved` verdict as 0 or 1. |
| `cost_matrix_usd.csv` | Publisher's `standardized_cost_usd`, in USD per rollout. |
| `reported_cost_matrix_usd.csv` | Provider-reported USD amount; a missing amount stays blank. |
| `reported_cost_status_matrix.csv` | Source `cost_status`: `complete`, `lower_bound`, or `unavailable`. |
| `input_token_matrix.csv` | Source `input_tokens` category. |
| `cache_creation_token_matrix.csv` | Source cache-creation token category. |
| `cache_read_token_matrix.csv` | Source cache-read token category. |
| `output_token_matrix.csv` | Source output-token category. |
| `turn_count_matrix.csv` | Source native turn count; definitions differ across harnesses. |
| `records.csv.gz` | Selected source rows, preserving attempt IDs, artifact hashes and paths, and evaluation/replacement provenance. |

The four token categories are retained separately without inferring an additional
gross-input or total-token count. Costs are copied from the frozen publication
schedule (`agentbrane-research-2026-09-01-v3`, September 1, 2026), which reprices
the recovered token split at common direct-API rates across harnesses. These are
experimental accounting costs rather than new API charges or provider invoices.

All 1,890 selected outcomes have finite standardized costs and token counts.
The publication separately flags **22 provider-reported costs as lower bounds
and one as unavailable**; the other 1,867 are complete. These flags describe
provider-reported cost completeness, not missing standardized costs. They are
preserved without dropping selected observations, replacing missing amounts
with zero, or recalculating prices.

No latency matrix is produced. The publication's observation table and outcome
authority do not expose a common per-attempt latency field. Native trace formats
carry different timing information; inspected Codex event streams lack the
timestamps needed for a comparable elapsed-time measure. Neither token counts
nor turns are substituted for latency. The generic loader's placeholder latency
must not be interpreted as a measurement or used for a three-objective experiment.

## Selection and artifacts

The matrices use only `data/traces.jsonl`, whose selected rows are checked against
the sealed publication outcomes. Verifier amendments and replacement attempts use
the publisher's selected verdict and attempt, not whichever directory is found
first. The 30 auxiliary lineage records are excluded from the response matrix;
18 have addressable bundles and 12 are unavailable. Their absence does not create
missing cells in the selected 21 x 90 population.

The HF release also offers harness-native event streams, exact code patches,
evaluation reports and compressed test output, public gateway-receipt projections,
and artifact manifests. Gateway projections omit raw HTTP request/response bodies
and headers, so these traces are not a drop-in AgentOpt HTTP response cache.
Native events can expose model messages, reasoning, tool inputs/results, and final
answers, subject to each harness format and the publisher's redactions.

The full release reports 13,304 files and 2,084,555,264 bytes. Matrix extraction
downloads only the small publication/index/metadata inputs; it does not download
every trace, invoke an LLM, run a coding harness, apply a patch, or rerun a verifier.

## Reproduce and load

From the research repository root:

```bash
python data/extract_harness_tax_matrices.py --download
```

The downloader pins the HF revision and verifies the release/index hashes and
manifest-bound input artifacts. Downloads are stored under the ignored
`experiments/data/harness_tax/` directory. To use existing local source files:

```bash
python data/extract_harness_tax_matrices.py --source-root /path/to/pinned/snapshot
```

Use the existing offline loader without modifying the optimization algorithms:

```python
from experiments.single_objective.offline_selector_sim import load_scope

models, observations, lookup = load_scope("data/harness_tax/swe_bench_lite")
assert len(models) == 21
assert len(observations) == 90
```

A one-seed integration pilot uses the existing two-objective G0 settings
(exact axes, real acquisition costs, independent warm/tail orders, finite LCB
with beta=1, four-question batches, and a 129-point grid):

```bash
python -m experiments.combined_objective.run_harness_tax_pilot --seed 42 --budget-fraction 0.30
```

The cap is 30% of configuration-observation cells, not 30% of USD spend.
Outputs and DP caches stay under the ignored
`experiments/combined_objective/results/harness_tax_pilot/` directory. Use
a new `--outdir` for a repeated run; existing result files are not overwritten.
This command consumes historical outcomes without new model calls and does not
constitute a multi-seed algorithm comparison.

### Task-mean G0 pilot

Run G0 on the 21 x 30 task-mean matrices with **two-question batches and a
two-question warm start per configuration**:

```bash
python -m experiments.combined_objective.run_harness_tax_task_mean_pilot --seed 42 --batch-size 2 --budget-fraction 0.30
```

Two warm questions allow the existing within-arm cost-noise estimator to use a
sample variance. Each selected task cell reveals three historical runs, so a
two-question batch accounts for six runs. The batch size does not change how the
three replicates within a cell are averaged. The cap concerns configuration-task
cells and is **not a hard USD cap**. Other G0 settings match the attempt-level
pilot: exact quality/cost axes, real acquisition pricing, independent warm/tail
orders, finite LCB with beta=1, round-robin scheduling, direction-local
relaxation, and a 129-point grid.

The runner passes the three-run cost sums to the unchanged replay engine. Since
every cell contains three replicates, this is a uniform scaling of the deployment
cost coordinate and its normalization, preserving the quality-cost trade-off.
Acquisition prices and historical search accounting use the full sums. Saved
deployment-cost coordinates, reference costs, and standard deviations are
expressed as single-run means; their variances are scaled accordingly. Search
USD fields are retained as three-run sums. The acquisition ledger is checked
against the exact observed task cells and the exhaustive historical total.

Results and DP caches are local under the ignored
`experiments/combined_objective/results/harness_tax_task_mean_pilot/` directory.
The runner refuses to overwrite an existing seed result; choose another
`--outdir` to rerun it. This is an offline integration pilot, with no new LLM
requests, and is not a multi-seed method comparison.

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
