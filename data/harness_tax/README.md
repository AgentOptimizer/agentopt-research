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

Use `cost_matrix_usd.csv` for the deployment objective and
`acquisition_cost_matrix_usd.csv` for the historical cost of revealing a
three-run score. Exhaustive evaluation at the standardized rates costs
USD 1,184.16614684.

## Attribution

Pan, M. Z., Yang, S., Arabzadeh, N., Chiang, W.-L., Stoica, I., and Zaharia, M.
(2026). [HarnessTax: How Much Does Harness Matter for Coding Agents?](https://arena.ai/blog/coding-agents-harness-tax)

The source compilation and metadata are CC BY 4.0. SWE-bench task text, code
fragments, and model outputs retain the upstream licenses and terms described
in the [source dataset card](https://huggingface.co/datasets/melissapan/swe-bench-lite-agent-traces-v14/blob/2cdf7f3c08052508330cf99dc600c6a00ea89bff/README.md).
