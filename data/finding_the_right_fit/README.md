# Finding the Right Fit response matrices

Each benchmark has one row per evaluated harness–model pairing and one column
per task. Four configurable harnesses cross five models. Codex and Claude Code
each add one native pairing. The task sets and reward scales belong to their
respective benchmarks. [Li et al., *Finding the Right Fit*](https://arxiv.org/abs/2610.00917)

| Directory | Pairings × tasks | Missing USD cells | Missing agent-time cells | Tasks complete across all three metrics and all pairings |
|---|---:|---:|---:|---:|
| `ale_cli/` | 22 × 99 | 0 | 0 | 99 |
| `terminal_bench_4/` | 22 × 63 | 1 | 18 | 55 |
| `tua_bench/` | 22 × 120 | 117 | 10 | 3 |

`accuracy_matrix.csv` contains the published reward, including partial credit
on ALE-CLI and TUA-Bench and the authors' zero for unresolved outcomes.
`cost_matrix_usd.csv` records agent-model API cost at OpenRouter prices,
including auxiliary agent calls and excluding evaluator calls.
`latency_matrix_seconds.csv` records the authors' agent time in seconds.
Each cell describes the final scored run. Blank cells preserve missing measurements.
Every directory includes the original task IDs, both configuration coordinates
and a metadata file listing tasks with all three measurements for all pairings.

From the research repository root, regenerate with
`python data/extract_finding_the_right_fit_matrices.py`. To regenerate offline,
pass `--source path/to/task_level.tsv`. The extractor checks the pinned file's
SHA-256 digest. For complete three-objective replay, pass
`data/finding_the_right_fit/ale_cli` to `load_three_objective_benchmark` in
`experiments.combined_objective.three_objective_metrics`.

Run an offline integration pilot from the research repository root:

```sh
python -m experiments.combined_objective.run_three_objective_gittins --benchmarks ale_cli --seed 42 --observation-budget-fraction 0.10 --grid-size 33 --skip-export --outdir output/finding_the_right_fit
```

The matrices adapt Yixuan Li et al.'s final-run table under CC BY-NC 4.0 for
research and evaluation. The release specifies restrictions on training,
fine-tuning, distillation and exposure to evaluated agents.
[Source table and dataset terms](https://huggingface.co/datasets/yixuanli97/finding-the-right-fit/tree/92ffbd7daf5ce7bc4b1e996e962a46ca52876820)
