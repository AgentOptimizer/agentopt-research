"""Offline G0 replay on 30-task means, paying for all three replicates."""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from agentopt.model_selection.radial_gittins_dp import RadialGittinsBoundaryCache, RadialGittinsGrid
from experiments.combined_objective.compare_lcb_recommendations import compact_lcb_run, physical_pulls
from experiments.combined_objective.offline_radial_gittins import load_scope, simulate_radial_gittins


def load_task_mean_view(directory: Path):
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("aggregation") != "three_replicate_task_mean" or metadata.get("replicates_per_task") != 3:
        raise ValueError("Expected complete three-replicate task means")
    for name, digest in metadata["files_sha256"].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Task-mean input hash mismatch: {name}")
    models, questions, means = load_scope(str(directory))
    with (directory / "acquisition_cost_matrix_usd.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if rows[0] != ["model_name", *(f"question_{q}" for q in questions)] or [r[0] for r in rows[1:]] != models:
        raise ValueError("Acquisition and deployment matrices are not aligned")
    table = {}
    for model, row in zip(models, rows[1:]):
        if len(row) != len(questions) + 1:
            raise ValueError("Incorrect acquisition matrix width")
        table[model] = {}
        for question, text in zip(questions, row[1:]):
            acquisition = float(text)
            sample = means[model][question]
            if not math.isfinite(acquisition) or acquisition < 0 or not math.isclose(acquisition, 3 * sample.cost, rel_tol=1e-12, abs_tol=1e-14):
                raise ValueError("Task-mean acquisition must pay for all three runs")
            # A global factor of three preserves the normalized cost objective
            # and Pareto ordering, while the unmodified engine pays real sums.
            table[model][question] = replace(sample, cost=acquisition)
    if metadata["shape"] != [len(models), len(questions)]:
        raise ValueError("Task-mean metadata shape differs from matrix shape")
    return models, questions, table, metadata


def deployment_cost_view(engine_run: dict) -> dict:
    """Express cost coordinates per run; retain actual acquisition dollars."""
    run = copy.deepcopy(engine_run)
    for key in ("cost_reference_usd", "metric_cost_reference_usd"):
        run[key] /= 3
    for vector in run["raw_truth_vectors"]:
        vector[1] /= 3
    if "finite_target_question_noise_variance" in run:
        run["finite_target_question_noise_variance"][1] /= 9
    for point in run["points"]:
        for key in ("estimated_raw_archive_vectors", "estimated_raw_winner_vectors",
                    "finite_target_mean_vectors", "finite_target_std_vectors",
                    "recommendation_raw_vectors", "offline_raw_selected_vectors"):
            for vector in point.get(key, []):
                vector[1] /= 3
    run["deployment_cost_unit"] = "mean USD per single run at source prices"
    run["search_cost_unit"] = "sum of all three historical replicates for each observed task cell"
    return run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/harness_tax/terminal_bench_2_task_mean")
    parser.add_argument("--outdir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--budget-fraction", type=float, default=.30,
                        help="Fraction of configuration-task cells, not a hard USD fraction")
    args = parser.parse_args(argv)
    if args.batch_size < 2:
        parser.error("Use batch size >= 2 to retain within-arm warm-start variance estimation")
    if args.outdir is None:
        args.outdir = ROOT / "experiments/combined_objective/results/harness_tax" / args.data.name
    args.outdir.mkdir(parents=True, exist_ok=True)
    output = args.outdir / f"seed_{args.seed}.json"
    summary_output = args.outdir / f"summary_seed_{args.seed}.json"
    if output.exists() or summary_output.exists():
        raise ValueError(f"Refusing to overwrite existing output; choose a new --outdir: {args.outdir}")
    models, questions, table, metadata = load_task_mean_view(args.data)
    hashes = {name: hashlib.sha256((args.data / name).read_bytes()).hexdigest()
              for name in (*metadata["files_sha256"], "metadata.json")}
    print(f"Offline G0: {len(models)} configurations x {len(questions)} tasks; three-run means; batch={args.batch_size}; no API calls.", flush=True)
    result = simulate_radial_gittins(
        models, questions, table, directions=((0.0, 1.0), (1.0, 0.0)),
        anytime=True, direction_scheduler="round_robin", eta_decay_schedule="direction_stop",
        recommendation_rule="finite_lcb", recommendation_beta=1.0, recommendation_min_samples=0,
        acquisition_target="finite_benchmark_mean",
        question_order="independent", warm_start_question_order="independent", cost_model="raw_mean",
        seed=args.seed, batch_size=args.batch_size, warm_start_batch_size=args.batch_size,
        lambda_initial=1.0, lambda_decay=.5, search_cost_scale_eta=1.0,
        observation_budget_fraction=args.budget_fraction, boundary_z_padding_extra=2.0,
        effective_cost_bin_ratio=2.0,
        boundary_grid=RadialGittinsGrid(z_size=129, delta_size=129, state_size=129, boundary_margin_cells=4),
        boundary_cache=RadialGittinsBoundaryCache(cache_dir=args.outdir / "dp_cache"),
        record_trace=True, record_recommendation_trajectory=True,
        recommendation_checkpoint_interval=None, recommendation_changes_only=True,
        defer_recommendation_diagnostics=True, halt_on_gittins_stop=True,
    )
    run = deployment_cost_view(compact_lcb_run(result))
    acquired = [(models[arm], q) for arm, event in physical_pulls(result.trace) for q in event["question_ids"]]
    assert len(set(acquired)) == len(acquired) == run["evaluations"]
    assert math.isclose(math.fsum(table[m][q].cost for m, q in acquired), run["cost_usd"], rel_tol=1e-12)
    assert math.isclose(run["bruteforce_search_cost_usd"], metadata["full_acquisition_cost_usd"], rel_tol=1e-12)
    selected = set(run["points"][-1]["selected_arm_indices"])
    frontier = set(run["full_data_pareto_arm_indices"])
    summary = {
        "seed": args.seed, "matrix_shape": metadata["shape"], "replicates_per_task": 3,
        "batch_size": args.batch_size, "warm_start_batch_size": args.batch_size,
        "evaluated_task_cells": run["evaluations"], "historical_runs_revealed": 3 * run["evaluations"],
        "historical_search_cost_usd": run["cost_usd"], "full_historical_cost_usd": run["bruteforce_search_cost_usd"],
        "historical_cost_fraction": run["cost_fraction"], "stop_reason": run["stop_reason"],
        "selected_count": len(selected), "true_frontier_count": len(frontier),
        "selected_configs": [models[i] for i in sorted(selected)],
        "precision": len(selected & frontier) / len(selected) if selected else 0,
        "recall": len(selected & frontier) / len(frontier) if frontier else 0,
        "relative_hv_regret": run["points"][-1]["relative_hv_regret"],
        "policy_wall_time_seconds": run["policy_wall_time_seconds"],
        "new_api_calls": 0, "new_api_spend_usd": 0,
        "observation_budget_fraction": args.budget_fraction,
    }
    payload = {
        "config": {"dataset": metadata["dataset"], "source": metadata["source"],
                   "acquisition_target": "finite_benchmark_mean",
                   "input_sha256": hashes, "seed": args.seed, "batch_size": args.batch_size,
                   "warm_start_batch_size": args.batch_size, "observation_budget_fraction": args.budget_fraction},
        "interpretation": {"independent_tasks": len(questions), "replicates_per_task": 3,
                           "llm_api_calls": 0, "new_api_spend_usd": 0,
                           "engine_cost_coordinate": "three-run sum; a uniform 3x scaling of mean deployment cost",
                           "reported_cost_coordinate": "single-run mean; search-cost accounting retains the three-run sum"},
        "observed_task_cells": [{"model_name": m, "question_id": q, "historical_acquisition_cost_usd": table[m][q].cost}
                                for m, q in acquired],
        "run": run, "summary": summary,
    }
    for path, value in ((output, payload), (summary_output, summary)):
        path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(output, flush=True)


if __name__ == "__main__":
    main()
