"""Run the existing two-axis G0 protocol on frozen HarnessTax outcomes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from agentopt.model_selection.radial_gittins_dp import RadialGittinsBoundaryCache, RadialGittinsGrid
from experiments.combined_objective.compare_lcb_recommendations import compact_lcb_run
from experiments.combined_objective.offline_radial_gittins import load_scope, simulate_radial_gittins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Explicit legacy attempt-level dataset; defaults to the task-mean pilot")
    parser.add_argument("--outdir", type=Path, default=ROOT / "experiments/combined_objective/results/harness_tax_pilot")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget-fraction", type=float, default=.30,
                        help="Configuration-observation fraction, not a hard USD fraction")
    args = parser.parse_args()
    if args.data is None:
        from experiments.combined_objective.run_harness_tax_task_mean_pilot import main as run_task_mean
        run_task_mean(["--seed", str(args.seed), "--outdir", str(args.outdir),
                       "--budget-fraction", str(args.budget_fraction)])
        return
    args.outdir.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.data / "metadata.json").read_text(encoding="utf-8"))
    if metadata["column_unit"] != "task_id and replicate; three replicates do not constitute three distinct tasks":
        raise ValueError("Unexpected observation semantics")
    hashes = {name: hashlib.sha256((args.data / name).read_bytes()).hexdigest()
              for name in ("accuracy_matrix.csv", "cost_matrix_usd.csv", "configs.json", "questions.json", "metadata.json")}
    output = args.outdir / f"seed_{args.seed}.json"
    if output.exists():
        raise ValueError(f"Refusing to overwrite existing pilot output: {output}")
    models, observations, table = load_scope(str(args.data))
    print(f"Offline G0 pilot: {len(models)} configurations x {len(observations)} task-replicate observations; no API calls.", flush=True)
    result = simulate_radial_gittins(
        models, observations, table, directions=((0.0, 1.0), (1.0, 0.0)),
        anytime=True, direction_scheduler="round_robin", eta_decay_schedule="direction_stop",
        recommendation_rule="finite_lcb", recommendation_beta=1.0, recommendation_min_samples=0,
        question_order="independent", warm_start_question_order="independent", cost_model="raw_mean",
        seed=args.seed, batch_size=4, warm_start_batch_size=4,
        lambda_initial=1.0, lambda_decay=.5, search_cost_scale_eta=1.0,
        observation_budget_fraction=args.budget_fraction, boundary_z_padding_extra=2.0,
        effective_cost_bin_ratio=2.0,
        boundary_grid=RadialGittinsGrid(z_size=129, delta_size=129, state_size=129, boundary_margin_cells=4),
        boundary_cache=RadialGittinsBoundaryCache(cache_dir=args.outdir / "dp_cache"),
        record_trace=True, record_recommendation_trajectory=True,
        recommendation_checkpoint_interval=None, recommendation_changes_only=True,
        defer_recommendation_diagnostics=True, halt_on_gittins_stop=True,
    )
    run = compact_lcb_run(result)
    payload = {"config": {"dataset": "harness_tax_swe_bench_lite", "source": metadata["source"],
                           "input_sha256": hashes, "seed": args.seed,
                           "observation_budget_fraction": args.budget_fraction,
                           "protocol": "existing G0 exact axes, real acquisition cost, finite LCB beta=1, independent warm/tail, grid=129"},
               "interpretation": {"independent_tasks": 30, "replicates_per_task": 3,
                                  "llm_api_calls": 0, "new_api_spend_usd": 0,
                                  "costs_are_historical_replay_accounting": True,
                                  "purpose": "one-seed integration pilot; not a multi-seed comparison"},
               "run": run}
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "stop_reason": run["stop_reason"],
                      "run_keys": list(run), "new_api_spend_usd": 0}), flush=True)


if __name__ == "__main__":
    main()
