"""Twenty-seed research comparison on three-replicate HarnessTax task means."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import csv
from dataclasses import replace
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
DATA = ROOT / "data/harness_tax/swe_bench_lite_task_mean"
OUTPUT = ROOT / "experiments/combined_objective/results/harness_tax_task_mean_20seed"
METHODS = ("radial_gittins", "ege_sh", "ape_k", "qnehvi", "random_configurations", "random_questions")
SEEDS = tuple(range(42, 62))
TARGETS = np.linspace(0, .30, 61)
METRICS = ("hv_regret", "generational_distance", "inverted_generational_distance", "precision", "recall")
SOURCE_FILES = (
    "experiments/combined_objective/run_harness_tax_comparison.py",
    "experiments/combined_objective/run_harness_tax_task_mean_pilot.py",
    "experiments/combined_objective/offline_radial_gittins.py",
    "experiments/combined_objective/offline_pareto_baselines.py",
    "experiments/combined_objective/offline_multiobjective_random_search.py",
    "experiments/combined_objective/ablation_metrics.py",
    "src/agentopt/model_selection/radial_gittins.py",
    "src/agentopt/model_selection/radial_gittins_dp.py",
    "src/agentopt/model_selection/pareto_identification.py",
    "src/agentopt/model_selection/qnehvi.py",
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protocol(data):
    metadata = json.loads((data / "metadata.json").read_text(encoding="utf-8"))
    return {
        "dataset": "HarnessTax SWE-bench Lite v14, 21 configurations x 30 tasks",
        "source": metadata["source"], "aggregation": metadata["aggregation"],
        "replicates_per_cell": 3, "batch_size": 2, "gittins_warm_start_questions": 2,
        "gittins_directions": [[0., 1.], [1., 0.]], "gittins_prior_variances": "warm/warm",
        "gittins_recommendation_rule": "finite_lcb", "gittins_beta": 1.,
        "gittins_grid_size": 129, "gittins_eta": 1., "gittins_eta_decay": .5,
        "gittins_cost_bin_ratio": 2., "gittins_padding": 2.,
        "qnehvi_mc_samples": 64, "qnehvi_refit_every": 32,
        "observation_budget_fraction": 1., "display_cost_fraction": [0., .30],
        "cost_checkpoint_step": .005,
        "checkpoint_rule": "latest completed recommendation at or below target; no initial backfill; carry terminal recommendation",
        "deployment_cost_unit": "mean standardized USD per single run",
        "search_cost_unit": "three-run sum for each observed task cell",
        "metric_space": "quality and c_ref/(c_ref+mean deployment USD); c_ref is the full-data median positive row mean",
        "metric_set": "GD and IGD score every returned configuration, including truly dominated returns",
        "input_sha256": {name: digest(data / name) for name in (*metadata["files_sha256"], "metadata.json")},
        "source_sha256": {name: digest(ROOT / name) for name in SOURCE_FILES},
        "dependencies": {name: importlib.metadata.version(name)
                         for name in ("numpy", "scipy", "torch", "botorch", "gpytorch")},
        "llm_api_calls": 0, "new_api_spend_usd": 0,
    }


def truth_space(models, questions, table):
    from experiments.combined_objective.ablation_metrics import evaluation_space, nondominated_indices
    # Integer successes over the original 90 runs avoid floating-point tie
    # differences between summing thirds and summing binary source outcomes.
    raw = np.asarray([
        [round(3 * math.fsum(table[m][q].score for q in questions)) / (3 * len(questions)),
         math.fsum(table[m][q].cost for q in questions) / (3 * len(questions))]
        for m in models
    ])
    normalized, front, cost_reference, hv = evaluation_space(raw)
    front_indices = set(nondominated_indices(normalized).tolist())
    return {"raw": raw, "normalized": normalized, "front": front, "hv": hv,
            "cost_reference": cost_reference, "front_indices": front_indices}


def selection_metrics(selected, truth):
    from experiments.combined_objective.ablation_metrics import score_selection
    selected = tuple(sorted(set(map(int, selected))))
    result = score_selection(selected, truth["normalized"], truth["front"], truth["hv"])
    overlap = len(set(selected) & truth["front_indices"])
    result.update(precision=overlap / len(selected) if selected else None,
                  recall=overlap / len(truth["front_indices"]))
    return {key: (float(value) if value is not None and math.isfinite(value) else None)
            for key, value in result.items()}


def latest_point(points, target):
    return next((p for p in reversed(points) if p["cost_fraction"] <= target + 1e-12), None)


@contextmanager
def warm_quality_prior(engine):
    original = engine.fit_empirical_bayes_warm_start
    def fit(*args, **kwargs):
        calibration = original(*args, **kwargs)
        variance = calibration.prior_var.copy()
        variance[0] = max(float(np.var(calibration.batch_observations[:, 0], ddof=1)), 1e-12)
        return replace(calibration, prior_var=variance)
    engine.fit_empirical_bayes_warm_start = fit
    try:
        yield
    finally:
        engine.fit_empirical_bayes_warm_start = original


def run_one(job):
    method, seed, data_text, output_text = job
    data, output = Path(data_text), Path(output_text)
    destination = output / "runs" / method / f"seed_{seed}.json"
    config = protocol(data)
    if destination.exists():
        saved = json.loads(destination.read_text(encoding="utf-8"))
        if saved["protocol"] != config:
            raise ValueError(f"Existing run has a different protocol or source: {destination}")
        return {"method": method, "seed": seed, "cached": True}
    from experiments.combined_objective.run_harness_tax_task_mean_pilot import load_task_mean_view
    models, questions, table, metadata = load_task_mean_view(data)
    truth = truth_space(models, questions, table)
    full_cost = metadata["full_acquisition_cost_usd"]
    points, ledger, details = [], [], {}
    started = time.perf_counter()

    def point(cost, evaluations, selected, event):
        points.append({"cost_fraction": float(cost / full_cost), "cost_usd": float(cost),
                       "evaluations": int(evaluations), "selected_arm_indices": sorted(map(int, selected)),
                       "event": event, **selection_metrics(selected, truth)})

    if method == "radial_gittins":
        from experiments.combined_objective import offline_radial_gittins as engine
        from experiments.combined_objective.compare_lcb_recommendations import physical_pulls
        from agentopt.model_selection.radial_gittins_dp import RadialGittinsBoundaryCache, RadialGittinsGrid
        with warm_quality_prior(engine):
            result = engine.simulate_radial_gittins(
                models, questions, table, directions=((0., 1.), (1., 0.)), anytime=True,
                direction_scheduler="round_robin", eta_decay_schedule="direction_stop",
                recommendation_rule="finite_lcb", recommendation_beta=1., recommendation_min_samples=0,
                question_order="independent", warm_start_question_order="independent", cost_model="raw_mean",
                seed=seed, batch_size=2, warm_start_batch_size=2,
                lambda_initial=1., lambda_decay=.5, search_cost_scale_eta=1.,
                observation_budget_fraction=1., boundary_z_padding_extra=2., effective_cost_bin_ratio=2.,
                boundary_grid=RadialGittinsGrid(z_size=129, delta_size=129, state_size=129, boundary_margin_cells=4),
                boundary_cache=RadialGittinsBoundaryCache(cache_dir=output / "dp_cache" / f"seed_{seed}"),
                record_trace=True, record_recommendation_trajectory=True,
                recommendation_changes_only=True, recommendation_checkpoint_interval=None,
                defer_recommendation_diagnostics=True, halt_on_gittins_stop=True,
            )
        engine.materialize_recommendation_diagnostics(result)
        for snapshot in [result.recommendation_initial_snapshot, *result.recommendation_trajectory,
                         result.recommendation_final_snapshot]:
            point(snapshot.cumulative_search_cost_usd, snapshot.cumulative_evaluations,
                  snapshot.selected_arm_indices, snapshot.event)
        ledger = [[arm, q] for arm, event in physical_pulls(result.trace) for q in event["question_ids"]]
        details = {"stop_reason": result.stop_reason, "evaluations": result.total_evaluations,
                   "search_cost_usd": result.total_cost,
                   "prior_variance": result.params["prior_variance"],
                   "obs_noise_variance": result.params["obs_noise_variance"],
                   "engine_cost_reference_usd": result.cost_reference_usd,
                   "direction_eta_events": result.direction_eta_events}
    elif method in ("ege_sh", "ape_k", "qnehvi"):
        from experiments.combined_objective import offline_pareto_baselines as baseline
        original_pull = baseline._QuestionPuller.pull
        def pull(puller, arm, count):
            available = list(puller.remaining[int(arm)])
            actual = original_pull(puller, arm, count)
            ledger.extend([[int(arm), q] for q in reversed(available[-actual:])] if actual else [])
            return actual
        audit = {"acquisition_calls": 0, "failures": []}
        if method == "qnehvi":
            import torch
            torch.set_num_threads(1)
            from agentopt.model_selection import qnehvi
            original_acquisition = qnehvi.select_qnehvi_index
            def acquire(*args, **kwargs):
                audit["acquisition_calls"] += 1
                try:
                    return original_acquisition(*args, **kwargs)
                except Exception as error:
                    audit["failures"].append(repr(error))
                    raise
            qnehvi.select_qnehvi_index = acquire
        baseline._QuestionPuller.pull = pull
        try:
            result = baseline.simulate_pareto_baseline(
                models, questions, table, method=method, seed=seed, batch_size=2,
                observation_budget_fraction=1., record_recommendation_trajectory=True,
                qnehvi_mc_samples=64, qnehvi_refit_every=32,
            )
        finally:
            baseline._QuestionPuller.pull = original_pull
            if method == "qnehvi":
                qnehvi.select_qnehvi_index = original_acquisition
        if audit["failures"]:
            raise RuntimeError(f"Reject qNEHVI run with fallback acquisitions: {audit}")
        for snapshot in result.recommendation_trajectory:
            point(snapshot.cumulative_search_cost_usd, snapshot.cumulative_evaluations,
                  snapshot.selected_arm_indices, snapshot.event)
        details = {"stop_reason": result.stop_reason, "evaluations": result.total_evaluations,
                   "search_cost_usd": result.total_search_cost_usd, "params": result.params,
                   "qnehvi_audit": audit if method == "qnehvi" else None}
    else:
        from experiments.combined_objective.offline_multiobjective_random_search import simulate_multiobjective_random_search
        count = len(models) if method == "random_configurations" else len(questions)
        # Mid-bin fractions select exactly k arms/questions under the existing
        # ceil rule. Reusing the seed yields the same nested random prefixes.
        for k in range(1, count + 1):
            result = simulate_multiobjective_random_search(
                models, questions, table, version=method, budget_fraction=(k - .5) / count, seed=seed,
            )
            point(result.total_search_cost_usd, result.total_evaluations, result.selected_arm_indices, method)
        ledger = [[arm, q] for arm in result.sampled_arm_indices for q in result.sampled_question_ids]
        details = {"stop_reason": "all_arms_exhausted", "evaluations": result.total_evaluations,
                   "search_cost_usd": result.total_search_cost_usd}

    if len(ledger) != len({tuple(cell) for cell in ledger}) or len(ledger) != details["evaluations"]:
        raise AssertionError("Duplicate or missing physical observations")
    if not math.isclose(math.fsum(table[models[arm]][q].cost for arm, q in ledger), details["search_cost_usd"], rel_tol=1e-12):
        raise AssertionError("Search-cost ledger does not account for all three runs")
    points.sort(key=lambda p: (p["cost_fraction"], p["evaluations"]))
    if not points or points[-1]["evaluations"] != details["evaluations"]:
        raise AssertionError("Final recommendation snapshot is missing")
    payload = {"method": method, "seed": seed, "protocol": config, "models": models,
               "raw_truth_vectors": truth["raw"].tolist(), "true_frontier": sorted(truth["front_indices"]),
               "metric_cost_reference_usd": truth["cost_reference"], "ground_truth_hypervolume": truth["hv"],
               "full_search_cost_usd": full_cost, "points": points, "acquisition_ledger": ledger,
               "details": details, "elapsed_seconds": time.perf_counter() - started}
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return {"method": method, "seed": seed, "cached": False, "seconds": payload["elapsed_seconds"],
            "cost_fraction": points[-1]["cost_fraction"], "evaluations": details["evaluations"]}


def aggregate(output, methods=METHODS, seeds=SEEDS):
    rows, counts, summaries = [], [], []
    expected_protocol = None
    for method in methods:
        runs = [json.loads((output / "runs" / method / f"seed_{s}.json").read_text(encoding="utf-8")) for s in seeds]
        if expected_protocol is None:
            expected_protocol = runs[0]["protocol"]
        if any(run["protocol"] != expected_protocol for run in runs):
            raise ValueError("Mixed protocols in aggregation")
        if any(run["method"] != method or run["seed"] != seed for run, seed in zip(runs, seeds)):
            raise ValueError("Incorrect method or seed identity in saved run")
        for target in TARGETS:
            selected_points = [latest_point(run["points"], float(target)) for run in runs]
            for metric in METRICS:
                values = [p[metric] for p in selected_points if p is not None and p[metric] is not None]
                rows.append({"method": method, "metric": metric, "cost_fraction": float(target),
                             "n": len(values), "mean": float(np.mean(values)) if values else "",
                             "two_se": 2 * float(np.std(values, ddof=1)) / math.sqrt(len(values)) if len(values) > 1 else (0. if values else "")})
        for seed, run in zip(seeds, runs):
            p = latest_point(run["points"], .30)
            if p is None:
                raise ValueError(f"No available 30%-cost recommendation: {method}/{seed}")
            summaries.append({"method": method, "seed": seed, "target_cost_fraction": .30,
                              "snapshot_cost_fraction": p["cost_fraction"], "evaluations": p["evaluations"],
                              "recommendation_size": len(p["selected_arm_indices"]),
                              **{key: p[key] for key in METRICS}})
            for arm in p["selected_arm_indices"]:
                counts.append({"method": method, "seed": seed, "arm_index": arm,
                               "model_name": run["models"][arm], "snapshot_cost_fraction": p["cost_fraction"]})
    for name, data in (("curve_summary.csv", rows), ("checkpoint_30pct_by_seed.csv", summaries),
                       ("frontier_30pct_selections.csv", counts)):
        with (output / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader(); writer.writerows(data)
    (output / "aggregate_manifest.json").write_text(json.dumps({
        "methods": list(methods), "seeds": list(seeds), "run_count": len(methods) * len(seeds),
        "protocol": runs[0]["protocol"], "all_methods_have_all_seeds": True,
        "uncertainty": "mean +/- 2 sample standard errors across available matched seeds",
        "no_initial_backfill": True, "terminal_recommendations_carried": True,
    }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--outdir", type=Path, default=OUTPUT)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    failures = []
    if not args.aggregate_only:
        jobs = [(m, s, str(args.data.resolve()), str(args.outdir.resolve())) for s in args.seeds for m in args.methods]
        print(f"Research replay: {len(jobs)} runs, {args.workers} local workers, zero new API calls.", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_one, job): job for job in jobs}
            for index, future in enumerate(as_completed(futures), 1):
                job = futures[future]
                try:
                    print(json.dumps({"completed": index, "total": len(jobs), **future.result()}), flush=True)
                except Exception:
                    error = {"method": job[0], "seed": job[1], "traceback": traceback.format_exc()}
                    failures.append(error)
                    print(json.dumps(error), flush=True)
        if failures:
            (args.outdir / "failed_jobs.json").write_text(json.dumps(failures, indent=2) + "\n", encoding="utf-8")
            raise RuntimeError(f"{len(failures)} runs failed; no incomplete comparison will be plotted")
    aggregate(args.outdir, args.methods, args.seeds)
    print(f"Complete: {args.outdir}", flush=True)


if __name__ == "__main__":
    main()
