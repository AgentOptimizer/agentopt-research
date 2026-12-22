"""Export FrontierHarness Eval v1.1 results in AgentOpt matrix format."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from urllib.error import URLError
from urllib.request import Request, urlopen

SOURCE_URL = "https://frontierharness.org/api/live"
SOURCE_SHA256 = "03465cdb1b8cdeeee334e2b5be337b34112c432ff4cc068f44dc396c63b37ad8"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "experiments/data/frontier_harness_eval_v1_1"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def download_snapshot():
    request = Request(SOURCE_URL, headers={"User-Agent": "AgentOpt-Research/1.0", "Accept": "application/json"})
    try:
        with urlopen(request, timeout=30) as response:
            raw = response.read()
    except (URLError, TimeoutError) as exc:
        raise SystemExit(f"Could not download {SOURCE_URL}: {exc}") from exc
    return raw


def read_snapshot(path):
    if path is None:
        raw = download_snapshot()
    elif path.suffix == ".gz":
        with gzip.open(path, "rb") as handle:
            raw = handle.read()
    else:
        raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SOURCE_SHA256:
        raise SystemExit(
            f"FrontierHarness snapshot checksum mismatch. Expected {SOURCE_SHA256}, got {digest}. "
            "The API response may have changed."
        )
    return json.loads(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="Directory for the generated matrices and audit files (default: %(default)s)")
    parser.add_argument("--snapshot", type=Path, help="Pinned local JSON or JSON.gz snapshot")
    args = parser.parse_args()
    output_dir = args.output_dir
    snapshot = read_snapshot(args.snapshot)
    tasks, harnesses, models = (snapshot[key] for key in ("tasks", "harnesses", "models"))
    attempts = snapshot["attempts"]
    configs = [
        {"model_name": f"harness={harness['id']} + model={model['id']}",
         "config": {"harness": harness["id"], "model": model["id"]},
         "harness_version": harness["version"], "model_id": model["model_id"]}
        for harness in harnesses for model in models
    ]
    trials = {}
    missing = []
    corrected = 0
    for values in snapshot["finished"]:
        row = dict(zip(snapshot["finished_fields"], values, strict=True))
        harness, model, task, attempt = (row[key] for key in ("harness", "model", "task", "attempt"))
        config = harness * len(models) + model
        key = (config, task, attempt)
        outcome = snapshot["outcomes"][row["outcome"]]
        if key in trials or outcome not in {"pass", "fail", "timeout"}:
            raise ValueError(f"Invalid scored trial: {key}, {outcome}")
        flagged_pass = outcome == "pass" and row["lookup"] > 0
        corrected += flagged_pass
        score = int(outcome == "pass" and not flagged_pass)
        trials[key] = (score, row["real_seconds"], row["cost_usd"])
        if row["cost_usd"] is None:
            missing.append({
                **row, "harness_id": harnesses[harness]["id"],
                "model_id": models[model]["id"], "task_id": tasks[task]["name"],
                "raw_outcome": outcome, "official_score": score,
                "error_type": snapshot["error_types"][row["error"]] if row["error"] >= 0 else "",
            })

    task_ids = list(range(len(tasks)))
    expected = {(config, task, attempt) for config in range(len(configs))
                for task in task_ids for attempt in range(1, attempts + 1)}
    if trials.keys() != expected or not missing:
        raise ValueError("Unexpected v1.1 trial grid or cost coverage")
    missing.sort(key=lambda row: (row["model_id"], row["harness_id"], row["task_id"], row["attempt"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "missing_cost_trials.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(missing[0]))
        writer.writeheader()
        writer.writerows(missing)

    missing_tasks = {row["task"] for row in missing}
    complete_tasks = [task for task in task_ids if task not in missing_tasks]
    provenance = {
        "source": SOURCE_URL,
        "scoring_source": "https://frontierharness.org/js/live.js",
        "snapshot_version": snapshot["version"], "source_sha256": SOURCE_SHA256,
        "flagged_passes_scored_as_failures": corrected,
    }
    write_json(output_dir / "cost_audit.json", {
        **provenance, "scored_trials": len(trials), "missing_cost_trials": len(missing),
        "affected_tasks": len(missing_tasks),
        "affected_configurations": len({(r["harness"], r["model"]) for r in missing}),
        "affected_configuration_task_cells": len({(r["harness"], r["model"], r["task"]) for r in missing}),
        "all_three_token_fields_missing": sum(all(r[k] is None for k in (
            "input_tokens", "cached_tokens", "output_tokens")) for r in missing),
        "by_model": Counter(r["model_id"] for r in missing),
        "by_harness": Counter(r["harness_id"] for r in missing),
        "by_task": Counter(r["task_id"] for r in missing),
        "by_raw_outcome": Counter(r["raw_outcome"] for r in missing),
        "by_official_score": Counter(r["official_score"] for r in missing),
        "by_error_type": Counter(r["error_type"] or "none" for r in missing),
        "complete_task_ids": [tasks[t]["name"] for t in complete_tasks],
    })

    target = output_dir / "task_mean"
    target.mkdir(exist_ok=True)
    columns = [f"question_{task}" for task in task_ids]
    repeats = range(1, attempts + 1)
    write_json(target / "configs.json", configs)
    write_json(target / "questions.json", {
        column: {**tasks[task], "task_index": task, "attempts": list(repeats)}
        for column, task in zip(columns, task_ids, strict=True)
    })
    metrics = ("accuracy_matrix.csv", "latency_matrix_seconds.csv", "cost_matrix_usd.csv")
    # One set of attempts per cell supplies every objective and its search charge.
    rows = {name: [] for name in (*metrics, "cost_observation_counts.csv")}
    histogram = Counter()
    for i, config in enumerate(configs):
        for matrix_rows in rows.values():
            matrix_rows.append([config["model_name"]])
        for task in task_ids:
            samples = [trials[i, task, rep] for rep in repeats]
            complete = [sample for sample in samples
                        if all(value is not None and math.isfinite(value) for value in sample)]
            histogram[len(complete)] += 1
            rows["cost_observation_counts.csv"][-1].append(len(complete))
            for metric, name in enumerate(metrics):
                rows[name][-1].append(mean(sample[metric] for sample in complete) if complete else None)

    for name, matrix_rows in rows.items():
        with (target / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["model_name", *columns])
            writer.writerows(matrix_rows)
    coverage = dict(sorted(histogram.items()))
    write_json(target / "metadata.json", {
        **provenance, "shape": [len(configs), len(task_ids)],
        "unit": "one configuration and task, means over attempts with valid score, time and cost together",
        "attempts_per_task": attempts, "cells_by_observed_attempt_count": {name: coverage for name in metrics},
        "retained_attempts": sum(count * n_cells for count, n_cells in histogram.items()),
        "shared_denominator": "cost_observation_counts.csv",
        "latency": "real_seconds, mean end-to-end wall-clock duration in seconds per retained attempt",
        "cost": "mean model USD per retained attempt",
        "acquisition_cost": "cost_matrix_usd.csv multiplied cellwise by cost_observation_counts.csv",
    })

    print(f"Wrote FrontierHarness matrices and cost audit to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
