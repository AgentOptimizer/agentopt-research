"""Build the Terminal-Bench 2.0 task means from the pinned HarnessTax release."""

import argparse
from collections import defaultdict
import hashlib
import io
import math
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq

from data.extract_harness_tax_matrices import REPLICATES, dump, sha, write_csv


REVISION = "3131f466576ff8f6fd746d71e36d548efbccdb76"
SOURCE = f"https://huggingface.co/datasets/melissapan/harnesstax/resolve/{REVISION}/runs.parquet"
SOURCE_SHA256 = "314d4e0deac3dc2e4025ce57b58548145800945b71123f71e2d311fb1299199f"
OUTPUT = Path(__file__).parent / "harness_tax" / "terminal_bench_2_task_mean"
HARNESS_NAMES = {"cc": "claude-code", "codex": "codex", "pi": "pi"}


def export(raw, output):
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected HarnessTax runs.parquet digest")
    runs = pq.read_table(
        io.BytesIO(raw),
        columns=["harness", "model_id", "task", "replicate_or_slot", "run_key",
                 "score", "cost_usd", "cost_status"],
        filters=[("study", "=", "end-to-end"), ("benchmark", "=", "tb2")],
    ).to_pylist()
    cells = defaultdict(dict)
    run_ids = set()
    for run in runs:
        key = (run["harness"], run["model_id"], run["task"])
        rep = int(run["replicate_or_slot"])
        if rep in cells[key] or run["run_key"] in run_ids:
            raise ValueError(f"Duplicate observation at {key}, replicate {rep}")
        score, cost = run["score"], run["cost_usd"]
        if (run["cost_status"] != "complete" or cost is None or not math.isfinite(cost)
                or cost < 0 or score not in (0, 1)):
            raise ValueError(f"Invalid score or cost at {key}, replicate {rep}")
        cells[key][rep] = (score, cost)
        run_ids.add(run["run_key"])

    models = sorted({m for _, m, _ in cells})
    tasks = sorted({t for _, _, t in cells})
    if ({h for h, _, _ in cells} != HARNESS_NAMES.keys() or len(models) != 8
            or len(tasks) != 30 or len(runs) != 2160):
        raise ValueError("Unexpected end-to-end TB2 population")
    configs, scores, deployment, acquisition = [], [], [], []
    for h, harness in HARNESS_NAMES.items():
        for model in models:
            name = f"harness={harness} + model={model}"
            configs.append({"model_name": name, "config": {"harness": harness, "model": model},
                            "source_harness": h})
            score_row, mean_row, sum_row = [name], [name], [name]
            for task in tasks:
                repeats = cells[h, model, task]
                if set(repeats) != set(REPLICATES):
                    raise ValueError(f"Expected replicates 1, 2 and 3 for {(h, model, task)}")
                total = math.fsum(cost for _, cost in repeats.values())
                score_row.append(sum(score for score, _ in repeats.values()) / len(repeats))
                mean_row.append(total / len(repeats))
                sum_row.append(total)
            scores.append(score_row)
            deployment.append(mean_row)
            acquisition.append(sum_row)

    output.mkdir(parents=True, exist_ok=True)
    header = ["model_name", *(f"question_{i}" for i in range(len(tasks)))]
    matrices = {"accuracy_matrix.csv": scores, "cost_matrix_usd.csv": deployment,
                "acquisition_cost_matrix_usd.csv": acquisition}
    for filename, rows in matrices.items():
        write_csv(output / filename, header, rows)
    dump(output / "configs.json", configs)
    dump(output / "questions.json", [
        {"question_id": i, "task_id": t, "replicates": list(REPLICATES)}
        for i, t in enumerate(tasks)
    ])
    dump(output / "metadata.json", {
        "dataset": "HarnessTax Terminal-Bench 2.0", "aggregation": "three_replicate_task_mean",
        "source": {"url": SOURCE, "revision": REVISION, "sha256": SOURCE_SHA256,
                   "study": "end-to-end", "benchmark": "tb2", "license": "CC BY 4.0"},
        "shape": [len(configs), len(tasks)], "replicates_per_task": len(REPLICATES),
        "source_observation_count": len(runs), "cost_status": "complete for every run",
        "deployment_cost_field": "cost_matrix_usd.csv: mean recorded model USD per run at paper prices",
        "acquisition_cost_field": "acquisition_cost_matrix_usd.csv: sum of three recorded run costs",
        "full_acquisition_cost_usd": math.fsum(r["cost_usd"] for r in runs),
        "files_sha256": {f: sha(output / f) for f in (*matrices, "configs.json", "questions.json")},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local pinned runs.parquet for offline extraction")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.source:
        raw = args.source.read_bytes()
    else:
        with urlopen(SOURCE, timeout=60) as response:
            raw = response.read()
    export(raw, args.output)


if __name__ == "__main__":
    main()
