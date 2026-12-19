"""Build AgentOpt matrices from the published final-run table (stdlib only)."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen


REVISION = "92ffbd7daf5ce7bc4b1e996e962a46ca52876820"
SOURCE = f"https://huggingface.co/datasets/yixuanli97/finding-the-right-fit/resolve/{REVISION}/results/task_level.tsv"
SHA256 = "83e9ad5c50cd71cd517bfe975ef8030babee49bfdadeba48eeee0952d1ca0b0d"
BENCHMARKS = {
    "ALE-CLI": ("ale_cli", 99),
    "Terminal-Bench 4": ("terminal_bench_4", 63),
    "TUA-Bench": ("tua_bench", 120),
}
METRICS = {
    "reward": "accuracy_matrix.csv",
    "cost_usd": "cost_matrix_usd.csv",
    "agent_seconds": "latency_matrix_seconds.csv",
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def export_benchmark(target, benchmark, rows, expected_tasks):
    cells = {(r["harness"], r["model"], r["task_id"]): r for r in rows}
    pairs = sorted({(h, m) for h, m, _ in cells})
    tasks = sorted({t for _, _, t in cells})
    if (len(pairs), len(tasks)) != (22, expected_tasks) or len(rows) != len(cells):
        raise ValueError(f"Unexpected published grid for {benchmark}")
    if len(cells) != len(pairs) * len(tasks):
        raise ValueError(f"Incomplete configuration-task grid for {benchmark}")
    configs = [
        {"model_name": f"harness={h} + model={m}", "config": {"harness": h, "model": m}}
        for h, m in pairs
    ]
    questions = {f"question_{i}": {"task_id": task} for i, task in enumerate(tasks)}
    target.mkdir(parents=True, exist_ok=True)
    write_json(target / "configs.json", configs)
    write_json(target / "questions.json", questions)
    for field, filename in METRICS.items():
        with (target / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["model_name", *questions])
            for (h, m), config in zip(pairs, configs, strict=True):
                writer.writerow([config["model_name"], *(cells[h, m, t][field] for t in tasks)])
    write_json(target / "metadata.json", {
        "benchmark": benchmark, "source": SOURCE, "source_sha256": SHA256,
        "license": "CC BY-NC 4.0", "shape": [len(pairs), len(tasks)],
        "source_field_to_matrix": METRICS, "unit": "one final scored run per pairing and task",
        "missing_cells": {field: sum(r[field] == "" for r in rows) for field in METRICS},
        "unresolved_zero_count": sum(r["reward_status"] == "unresolved_zero" for r in rows),
        "complete_three_objective_tasks": [
            t for t in tasks if all(cells[h, m, t][f] != "" for h, m in pairs for f in METRICS)
        ],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local copy of the pinned task_level.tsv")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "finding_the_right_fit")
    args = parser.parse_args()
    if args.source:
        raw = args.source.read_bytes()
    else:
        with urlopen(SOURCE, timeout=60) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Published task_level.tsv checksum mismatch")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8")), delimiter="\t"))
    for benchmark, (name, task_count) in BENCHMARKS.items():
        selected = [r for r in rows if r["benchmark"] == benchmark]
        export_benchmark(args.output / name, benchmark, selected, task_count)


if __name__ == "__main__":
    main()
