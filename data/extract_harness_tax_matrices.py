#!/usr/bin/env python3
"""Extract pinned HarnessTax selected attempts into offline response matrices.

Only static Hugging Face artifacts are read. No model, harness, patch, or
evaluation command is executed. Source downloads live in ignored experiments/data.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
REPO = "melissapan/swe-bench-lite-agent-traces-v14"
REVISION = "2cdf7f3c08052508330cf99dc600c6a00ea89bff"
INDEX_SHA256 = "46229c6101427587c1ba4c9a96bd1f9137db6412636ac5431a0698e82224e88e"
MANIFEST_SHA256 = "54ee7197f43304b9e5e814eec76352911f124ace19e149816506fb2e39a39c5f"
HARNESS_ORDER = ("claude-code", "codex", "pi")
REPLICATES = (1, 2, 3)
DEFAULT_SOURCE = ROOT / "experiments/data/harness_tax" / REVISION
DEFAULT_OUTPUT = ROOT / "data/harness_tax"
SOURCE_FILES = ("README.md", "SCHEMA.md", "release-config.json", "release-diff.json",
                "validation-report.json", "data/traces.jsonl", "data/lineage.jsonl")
MATRIX_FIELDS = {
    "accuracy_matrix.csv": "resolved",
    "cost_matrix_usd.csv": "standardized_cost_usd",
    "reported_cost_matrix_usd.csv": "reported_cost_usd",
    "input_token_matrix.csv": "input_tokens",
    "cache_creation_token_matrix.csv": "cache_creation_tokens",
    "cache_read_token_matrix.csv": "cache_read_tokens",
    "output_token_matrix.csv": "output_tokens",
    "turn_count_matrix.csv": "turns",
    "reported_cost_status_matrix.csv": "cost_status",
}
ARTIFACT_FIELDS = ("trace_path", "patch_path", "bundle_manifest_path", "gateway_receipts_path",
                   "evaluation_result_path", "evaluation_report_path", "evaluation_test_output_path",
                   "source_evaluation_report_path", "source_evaluation_test_output_path")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_relative(name: str) -> PurePosixPath:
    if not isinstance(name, str) or any(char in name for char in ("\\", ":", "\0")):
        raise ValueError(f"Invalid artifact path: {name!r}")
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(part in ("..", ".") for part in path.parts):
        raise ValueError(f"Unsafe artifact path: {name!r}")
    return path


def verify_artifact(root: Path, entry: dict[str, Any]) -> None:
    path = root / safe_relative(entry["path"])
    if not path.is_file() or path.stat().st_size != entry["size_bytes"]:
        raise ValueError(f"Missing or wrong-size source artifact: {entry['path']}")
    if "sha256:" + sha(path) != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {entry['path']}")


def fetch(root: Path, name: str, entry: dict[str, Any] | None = None) -> Path:
    path = root / safe_relative(name)
    if path.exists():
        if entry is not None:
            verify_artifact(root, entry)
        return path
    request = Request(f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}",
                      headers={"User-Agent": "AgentOpt-research-HarnessTax"})
    with urlopen(request, timeout=60) as response:
        body = response.read()
    if entry and (len(body) != entry["size_bytes"] or
                  "sha256:" + hashlib.sha256(body).hexdigest() != entry["sha256"]):
        raise ValueError(f"Downloaded artifact failed integrity check: {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return path


def prepare_source(root: Path, download: bool = False):
    manifest_path = root / "release-manifest.json"
    if download:
        fetch(root, "release-manifest.json")
    if not manifest_path.is_file() or sha(manifest_path) != MANIFEST_SHA256:
        raise ValueError("Missing or unrecognized pinned release-manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = {entry["path"]: entry for entry in manifest["files"]}
    for name in SOURCE_FILES:
        if name == "validation-report.json":
            # The publisher explicitly excludes this local report from its manifest.
            if download:
                fetch(root, name)
            continue
        if download:
            fetch(root, name, entries[name])
        verify_artifact(root, entries[name])
    index = root / "data/traces.jsonl"
    if sha(index) != INDEX_SHA256:
        raise ValueError("Unexpected observation-index SHA-256")
    publication_name = manifest["provenance_path"] + "/publication.json"
    if download:
        fetch(root, publication_name, entries[publication_name])
    verify_artifact(root, entries[publication_name])
    publication = json.loads((root / publication_name).read_text(encoding="utf-8"))
    if publication["record_sha256"] != manifest["publication_record_sha256"]:
        raise ValueError("Unexpected publication authority")
    if publication["cost"]["basis"] != "frozen_standardized_token_repricing" or not publication["cost"]["standardized_pricing_applied"]:
        raise ValueError("Publication does not use the expected frozen standardized pricing")
    rows = read_jsonl(index)
    if len(rows) != manifest["summary"]["observations"]:
        raise ValueError("Observation count differs from the sealed manifest")
    for row in rows:
        if row["publication_record_sha256"] != manifest["publication_record_sha256"]:
            raise ValueError("Mixed publication authorities in the observation index")
        if row["source_manifest_record_sha256"] != manifest["source_manifest_record_sha256"]:
            raise ValueError("Mixed source manifests in the observation index")
        if row["source_repository_revision"] != manifest["source_repository_revision"]:
            raise ValueError("Mixed source revisions in the observation index")
        for path_field, hash_field in (("trace_path", "trace_sha256"),
                                      ("patch_path", "patch_sha256"),
                                      ("bundle_manifest_path", "bundle_manifest_sha256"),
                                      ("gateway_receipts_path", "gateway_receipts_sha256"),
                                      ("evaluation_result_path", "evaluation_result_sha256")):
            entry = entries.get(row[path_field])
            if entry is None or entry["sha256"] != row[hash_field]:
                raise ValueError(f"Unbound published artifact: {row[path_field]}")
    authority = {}
    for cell in publication["cells"]:
        if cell["token_observations"] != cell["outcomes_total"]:
            raise ValueError("Publication token coverage is incomplete")
        for outcome in cell["outcomes"]:
            slot = cell["harness"], cell["model_slug"], outcome["task_id"], outcome["replicate"]
            if slot in authority:
                raise ValueError("Duplicate published outcome")
            authority[slot] = outcome
    for row in rows:
        original = authority.pop((row["harness"], row["model_slug"], row["task_id"], row["replicate"]))
        for field in ("attempt_id", "standardized_cost_usd", "reported_cost_usd", "cost_status",
                      "input_tokens", "cache_creation_tokens", "cache_read_tokens", "output_tokens", "turns", "token_records"):
            if row[field] != original[field]:
                raise ValueError(f"Observation differs from publication outcome: {field}")
        if row["resolved"] is not original["success"]:
            raise ValueError("Selected verdict differs from publication outcome")
    if authority:
        raise ValueError("Some publication outcomes are absent from the observation index")
    return rows, manifest, publication


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_rows(rows: list[dict[str, Any]], *, expected_shape: tuple[int, int, int, int] | None = (3, 7, 30, 3)):
    if not rows:
        raise ValueError("Empty selected observation index")
    slots, attempts, observations = set(), set(), set()
    configurations = {}
    for row in rows:
        if type(row["resolved"]) is not bool:
            raise ValueError("resolved must be the published boolean verdict")
        if type(row["replicate"]) is not int or row["replicate"] not in REPLICATES:
            raise ValueError("Invalid replicate")
        if row["harness"] not in HARNESS_ORDER:
            raise ValueError("Unknown harness")
        if not all(isinstance(row[field], str) and row[field] for field in
                   ("task_id", "model_id", "model_slug", "model_label", "harness_label", "attempt_id", "observation_id")):
            raise ValueError("Missing identity field")
        if row["cell_id"] != f"{row['harness']}__{row['model_slug']}":
            raise ValueError("Cell identity differs from harness/model coordinates")
        slot = row["harness"], row["model_slug"], row["task_id"], row["replicate"]
        if slot in slots or row["attempt_id"] in attempts or row["observation_id"] in observations:
            raise ValueError("Duplicate selected slot, physical attempt, or observation ID")
        slots.add(slot)
        attempts.add(row["attempt_id"])
        observations.add(row["observation_id"])
        if row["cost_status"] not in ("complete", "lower_bound", "unavailable"):
            raise ValueError("Unknown cost_status")
        for field in ("standardized_cost_usd", "reported_cost_usd"):
            value = row[field]
            if value is None and field == "reported_cost_usd":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {field}")
        for field in ("input_tokens", "output_tokens", "cache_creation_tokens", "cache_read_tokens", "turns", "token_records"):
            if type(row[field]) is not int or row[field] < 0:
                raise ValueError(f"Invalid token/count field: {field}")
        for field in ARTIFACT_FIELDS:
            if row.get(field) is not None:
                safe_relative(row[field])
        identity = {field: row[field] for field in ("cell_id", "harness", "harness_label", "model_id", "model_slug", "model_label")}
        previous = configurations.setdefault(row["cell_id"], identity)
        if previous != identity:
            raise ValueError("Inconsistent metadata within one model-harness configuration")
    harnesses = {row["harness"] for row in rows}
    models = {row["model_slug"] for row in rows}
    tasks = {row["task_id"] for row in rows}
    replicates = {row["replicate"] for row in rows}
    if expected_shape and (len(harnesses), len(models), len(tasks), len(replicates)) != expected_shape:
        raise ValueError("Published population has unexpected dimensions")
    if slots != set(itertools.product(harnesses, models, tasks, replicates)):
        raise ValueError("Selected population is not a complete paired Cartesian grid")
    ordered_configs = sorted(configurations.values(), key=lambda x: (HARNESS_ORDER.index(x["harness"]), x["model_slug"]))
    for config in ordered_configs:
        config["model_name"] = f"harness={config['harness']} + model={config['model_id']}"
        config["config"] = {"harness": config["harness"], "model": config["model_id"]}
    columns = [{"question_id": i, "task_id": task, "replicate": replicate}
               for i, (task, replicate) in enumerate(itertools.product(sorted(tasks), sorted(replicates)))]
    return ordered_configs, columns


def dump(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path: Path, header: list[str], rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def export_view(directory: Path, rows: list[dict[str, Any]], configs, columns, provenance) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    by_slot = {(r["cell_id"], r["task_id"], r["replicate"]): r for r in rows}
    if not columns:
        raise ValueError("No observation columns")
    selected = [by_slot[c["cell_id"], col["task_id"], col["replicate"]] for c in configs for col in columns]
    for filename, field in MATRIX_FIELDS.items():
        values = []
        for config in configs:
            numbers = [by_slot[config["cell_id"], col["task_id"], col["replicate"]][field] for col in columns]
            if field == "resolved":
                numbers = [int(value) for value in numbers]
            values.append([config["model_name"], *numbers])
        write_csv(directory / filename, ["model_name", *(f"question_{c['question_id']}" for c in columns)], values)
    dump(directory / "configs.json", configs)
    dump(directory / "questions.json", columns)
    records_fields = sorted(set().union(*(row.keys() for row in rows)))
    with (directory / "records.csv.gz").open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
            writer = csv.DictWriter(text, fieldnames=records_fields, lineterminator="\n")
            writer.writeheader()
            for row in selected:
                writer.writerow({key: json.dumps(value, sort_keys=True) if isinstance(value, (list, dict)) else value
                                 for key, value in row.items()})
    task_groups = defaultdict(list)
    for row in selected:
        task_groups[row["cell_id"], row["task_id"]].append(row)
    config_by_cell = {c["cell_id"]: c for c in configs}
    task_summary = []
    for (cell, task), group in sorted(task_groups.items()):
        task_summary.append([config_by_cell[cell]["model_name"], task, len(group),
                             sum(r["resolved"] for r in group) / len(group),
                             sum(r["standardized_cost_usd"] for r in group) / len(group),
                             sum(r["standardized_cost_usd"] for r in group),
                             sum(r["cost_status"] != "complete" for r in group)])
    write_csv(directory / "task_summary.csv", ["model_name", "task_id", "replicate_count", "mean_resolved",
              "mean_standardized_cost_usd_per_attempt", "sum_standardized_cost_usd", "noncomplete_reported_cost_attempts"], task_summary)
    config_summary = []
    for config in configs:
        group = [row for row in selected if row["cell_id"] == config["cell_id"]]
        config_summary.append({**config, "observations": len(group),
                               "mean_resolved": sum(r["resolved"] for r in group) / len(group),
                               "mean_standardized_cost_usd": sum(r["standardized_cost_usd"] for r in group) / len(group),
                               "noncomplete_reported_cost_observations": sum(r["cost_status"] != "complete" for r in group)})
    metadata = {"dataset": "HarnessTax SWE-bench Lite v14", "source": provenance,
                "shape": [len(configs), len(columns)], "cell_count": len(selected),
                "independent_task_count": len({c["task_id"] for c in columns}),
                "column_unit": "task_id and replicate; three replicates do not constitute three distinct tasks",
                "cost_policy": "all_published_standardized_costs", "cost_field": "standardized_cost_usd",
                "reported_cost_status_counts": dict(Counter(r["cost_status"] for r in selected)),
                "resolved_count": sum(r["resolved"] for r in selected),
                "reported_cost_missing": sum(r["reported_cost_usd"] is None for r in selected),
                "source_observation_count": len(rows), "excluded_observation_columns": len({(r['task_id'], r['replicate']) for r in rows}) - len(columns),
                "latency_available": False,
                "token_policy": "Raw published categories are preserved separately; no inferred gross-input or total-token matrix.",
                "configurations": config_summary,
                "files_sha256": {p.name: sha(p) for p in sorted(directory.iterdir()) if p.is_file() and p.name != "metadata.json"}}
    dump(directory / "metadata.json", metadata)
    return metadata


def export_task_mean_view(directory: Path, rows: list[dict[str, Any]], provenance) -> dict[str, Any]:
    """Group by configuration/task, retaining all three selected replicates.

    Deployment cost is the mean per run; acquisition cost is the sum paid to
    reveal the three-run mean score. No partial replicate groups are accepted.
    """
    configs, _ = validate_rows(rows, expected_shape=None)
    tasks = sorted({row["task_id"] for row in rows})
    groups = defaultdict(list)
    for row in rows:
        groups[row["cell_id"], row["task_id"]].append(row)
    scores, mean_costs, acquisition_costs, records = [], [], [], []
    auxiliary_fields = {name: field for name, field in MATRIX_FIELDS.items()
                        if field not in ("resolved", "standardized_cost_usd", "cost_status")}
    auxiliary = {field: [] for field in auxiliary_fields.values()}
    for config in configs:
        config_scores, config_means, config_sums = [], [], []
        for matrix in auxiliary.values():
            matrix.append([config["model_name"]])
        for task in tasks:
            group = sorted(groups[config["cell_id"], task], key=lambda row: row["replicate"])
            if tuple(row["replicate"] for row in group) != REPLICATES:
                raise ValueError("Task means require exactly three selected replicates (1, 2, 3)")
            score = sum(row["resolved"] for row in group) / len(REPLICATES)
            cost = math.fsum(row["standardized_cost_usd"] for row in group)
            config_scores.append(score)
            config_means.append(cost / len(REPLICATES))
            config_sums.append(cost)
            for field, matrix in auxiliary.items():
                observed = [r[field] for r in group if r[field] is not None]
                matrix[-1].append(math.fsum(observed) / len(observed) if observed else None)
            records.append([
                config["model_name"], task, len(group),
                json.dumps([row["attempt_id"] for row in group]),
                json.dumps([row["observation_id"] for row in group]),
                sum(row["reported_cost_usd"] is not None for row in group),
                sum(row["cost_status"] == "lower_bound" for row in group),
            ])
        scores.append([config["model_name"], *config_scores])
        mean_costs.append([config["model_name"], *config_means])
        acquisition_costs.append([config["model_name"], *config_sums])
    directory.mkdir(parents=True, exist_ok=True)
    header = ["model_name", *(f"question_{i}" for i in range(len(tasks)))]
    write_csv(directory / "accuracy_matrix.csv", header, scores)
    write_csv(directory / "cost_matrix_usd.csv", header, mean_costs)
    write_csv(directory / "acquisition_cost_matrix_usd.csv", header, acquisition_costs)
    for filename, field in auxiliary_fields.items():
        write_csv(directory / filename, header, auxiliary[field])
    write_csv(directory / "task_records.csv", [
        "model_name", "task_id", "replicate_count", "attempt_ids", "observation_ids",
        "reported_cost_observations", "lower_bound_reported_cost_attempts",
    ], records)
    dump(directory / "configs.json", configs)
    dump(directory / "questions.json", [
        {"question_id": i, "task_id": task, "replicates": list(REPLICATES)}
        for i, task in enumerate(tasks)
    ])
    metadata = {
        "dataset": "HarnessTax SWE-bench Lite v14, three-replicate task means",
        "source": provenance,
        "shape": [len(configs), len(tasks)], "cell_count": len(configs) * len(tasks),
        "independent_task_count": len(tasks), "source_observation_count": len(rows),
        "column_unit": "task_id; mean of three selected binary outcomes",
        "aggregation": "three_replicate_task_mean", "replicates_per_task": len(REPLICATES),
        "score_values": [0.0, 1 / 3, 2 / 3, 1.0],
        "deployment_cost_field": "cost_matrix_usd.csv: mean standardized USD per single run",
        "acquisition_cost_field": "acquisition_cost_matrix_usd.csv: sum of all three runs",
        "full_acquisition_cost_usd": math.fsum(row["standardized_cost_usd"] for row in rows),
        "full_mean_cost_matrix_sum_usd": math.fsum(row["standardized_cost_usd"] for row in rows) / len(REPLICATES),
        "latency_available": False,
        "files_sha256": {p.name: sha(p) for p in sorted(directory.iterdir())
                         if p.is_file() and p.name != "metadata.json"},
    }
    dump(directory / "metadata.json", metadata)
    return metadata


def extract(source: Path, output: Path, *, download: bool = False) -> dict[str, Any]:
    rows, manifest, publication = prepare_source(source, download)
    configs, _ = validate_rows(rows)
    provenance = {"repo_id": REPO, "revision": REVISION, "license": "CC-BY-4.0 with upstream task/code terms",
                  "index_sha256": INDEX_SHA256, "release_manifest_sha256": MANIFEST_SHA256,
                  "publication_record_sha256": manifest["publication_record_sha256"],
                  "source_manifest_record_sha256": manifest["source_manifest_record_sha256"],
                  "source_repository_revision": manifest["source_repository_revision"],
                  "standardized_pricing": publication["cost"]}
    views = {}
    task_metadata = export_task_mean_view(output / "swe_bench_lite_task_mean", rows, provenance)
    views["swe_bench_lite_task_mean"] = {
        key: task_metadata[key] for key in
        ("shape", "cell_count", "independent_task_count", "source_observation_count", "full_acquisition_cost_usd")
    }
    lineage = read_jsonl(source / "data/lineage.jsonl")
    report = {"source": provenance, "views": views,
              "lineage_records_excluded_from_matrices": len(lineage),
              "lineage_available": manifest["summary"]["lineage_available"],
              "lineage_missing": manifest["summary"]["lineage_missing"],
              "full_release_bytes": manifest["total_bytes"],
              "full_release_files": manifest["file_count"], "task_summary_shape": [len(configs), 30],
              "llm_api_calls": 0}
    dump(output / "ingestion_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--download", action="store_true", help="Download pinned static metadata from Hugging Face; no LLM calls")
    args = parser.parse_args()
    report = extract(args.source_root.resolve(), args.output_root.resolve(), download=args.download)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
