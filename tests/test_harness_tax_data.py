"""Integrity, repeat alignment, and cost-policy checks without provider access."""
from copy import deepcopy
import csv
import gzip
import hashlib
import itertools
import json

import pytest

from data.extract_harness_tax_matrices import (
    export_task_mean_view, export_view, safe_relative, validate_rows, verify_artifact,
)
from experiments.combined_objective.run_harness_tax_task_mean_pilot import (
    deployment_cost_view, load_task_mean_view,
)
from experiments.single_objective.offline_selector_sim import load_scope


def population():
    rows = []
    for harness, model, task, replicate in itertools.product(
        ("claude-code", "pi"), ("cheap", "strong"), ("task-a", "task-b"), (1, 2, 3)
    ):
        name = f"{harness}__{model}__{task}__r{replicate}"
        rows.append({"harness": harness, "harness_label": harness, "model_slug": model,
                     "model_label": model, "model_id": "id-" + model, "task_id": task,
                     "replicate": replicate, "cell_id": f"{harness}__{model}",
                     "attempt_id": "attempt-" + name, "observation_id": name,
                     "resolved": replicate == 1, "standardized_cost_usd": replicate * .1,
                     "reported_cost_usd": replicate * .11, "cost_status": "complete",
                     "input_tokens": 10, "cache_creation_tokens": 20, "cache_read_tokens": 30,
                     "output_tokens": 40, "turns": 2, "token_records": 2,
                     "trace_path": "traces/" + name + "/trace.jsonl",
                     "evaluation_result_path": "evaluations/" + name + "/result.json",
                     "evaluation_provenance": "sealed-attempt"})
    return rows


def test_preserves_repeats_and_is_loadable_without_algorithm_changes(tmp_path):
    rows = population()
    configs, columns = validate_rows(rows, expected_shape=(2, 2, 2, 3))
    out = tmp_path / "all"
    meta = export_view(out, rows, configs, columns, {})
    names, questions, table = load_scope(str(out))
    assert len(names) == 4 and questions == list(range(6))
    assert [c["replicate"] for c in columns] == [1, 2, 3, 1, 2, 3]
    assert meta["shape"] == [4, 6] and meta["independent_task_count"] == 2
    assert [table[names[0]][q].score for q in range(3)] == [1, 0, 0]
    assert table[names[0]][2].cost == pytest.approx(.3)
    summary = list(csv.DictReader((out / "task_summary.csv").open()))
    assert float(summary[0]["mean_resolved"]) == pytest.approx(1 / 3)
    assert float(summary[0]["sum_standardized_cost_usd"]) == pytest.approx(.6)
    assert not (out / "latency_matrix_seconds.csv").exists()
    assert not (out / "total_token_matrix.csv").exists()


def test_incomplete_reported_cost_does_not_drop_valid_standardized_cost(tmp_path):
    rows = population()
    rows[0]["cost_status"] = "unavailable"
    rows[0]["reported_cost_usd"] = None
    configs, columns = validate_rows(rows, expected_shape=None)
    all_meta = export_view(tmp_path / "all", rows, configs, columns, {})
    assert all_meta["reported_cost_status_counts"] == {"unavailable": 1, "complete": 23}
    assert all_meta["reported_cost_missing"] == 1
    assert all_meta["shape"] == [4, 6]
    names, questions, table = load_scope(str(tmp_path / "all"))
    assert all(set(table[name]) == set(questions) for name in names)
    assert table[names[0]][0].cost == pytest.approx(.1)
    with (tmp_path / "all/reported_cost_matrix_usd.csv").open() as source:
        matrix = list(csv.reader(source))
    assert matrix[1][1] == ""  # A missing amount must never be synthesized as zero.
    assert float(matrix[1][2]) == pytest.approx(.22)


def test_rejects_duplicate_or_missing_selected_slot():
    rows = population()
    with pytest.raises(ValueError, match="Duplicate"):
        validate_rows(rows + [deepcopy(rows[0])], expected_shape=None)
    with pytest.raises(ValueError, match="Cartesian"):
        validate_rows(rows[:-1], expected_shape=None)


@pytest.mark.parametrize("field,value,match", [
    ("resolved", 1, "boolean"),
    ("standardized_cost_usd", float("nan"), "standardized_cost"),
    ("standardized_cost_usd", -1, "standardized_cost"),
    ("reported_cost_usd", float("inf"), "reported_cost"),
    ("input_tokens", 1.5, "token/count"),
    ("cache_read_tokens", -1, "token/count"),
    ("cost_status", "imputed", "cost_status"),
    ("replicate", 0, "replicate"),
])
def test_rejects_invalid_values_before_export(field, value, match):
    rows = population()
    rows[0][field] = value
    with pytest.raises(ValueError, match=match):
        validate_rows(rows, expected_shape=None)


def test_rejects_inconsistent_config_identity():
    rows = population()
    rows[1]["model_id"] = "different-provider-model"
    with pytest.raises(ValueError, match="metadata"):
        validate_rows(rows, expected_shape=None)


@pytest.mark.parametrize("path", ["../cache.db", "/absolute", "C:/absolute", "traces\\evil", "a/../../b", "https://example.com/x"])
def test_rejects_external_or_traversing_artifact_paths(path):
    with pytest.raises(ValueError):
        safe_relative(path)


def test_manifest_hash_catches_same_size_tampering(tmp_path):
    p = tmp_path / "index.jsonl"
    p.write_bytes(b"good")
    record = {"path": p.name, "size_bytes": 4, "sha256": "sha256:" + hashlib.sha256(b"good").hexdigest()}
    verify_artifact(tmp_path, record)
    p.write_bytes(b"evil")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_artifact(tmp_path, record)


def test_published_evaluation_pointer_preserved_and_gzip_deterministic(tmp_path):
    rows = population()
    rows[0]["evaluation_result_path"] = "evaluations/network-regrade/result.json"
    rows[0]["source_evaluation_report_path"] = "traces/original/report.json"
    rows[0]["evaluation_provenance"] = "network-reverification"
    configs, columns = validate_rows(rows, expected_shape=None)
    for name in ("first", "second"):
        export_view(tmp_path / name, rows, configs, columns, {})
    a, b = (tmp_path / "first/records.csv.gz"), (tmp_path / "second/records.csv.gz")
    assert a.read_bytes() == b.read_bytes()
    with gzip.open(a, "rt", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    assert records[0]["evaluation_result_path"] == "evaluations/network-regrade/result.json"
    assert records[0]["source_evaluation_report_path"] == "traces/original/report.json"
    assert records[0]["evaluation_provenance"] == "network-reverification"


def test_task_mean_joins_replicate_ids_and_separates_deployment_and_acquisition(tmp_path):
    rows = population()
    rows[2]["resolved"] = True
    meta = export_task_mean_view(tmp_path, list(reversed(rows)), {"revision": "pinned"})
    names, tasks, engine, _ = load_task_mean_view(tmp_path)
    _, _, deployment = load_scope(str(tmp_path))
    assert meta["shape"] == [4, 2] and meta["source_observation_count"] == 24
    assert tasks == [0, 1]
    assert deployment[names[0]][0].score == pytest.approx(2 / 3)
    assert deployment[names[0]][0].cost == pytest.approx(.2)
    assert engine[names[0]][0].score == pytest.approx(2 / 3)
    assert engine[names[0]][0].cost == pytest.approx(.6)
    assert meta["full_acquisition_cost_usd"] == pytest.approx(4.8)
    assert sum(s.cost for arm in engine.values() for s in arm.values()) == pytest.approx(4.8)
    with (tmp_path / "task_records.csv").open() as handle:
        first = next(csv.DictReader(handle))
    assert int(first["replicate_count"]) == 3
    assert [name.rsplit("r", 1)[-1] for name in json.loads(first["attempt_ids"])] == ["1", "2", "3"]
    assert not (tmp_path / "latency_matrix_seconds.csv").exists()


def test_reported_cost_mean_uses_available_values_and_preserves_zero(tmp_path):
    rows = population()
    for row in rows[:5]:
        row["reported_cost_usd"] = None
        row["cost_status"] = "unavailable"
    rows[5]["reported_cost_usd"] = 0.0
    rows[6]["reported_cost_usd"] = None
    rows[6]["cost_status"] = "unavailable"
    export_task_mean_view(tmp_path, rows, {})
    with (tmp_path / "reported_cost_matrix_usd.csv").open() as handle:
        matrix = list(csv.reader(handle))
    assert matrix[1][1:] == ["", "0.0"]
    assert float(matrix[2][1]) == pytest.approx((.22 + .33) / 2)
    with (tmp_path / "task_records.csv").open() as handle:
        counts = [int(row["reported_cost_observations"]) for row in csv.DictReader(handle)]
    assert counts[:3] == [0, 1, 2]


def test_task_means_reject_missing_replicate_even_when_reduced_grid_is_complete(tmp_path):
    rows = [row for row in population() if row["replicate"] != 3]
    with pytest.raises(ValueError, match="exactly three"):
        export_task_mean_view(tmp_path, rows, {})


@pytest.mark.parametrize("corruption", ["mean_instead_of_sum", "row_misalignment"])
def test_task_mean_adapter_rejects_wrong_acquisition_accounting(tmp_path, corruption):
    export_task_mean_view(tmp_path, population(), {})
    p = tmp_path / "acquisition_cost_matrix_usd.csv"
    with p.open() as handle:
        matrix = list(csv.reader(handle))
    if corruption == "mean_instead_of_sum":
        matrix[1][1] = str(float(matrix[1][1]) / 3)
    else:
        matrix[1], matrix[2] = matrix[2], matrix[1]
    with p.open("w", newline="") as handle:
        csv.writer(handle).writerows(matrix)
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    metadata["files_sha256"][p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="all three|not aligned"):
        load_task_mean_view(tmp_path)


def test_cost_coordinate_reporting_preserves_search_dollars_and_rescales_variance():
    original = {
        "cost_reference_usd": 6, "metric_cost_reference_usd": 9,
        "cost_usd": 18, "bruteforce_search_cost_usd": 60, "cost_fraction": .3,
        "raw_truth_vectors": [[2 / 3, 6]],
        "finite_target_question_noise_variance": [.25, 9],
        "points": [{"cost_usd": 18, "evaluations": 4,
                    "finite_target_mean_vectors": [[.5, 9]],
                    "finite_target_std_vectors": [[.1, 3]],
                    "recommendation_desirability_vectors": [[.5, .8]]}],
    }
    run = deployment_cost_view(original)
    assert run["cost_usd"] == 18 and run["bruteforce_search_cost_usd"] == 60
    assert run["points"][0]["cost_usd"] == 18 and run["cost_fraction"] == .3
    assert run["raw_truth_vectors"] == [[2 / 3, 2]]
    assert run["cost_reference_usd"] == 2 and run["metric_cost_reference_usd"] == 3
    assert run["finite_target_question_noise_variance"] == [.25, 1]
    assert run["points"][0]["finite_target_std_vectors"] == [[.1, 1]]
    assert run["points"][0]["recommendation_desirability_vectors"] == [[.5, .8]]
    assert original["raw_truth_vectors"] == [[2 / 3, 6]]
