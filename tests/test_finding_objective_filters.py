"""Verify the Finding replay views against the published cells and original task IDs."""
import csv
from pathlib import Path

import pytest

from experiments.combined_objective.run_two_direction_ablation import load_benchmark
from experiments.combined_objective.three_objective_metrics import load_three_objective_benchmark


@pytest.mark.parametrize("benchmark,three,shape", [
    ("tua_bench", False, (21, 120)), ("tua_bench", True, (20, 118)),
    ("terminal_bench_4", False, (22, 62)), ("terminal_bench_4", True, (22, 55)),
])
def test_finding_replay_view(benchmark, three, shape):
    directory = Path(__file__).resolve().parents[1] / "data/finding_the_right_fit" / benchmark
    filenames = ["accuracy_matrix.csv", "cost_matrix_usd.csv"]
    if three:
        filenames.append("latency_matrix_seconds.csv")
    source = []
    for filename in filenames:
        with (directory / filename).open(newline="", encoding="utf-8") as handle:
            source.append({row["model_name"]: row for row in csv.DictReader(handle)})

    excluded = set()
    if benchmark == "tua_bench":
        excluded.add("harness=Codex + model=GPT-6 Astra")
        if three:
            excluded.add("harness=DSH + model=DeepSeek V4 Pro")
    expected_models = [m for m in source[0] if m not in excluded]
    header = next(iter(source[0].values()))
    complete = [q for q in header if q != "model_name"
                and all(matrix[m][q] != "" for matrix in source for m in expected_models)]
    loader = load_three_objective_benchmark if three else load_benchmark
    models, questions, table, hashes = loader(benchmark)
    assert (len(models), len(questions)) == shape
    assert models == expected_models
    assert [f"question_{q}" for q in questions] == complete
    assert {"objective_filters.json", "questions.json"}.issubset(Path(f).name for f in hashes)
    for model in models:
        for q, column in zip(questions, complete):
            sample = table[model][q]
            observed = [sample.score, sample.cost]
            if three:
                observed.append(sample.latency_seconds)
            assert observed == [float(matrix[model][column]) for matrix in source]
