from types import SimpleNamespace

import numpy as np
import pytest

from experiments.combined_objective.ablation_metrics import evaluation_space, nondominated_indices
from experiments.combined_objective.run_harness_tax_comparison import (
    latest_point, selection_metrics, warm_quality_prior,
)


def test_usd_alignment_never_backfills_or_uses_future_recommendations():
    points = [{"cost_fraction": .04, "id": 1}, {"cost_fraction": .12, "id": 2}]
    assert latest_point(points, .03) is None
    assert latest_point(points, .04)["id"] == 1
    assert latest_point(points, .10)["id"] == 1
    assert latest_point(points, .30)["id"] == 2


def test_gd_scores_all_returned_points_including_truly_dominated_ones():
    raw = np.asarray([[.9, .1], [.8, .2]])
    normalized, front, reference, hv = evaluation_space(raw)
    truth = {"normalized": normalized, "front": front, "hv": hv,
             "front_indices": set(nondominated_indices(normalized).tolist())}
    clean = selection_metrics([0], truth)
    extra = selection_metrics([0, 1], truth)
    assert clean["generational_distance"] == 0
    assert extra["generational_distance"] > 0
    assert extra["inverted_generational_distance"] == 0
    assert extra["precision"] == .5 and extra["recall"] == 1


def test_warm_quality_variance_matches_paper_and_restores_engine_on_error():
    original = lambda: SimpleNamespace(prior_var=np.array([.04, .7]))
    from dataclasses import dataclass
    @dataclass
    class Calibration:
        prior_var: np.ndarray
        batch_observations: np.ndarray
    calibration = Calibration(np.array([.04, .7]), np.array([[.2, 1], [.8, 2], [.5, 3]]))
    engine = SimpleNamespace(fit_empirical_bayes_warm_start=lambda: calibration)
    saved = engine.fit_empirical_bayes_warm_start
    with pytest.raises(RuntimeError):
        with warm_quality_prior(engine):
            fit = engine.fit_empirical_bayes_warm_start()
            assert fit.prior_var[0] == pytest.approx(np.var([.2, .8, .5], ddof=1))
            assert fit.prior_var[1] == .7
            assert calibration.prior_var[0] == .04
            raise RuntimeError("test cleanup")
    assert engine.fit_empirical_bayes_warm_start is saved
