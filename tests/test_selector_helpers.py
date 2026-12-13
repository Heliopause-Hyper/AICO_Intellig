from scripts.paper_experiments.evaluate_problem_curve_selector import (
    features,
    objective_features,
    summarize,
    winner_set,
)


def test_objective_target_parsing():
    assert objective_features("abs(result.get('J', 1e10) - 0.05)") == {
        "objective_metric": "J", "target_value": 0.05, "has_target": 1,
    }


def test_winner_set_keeps_ties():
    assert winner_set({"a": 1.0, "b": 1.0, "c": 2.0}) == {"a", "b"}


def test_feature_modes_are_disjoint():
    task = {"static": {"decision_dim": 2}, "curve": {"early_best_loss": 3.0}}
    static = features(task, "SciPy-DE", "static")
    curve = features(task, "SciPy-DE", "curve")
    combined = features(task, "SciPy-DE", "combined")
    assert "early_best_loss" not in static
    assert "decision_dim" not in curve
    assert set(combined) == set(static) | set(curve)


def test_tie_aware_summary():
    record = {
        "protocol": "test", "mode": "combined", "is_optimal": True,
        "unique_optimum": False, "log_regret": 0.0, "log_gain_vs_default": 0.0,
    }
    summary = summarize([record])["test"]["combined"]
    assert summary["tie_aware_accuracy"] == 1.0
    assert summary["unique_accuracy"] is None
