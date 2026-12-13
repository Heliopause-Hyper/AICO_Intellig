import numpy as np

from scripts.paper_experiments.compare_selector_generalization import (
    DEFAULT_ALGO, replay_gain,
)
from scripts.paper_experiments.evaluate_budgeted_switching import (
    replay_scores, select, split_designs, summarize,
)


def test_replay_uses_probe_and_remaining_budget():
    task = {"instance_id": "a"}
    outcomes = {
        ("a", DEFAULT_ALGO): {5: 20.0, 10: 12.0, 15: 8.0, 30: 7.0, "final": 7.0},
        ("a", "other"): {15: 6.0, 20: 5.0, 25: 4.0, "final": 4.0},
    }
    assert np.isclose(replay_gain(task, "other", outcomes, 5), np.log1p(7) - np.log1p(4))
    assert np.isclose(replay_gain(task, "other", outcomes, 10), np.log1p(7) - np.log1p(5))
    assert np.isclose(replay_gain(task, "other", outcomes, 15), np.log1p(7) - np.log1p(6))
    assert replay_gain(task, DEFAULT_ALGO, outcomes, 10) == 0.0


def test_selection_abstains_when_gain_is_not_positive():
    from scripts.paper_experiments.compare_selector_generalization import ALGOS

    scores = np.zeros((2, len(ALGOS)))
    scores[0, ALGOS.index("SciPy-DE")] = 0.04
    assert select(scores, threshold=0.05) == [DEFAULT_ALGO, DEFAULT_ALGO]
    assert select(scores) == ["SciPy-DE", DEFAULT_ALGO]


def test_regression_targets_match_replay_gain(monkeypatch):
    from scripts.paper_experiments.compare_selector_generalization import ALGOS
    import scripts.paper_experiments.evaluate_budgeted_switching as experiment

    seen = {}

    class Model:
        def __init__(self, **kwargs):
            pass

        def fit(self, frame, labels, **kwargs):
            seen["labels"] = labels

        def predict(self, frame):
            return np.zeros(len(frame))

    monkeypatch.setattr(experiment, "CatBoostRegressor", Model)
    task = {
        "instance_id": "one", "static": {"decision_dim": 1},
        "curve": {"early_best_loss": 8.0},
        "values": {algo: 1e8 for algo in ALGOS},
    }
    outcomes = {
        ("one", algo): {5: 8.0, 25: 3.0, 30: 2.0, "final": 2.0}
        for algo in ALGOS
    }
    outcomes["one", DEFAULT_ALGO] = {5: 8.0, 30: 7.0, "final": 7.0}
    scores = replay_scores([task], [task], outcomes, 5, mode="raw")
    assert scores.shape == (1, len(ALGOS))
    assert np.allclose(seen["labels"], [
        replay_gain(task, algo, outcomes, 5) for algo in ALGOS
    ])
    assert seen["labels"][ALGOS.index(DEFAULT_ALGO)] == 0.0


def test_design_split_disjoint_and_covers_each_task_once():
    tasks = [{"instance_id": f"{design}-{objective}"}
             for design in range(6) for objective in range(3)]
    designs = {task["instance_id"]: task["instance_id"].split("-")[0] for task in tasks}
    splits = list(split_designs(tasks, designs, n_splits=3))
    assert len(splits) == 3
    assert sorted(task["instance_id"] for _, _, test in splits for task in test) == sorted(
        task["instance_id"] for task in tasks
    )
    assert all(
        not {designs[t["instance_id"]] for t in adapt}
        & {designs[t["instance_id"]] for t in test}
        for _, adapt, test in splits
    )


def test_summary_rejects_repeated_held_out_tasks():
    row = {
        "protocol": "held_out_design", "family": "f", "probe_evals": 5,
        "method": "default", "instance_id": "one", "gain": 0.0,
        "switched": False, "oracle_gain": 0.2,
    }
    try:
        summarize([row, row])
    except ValueError as error:
        assert "repeated" in str(error)
    else:
        raise AssertionError("Duplicate test task accepted")
