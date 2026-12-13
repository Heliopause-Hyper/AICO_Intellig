import numpy as np
import pytest
import torch

from scripts.paper_experiments.compare_selector_generalization import ALGOS, DEFAULT_ALGO
from scripts.paper_experiments.evaluate_method_sweep import (
    METHODS, design_splits, fit_scores, summarize,
)
from tests.test_contextual_bandit import task


@pytest.mark.parametrize("method", METHODS)
def test_method_scores_use_train_rewards_only(method):
    torch.set_num_threads(1)
    train = [task(f"train-{i}", 1 + i % 2) for i in range(16)]
    test = [task("unseen-a", 1), task("unseen-b", 2)]
    outcomes = {}
    for example in train:
        iid = example["instance_id"]
        outcomes[iid, DEFAULT_ALGO] = {10: 8.0, 30: 7.0, "final": 7.0}
        for algo in ALGOS:
            if algo != DEFAULT_ALGO:
                best = 2.0 if algo == ALGOS[example["static"]["decision_dim"] - 1] else 12.0
                outcomes[iid, algo] = {20: best, "final": best}
    scores = fit_scores(method, train, test, outcomes, probe=10, seed=42)
    assert scores.shape == (2, len(ALGOS))
    assert np.isfinite(scores).all()
    assert np.all(scores[:, ALGOS.index(DEFAULT_ALGO)] == 0)


def test_expanded_design_splits_do_not_share_designs():
    tasks = [task(f"{design}-{objective}", 1 + design % 2)
             for design in range(10) for objective in range(3)]
    keys = {item["instance_id"]: item["instance_id"].split("-")[0] for item in tasks}
    splits = list(design_splits(tasks, keys, folds=5, adapt_designs=5, seed=17))
    assert len(splits) == 5
    assert len({item["instance_id"] for _, _, test in splits for item in test}) == 30
    assert all(
        len({keys[item["instance_id"]] for item in adapt}) == 5
        and not {keys[item["instance_id"]] for item in adapt}
        & {keys[item["instance_id"]] for item in test}
        for _, adapt, test in splits
    )


def test_sweep_summary_detects_repeated_test_tasks():
    row = {
        "protocol": "held_out_design", "family": "f", "probe_evals": 10,
        "adapt_designs": 2, "method": "ridge", "instance_id": "same",
        "gain": 0.0, "chosen": DEFAULT_ALGO, "oracle_gain": 0.1,
    }
    with pytest.raises(ValueError, match="Repeated"):
        summarize([row, row])
