import numpy as np
import pytest
import torch

from scripts.paper_experiments.compare_selector_generalization import ALGOS, DEFAULT_ALGO
from scripts.paper_experiments.evaluate_contextual_bandit import (
    policy_probabilities, policy_scores, reward_table,
)


def task(instance_id, dim):
    return {
        "instance_id": instance_id,
        "static": {
            "decision_dim": dim, "num_constraints": 0, "budget_per_dim": 30 / dim,
            "max_var_range": 1.0, "min_var_range": 1.0,
        },
        "curve": {
            "early_normalized_improvement": 0.1,
            "early_prefix_best_area_norm": 0.5,
            "early_feasible_ratio": 1.0,
            "early_stagnation_length": 0.0,
            "early_incumbent_age": 0.0,
            "early_recent_failure_rate": 0.0,
        },
    }


def test_reward_table_respects_probe_budget_and_default():
    example = task("one", 1)
    outcomes = {
        ("one", algo): {20: 5.0, 30: 4.0, "final": 4.0} for algo in ALGOS
    }
    outcomes["one", DEFAULT_ALGO] = {
        10: 8.0, 30: 7.0, "final": 7.0,
    }
    gains = reward_table([example], outcomes, probe=10)
    assert gains.shape == (1, len(ALGOS))
    assert gains[0, ALGOS.index(DEFAULT_ALGO)] == 0.0
    assert np.isclose(gains[0, ALGOS.index(ALGOS[0])], np.log1p(7) - np.log1p(5))


def test_full_information_policy_learns_context_without_test_rewards():
    torch.set_num_threads(1)
    train = [task(f"{dim}-{i}", dim) for dim in (1, 2) for i in range(12)]
    test = [task("unseen-a", 1), task("unseen-b", 2)]
    outcomes = {}
    for example in train:
        iid, dim = example["instance_id"], example["static"]["decision_dim"]
        outcomes[iid, DEFAULT_ALGO] = {10: 8.0, 30: 7.0, "final": 7.0}
        for algo in ALGOS:
            if algo != DEFAULT_ALGO:
                outcomes[iid, algo] = {
                    20: 0.0 if algo == ALGOS[dim - 1] else 12.0,
                    "final": 0.0 if algo == ALGOS[dim - 1] else 12.0,
                }
    probs = policy_probabilities(
        train, test, outcomes, probe=10, objective="full_info", epochs=180,
    )
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert [ALGOS[int(np.argmax(row))] for row in probs] == list(ALGOS[:2])
    assert policy_scores(probs).shape == (2, len(ALGOS))


def test_unknown_policy_objective_fails():
    with pytest.raises(ValueError, match="Unknown policy"):
        policy_probabilities([task("one", 1)], [task("two", 1)], {},
                             probe=10, objective="unknown")


def test_reinforce_is_reproducible_for_a_fixed_seed():
    torch.set_num_threads(1)
    train = [task(f"task-{i}", 1 + i % 2) for i in range(6)]
    outcomes = {}
    for example in train:
        iid = example["instance_id"]
        outcomes[iid, DEFAULT_ALGO] = {5: 8.0, 30: 7.0, "final": 7.0}
        for algo in ALGOS:
            if algo != DEFAULT_ALGO:
                outcomes[iid, algo] = {25: 4.0, "final": 4.0}
    first = policy_probabilities(train, train, outcomes, 5, seed=17, epochs=12)
    second = policy_probabilities(train, train, outcomes, 5, seed=17, epochs=12)
    assert np.array_equal(first, second)
    assert np.isfinite(first).all()
