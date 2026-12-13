"""Compare cross-family algorithm selectors with a shared 10+20-call replay."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor

from scripts.paper_experiments.evaluate_problem_curve_selector import (
    DEFAULT_ALGO, DEFAULT_DIRS, load_tasks, winner_set,
)


ALGOS = (
    "Hyperopt-Random", "Hyperopt-TPE", "Nevergrad-NGOpt", "Nevergrad-PSO",
    "Optuna-CMA-ES", "Optuna-TPE", "SciPy-DE", DEFAULT_ALGO, "SciPy-Powell",
)


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_replay(directories):
    outcomes = {}
    for directory in directories:
        directory = Path(directory)
        run_keys = {
            row["run_id"]: (row["instance_id"], row["backend_lib"] + "-" + row["method"])
            for row in jsonl(directory / "run_summary.jsonl") if row["seed"] == 0
        }
        traces = defaultdict(list)
        for event in jsonl(directory / "iteration_event.jsonl"):
            rid = event["run_id"]
            if rid in run_keys and event["eval_index"] <= 30:
                if event["solver_status"] != "ok" or event["loss_value"] is None:
                    raise ValueError(f"Invalid seed-0 solver event: {rid}")
                traces[rid].append((int(event["eval_index"]), float(event["loss_value"])))
        for rid, key in run_keys.items():
            trace = sorted(traces[rid])
            if [index for index, _ in trace] != list(range(1, len(trace) + 1)):
                raise ValueError(f"Discontinuous trajectory: {rid}")
            if not trace:
                raise ValueError(f"Empty trajectory: {rid}")
            best = float("inf")
            outcomes[key] = {}
            for index, value in trace:
                best = min(best, value)
                outcomes[key][index] = best
            outcomes[key]["final"] = best
    return outcomes


def replay_gain(task, algo, outcomes, probe_evals=10):
    iid = task["instance_id"]
    baseline = outcomes[iid, DEFAULT_ALGO].get(30, outcomes[iid, DEFAULT_ALGO]["final"])
    if algo == DEFAULT_ALGO:
        return 0.0
    prefix = outcomes[iid, DEFAULT_ALGO][probe_evals]
    remaining = 30 - probe_evals
    candidate = outcomes[iid, algo].get(remaining, outcomes[iid, algo]["final"])
    return math.log1p(baseline) - math.log1p(min(prefix, candidate))


def features(task, mode, algo=None):
    if mode == "raw":
        result = {**task["static"], **task["curve"]}
    else:
        static, curve = task["static"], task["curve"]
        result = {
            "decision_dim": static["decision_dim"],
            "num_constraints": static["num_constraints"],
            "budget_per_dim": static["budget_per_dim"],
            "range_ratio": static["max_var_range"] / max(1e-9, static["min_var_range"]),
            "normalized_improvement": curve["early_normalized_improvement"],
            "normalized_area": curve["early_prefix_best_area_norm"],
            "feasible_ratio": curve["early_feasible_ratio"],
            "stagnation": curve["early_stagnation_length"],
            "incumbent_age": curve["early_incumbent_age"],
            "recent_failure_rate": curve["early_recent_failure_rate"],
        }
    if algo is not None:
        result["candidate_algo"] = algo
    return result


def _frame(rows, columns=None):
    frame = pd.DataFrame(rows)
    if columns is not None:
        frame = frame.reindex(columns=columns)
    frame = frame.fillna(0.0)
    categorical = [
        name for name in ("candidate_algo", "objective_metric") if name in frame.columns
    ]
    for name in categorical:
        frame[name] = frame[name].astype(str)
    return frame, categorical


def predict_gain(train, test, mode, target_ids=frozenset()):
    train_frame, categorical = _frame([
        features(task, mode, algo) for task in train for algo in ALGOS
    ])
    labels = [
        math.log1p(task["values"][DEFAULT_ALGO]) - math.log1p(task["values"][algo])
        for task in train for algo in ALGOS
    ]
    n_target = sum(task["instance_id"] in target_ids for task in train)
    n_source = len(train) - n_target
    weights = [
        n_source / n_target if n_source and n_target and task["instance_id"] in target_ids else 1.0
        for task in train for _ in ALGOS
    ]
    model = CatBoostRegressor(
        iterations=250, depth=4, learning_rate=0.05, l2_leaf_reg=5,
        random_seed=42, thread_count=1, verbose=False,
    )
    model.fit(train_frame, labels, cat_features=categorical, sample_weight=weights)
    test_frame, _ = _frame(
        [features(task, mode, algo) for task in test for algo in ALGOS],
        columns=train_frame.columns,
    )
    return model.predict(test_frame).reshape(len(test), len(ALGOS))


def predict_class(train, test):
    unique = [task for task in train if len(winner_set(task["values"])) == 1]
    labels = [next(iter(winner_set(task["values"]))) for task in unique]
    if len(set(labels)) < 2:
        return [labels[0] if labels else DEFAULT_ALGO] * len(test)
    train_frame, categorical = _frame([features(task, "normalized") for task in unique])
    model = CatBoostClassifier(
        iterations=250, depth=4, learning_rate=0.05, l2_leaf_reg=5,
        random_seed=42, thread_count=1, verbose=False,
    )
    model.fit(train_frame, labels, cat_features=categorical)
    test_frame, _ = _frame(
        [features(task, "normalized") for task in test],
        columns=train_frame.columns,
    )
    return [str(value) for value in np.asarray(model.predict(test_frame)).reshape(-1)]


def predict_neighbors(train, test, k=5):
    names = [name for name in features(train[0], "normalized") if name != "candidate_algo"]
    x_train = np.array([[features(task, "normalized")[name] for name in names] for task in train])
    x_test = np.array([[features(task, "normalized")[name] for name in names] for task in test])
    center = np.median(x_train, axis=0)
    scale = np.maximum(np.std(x_train, axis=0), 1e-6)
    x_train = np.clip((x_train - center) / scale, -5, 5)
    x_test = np.clip((x_test - center) / scale, -5, 5)
    train_gains = np.array([
        [math.log1p(task["values"][DEFAULT_ALGO]) - math.log1p(task["values"][algo]) for algo in ALGOS]
        for task in train
    ])
    scores = []
    for x in x_test:
        nearest = np.argsort(np.sum((x_train - x) ** 2, axis=1))[:k]
        scores.append(train_gains[nearest].mean(axis=0))
    return np.array(scores)


def grouped_target_split(target, seed, n_groups=2):
    objectives = sorted({task["objective_expression"] for task in target})
    if len(objectives) <= n_groups:
        raise ValueError("Insufficient target objective groups")
    rng = np.random.default_rng(seed)
    rng.shuffle(objectives)
    selected = set(objectives[:n_groups])
    adapt = [task for task in target if task["objective_expression"] in selected]
    test = [task for task in target if task["objective_expression"] not in selected]
    if {task["objective_expression"] for task in adapt} & {
        task["objective_expression"] for task in test
    }:
        raise ValueError("Target objective leakage")
    return adapt, test
