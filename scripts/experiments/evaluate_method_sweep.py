"""Benchmark common selectors under an audited, equal-budget replay."""

import argparse
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR

from scripts.paper_experiments.compare_selector_generalization import (
    ALGOS, DEFAULT_ALGO, DEFAULT_DIRS, load_replay, replay_gain,
)
from scripts.paper_experiments.evaluate_budgeted_switching import (
    PROBES, design_keys, nearest_scores, select,
)
from scripts.paper_experiments.evaluate_contextual_bandit import (
    feature_matrix, policy_probabilities, policy_scores,
)
from scripts.paper_experiments.evaluate_problem_curve_selector import load_tasks


METHODS = (
    "ridge", "ridge_lcb", "random_forest", "extra_trees", "lightgbm",
    "catboost", "svr_rbf", "mlp", "rf_classifier", "knn5",
    "bandit_reinforce", "bandit_full_info", "bandit_risk2",
)
DEFAULT_INDEX = ALGOS.index(DEFAULT_ALGO)


def gains(tasks, outcomes, probe):
    return np.asarray([
        [replay_gain(task, algo, outcomes, probe) for algo in ALGOS]
        for task in tasks
    ], dtype=float)


def fit_scores(method, train, test, outcomes, probe, seed):
    if method == "knn5":
        scores = nearest_scores(train, test, outcomes, probe)
    elif method.startswith("bandit_"):
        objective = "reinforce" if method == "bandit_reinforce" else "full_info"
        probabilities = policy_probabilities(
            train, test, outcomes, probe, objective=objective,
            risk_penalty=2.0 if method == "bandit_risk2" else 0.0,
            seed=seed, epochs=180,
        )
        scores = policy_scores(probabilities)
    else:
        x_train, x_test = feature_matrix(train, test)
        y_train = gains(train, outcomes, probe)
        if method == "catboost":
            actions = np.eye(len(ALGOS))
            x_fit = np.column_stack([
                np.repeat(x_train, len(ALGOS), axis=0),
                np.tile(actions, (len(train), 1)),
            ])
            x_predict = np.column_stack([
                np.repeat(x_test, len(ALGOS), axis=0),
                np.tile(actions, (len(test), 1)),
            ])
            model = CatBoostRegressor(
                iterations=160, depth=4, learning_rate=0.05,
                l2_leaf_reg=5, random_seed=seed, thread_count=1,
                verbose=False,
            )
            model.fit(x_fit, y_train.reshape(-1))
            scores = model.predict(x_predict).reshape(len(test), len(ALGOS))
        elif method == "rf_classifier":
            labels = np.argmax(y_train, axis=1)
            labels[np.max(y_train, axis=1) <= 1e-8] = DEFAULT_INDEX
            if len(set(labels)) < 2:
                predicted = np.full(len(test), labels[0], dtype=int)
            else:
                model = RandomForestClassifier(
                    n_estimators=100, min_samples_leaf=2, max_features=0.8,
                    random_state=seed, n_jobs=1,
                )
                model.fit(x_train, labels)
                predicted = model.predict(x_test)
            scores = np.zeros((len(test), len(ALGOS)))
            scores[np.arange(len(test)), predicted] = 1.0
        else:
            if method in ("ridge", "ridge_lcb"):
                model = Ridge(alpha=5.0)
            elif method == "random_forest":
                model = RandomForestRegressor(
                    n_estimators=100, min_samples_leaf=2,
                    random_state=seed, n_jobs=1,
                )
            elif method == "extra_trees":
                model = ExtraTreesRegressor(
                    n_estimators=100, min_samples_leaf=2,
                    random_state=seed, n_jobs=1,
                )
            elif method == "lightgbm":
                model = MultiOutputRegressor(LGBMRegressor(
                    n_estimators=90, num_leaves=7, min_child_samples=4,
                    learning_rate=0.05, verbosity=-1, n_jobs=1,
                    random_state=seed,
                ))
            elif method == "svr_rbf":
                model = MultiOutputRegressor(SVR(C=1.0, epsilon=0.02))
            elif method == "mlp":
                model = MLPRegressor(
                    hidden_layer_sizes=(32,), alpha=0.01,
                    early_stopping=False, max_iter=200, learning_rate_init=0.003,
                    random_state=seed,
                )
            else:
                raise ValueError(f"Unknown method: {method}")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(x_train, y_train)
            scores = np.asarray(model.predict(x_test), dtype=float)
            if method == "ridge_lcb":
                residual = y_train - model.predict(x_train)
                augmented = np.column_stack([np.ones(len(train)), x_train])
                test_augmented = np.column_stack([np.ones(len(test)), x_test])
                inverse = np.linalg.pinv(
                    augmented.T @ augmented + 5 * np.eye(augmented.shape[1])
                )
                leverage = np.sqrt(np.maximum(
                    0.0, np.einsum("ij,jk,ik->i", test_augmented, inverse, test_augmented)
                ))
                scores -= 1.64 * leverage[:, None] * np.std(residual, axis=0)
    if scores.shape != (len(test), len(ALGOS)) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid scores from {method}")
    scores[:, DEFAULT_INDEX] = 0.0
    return scores


def design_splits(target, designs, folds, adapt_designs, seed):
    groups = [designs[task["instance_id"]] for task in target]
    for fold, (train_idx, test_idx) in enumerate(
        GroupKFold(n_splits=folds).split(np.arange(len(target)), groups=groups)
    ):
        available = sorted({groups[i] for i in train_idx})
        if adapt_designs > len(available):
            raise ValueError("Not enough training designs for adaptation")
        chosen = set(np.random.default_rng(seed + fold).choice(
            available, size=adapt_designs, replace=False
        ))
        adapt = [target[i] for i in train_idx if groups[i] in chosen]
        test = [target[i] for i in test_idx]
        if {designs[t["instance_id"]] for t in adapt} & {
            designs[t["instance_id"]] for t in test
        }:
            raise ValueError("Adaptation design overlaps held-out design")
        yield fold, adapt, test


def append_predictions(rows, test, outcomes, probe, chosen, protocol,
                       method, fold=None, adapt_designs=0, adapt_n=0):
    if len(chosen) != len(test):
        raise ValueError("Prediction count differs from test tasks")
    for task, algo in zip(test, chosen):
        if algo not in ALGOS:
            raise ValueError(f"Unknown selected algorithm: {algo}")
        rows.append({
            "protocol": protocol, "family": task["family"], "probe_evals": probe,
            "method": method, "fold": fold, "adapt_designs": adapt_designs,
            "adapt_n": adapt_n, "instance_id": task["instance_id"],
            "chosen": algo, "gain": replay_gain(task, algo, outcomes, probe),
            "oracle_gain": max(replay_gain(task, name, outcomes, probe) for name in ALGOS),
        })


def evaluate(views, outcomes, designs, methods=METHODS, seed=42, folds=5,
             adapt_counts=(2, 5), probes=PROBES):
    rows, splits = [], []
    for probe in probes:
        tasks = views[probe]
        for family in sorted({t["family"] for t in tasks}):
            source = [t for t in tasks if t["family"] != family]
            target = [t for t in tasks if t["family"] == family]
            for method in ("default", "fixed_source") + tuple(methods):
                if method == "default":
                    selected = [DEFAULT_ALGO] * len(target)
                elif method == "fixed_source":
                    average = np.mean(gains(source, outcomes, probe), axis=0)
                    selected = select(np.tile(average, (len(target), 1)))
                else:
                    selected = select(fit_scores(method, source, target, outcomes, probe, seed))
                append_predictions(rows, target, outcomes, probe, selected,
                                   "zero_shot_family", method)
            for adapt_designs in adapt_counts:
                for fold, adapt, test in design_splits(
                    target, designs, folds, adapt_designs, seed
                ):
                    splits.append({
                        "family": family, "probe_evals": probe, "fold": fold,
                        "seed": seed, "adapt_designs": adapt_designs,
                        "adapt_n": len(adapt), "test_n": len(test),
                    })
                    for method in ("default", "fixed_target") + tuple(methods):
                        if method == "default":
                            selected = [DEFAULT_ALGO] * len(test)
                        elif method == "fixed_target":
                            average = np.mean(gains(adapt, outcomes, probe), axis=0)
                            selected = select(np.tile(average, (len(test), 1)))
                        else:
                            selected = select(fit_scores(
                                method, adapt, test, outcomes, probe, seed + fold
                            ))
                        append_predictions(rows, test, outcomes, probe, selected,
                                           "held_out_design", method, fold,
                                           adapt_designs, len(adapt))
    return rows, splits


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["protocol"], row["family"], row["probe_evals"],
                row["adapt_designs"], row["method"])].append(row)
    results = []
    for (protocol, family, probe, adapt_designs, method), subset in sorted(groups.items()):
        if protocol == "held_out_design" and len({
            item["instance_id"] for item in subset
        }) != len(subset):
            raise ValueError("Repeated held-out task in a method")
        values = np.array([item["gain"] for item in subset])
        results.append({
            "protocol": protocol, "family": family, "probe_evals": probe,
            "adapt_designs": adapt_designs, "method": method, "n": len(subset),
            "mean_gain": float(np.mean(values)),
            "median_gain": float(np.median(values)),
            "harm_rate": float(np.mean(values < -1e-8)),
            "switch_rate": float(np.mean([
                item["chosen"] != DEFAULT_ALGO for item in subset
            ])),
            "oracle_mean_gain": float(np.mean([
                item["oracle_gain"] for item in subset
            ])),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--probes", type=int, nargs="+", default=PROBES)
    parser.add_argument("--adapt_designs", type=int, nargs="+", default=[2, 5])
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--directories", type=Path, nargs="+", default=DEFAULT_DIRS)
    args = parser.parse_args()
    if not set(args.methods) <= set(METHODS) or not set(args.probes) <= set(PROBES):
        parser.error("Unsupported method or probe length")
    torch.set_num_threads(1)
    views = {
        probe: load_tasks(args.directories, probe_evals=probe, skip_short=True)
        for probe in PROBES
    }
    available = {
        probe: {task["instance_id"] for task in tasks} for probe, tasks in views.items()
    }
    shared = set.intersection(*available.values())
    views = {
        probe: [task for task in tasks if task["instance_id"] in shared]
        for probe, tasks in views.items()
    }
    outcomes = load_replay(args.directories)
    if not shared or not {(iid, algo) for iid in shared for algo in ALGOS} <= set(outcomes):
        raise ValueError("Missing audited action outcomes")
    designs = design_keys(args.directories)
    rows, splits = evaluate(
        views, outcomes, designs, tuple(args.methods), args.seed, args.folds,
        tuple(args.adapt_designs), tuple(args.probes),
    )
    report = {
        "protocol": "Audited PDE families, shared probe-eligible cohort; independent seed0 candidate restart after default probe; at most 30 solver calls.",
        "data_universe": "Isolated audited PDE batches, not old curated universes",
        "seed": args.seed, "folds": args.folds, "probes": args.probes,
        "adapt_designs": args.adapt_designs, "methods": args.methods,
        "n_tasks": len(shared), "source_directories": [str(p) for p in args.directories],
        "limitations": [
            "Repeated folds and seeds do not create independent problem families",
            "Full nine-candidate seed0 histories needed to label adaptation tasks; cost excluded",
            "No actual optimizer state transfer, counterfactual independent restart",
            "Random-forest classification resolves replay ties to the default action",
            "Ridge lower bound and risk-sensitive bandit are heuristics without coverage guarantees",
            "No model hyperparameter tuning on an independent family",
        ],
        "splits": splits, "results": summarize(rows),
    }
    args.out_dir.mkdir(parents=True, exist_ok=False)
    (args.out_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"Saved {len(rows)} predictions, {len(splits)} splits to {args.out_dir}")


if __name__ == "__main__":
    main()
