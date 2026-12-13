"""Evaluate fixed schedules and replay-trained selectors under a 30-call budget."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupKFold

from scripts.paper_experiments.compare_selector_generalization import (
    ALGOS, DEFAULT_ALGO, DEFAULT_DIRS, _frame, features, jsonl, load_replay,
    replay_gain,
)
from scripts.paper_experiments.evaluate_problem_curve_selector import load_tasks


PROBES = (5, 10, 15)


def design_keys(directories):
    result = {}
    for directory in directories:
        for row in jsonl(Path(directory) / "dataset.jsonl"):
            result[row["instance_id"]] = json.dumps(
                [row["opt_params"], row["param_ranges"]],
                sort_keys=True, separators=(",", ":"),
            )
    return result


def replay_scores(train, test, outcomes, probe, mode="normalized", target_ids=frozenset()):
    train_frame, categorical = _frame([
        features(task, mode, algo) for task in train for algo in ALGOS
    ])
    labels = [
        replay_gain(task, algo, outcomes, probe) for task in train for algo in ALGOS
    ]
    n_target = sum(task["instance_id"] in target_ids for task in train)
    n_source = len(train) - n_target
    weights = [
        n_source / n_target if n_source and n_target and task["instance_id"] in target_ids
        else 1.0
        for task in train for _ in ALGOS
    ]
    model = CatBoostRegressor(
        iterations=180, depth=4, learning_rate=0.05, l2_leaf_reg=5,
        random_seed=42, thread_count=1, verbose=False,
    )
    model.fit(train_frame, labels, cat_features=categorical, sample_weight=weights)
    test_frame, _ = _frame(
        [features(task, mode, algo) for task in test for algo in ALGOS],
        columns=train_frame.columns,
    )
    scores = model.predict(test_frame).reshape(len(test), len(ALGOS))
    scores[:, ALGOS.index(DEFAULT_ALGO)] = 0.0
    return scores


def mean_scores(train, test, outcomes, probe):
    average = np.mean([
        [replay_gain(task, algo, outcomes, probe) for algo in ALGOS]
        for task in train
    ], axis=0)
    return np.tile(average, (len(test), 1))


def nearest_scores(train, test, outcomes, probe, k=5, risk_penalty=0.0):
    names = tuple(features(train[0], "normalized"))
    x_train = np.array([[features(task, "normalized")[name] for name in names]
                        for task in train])
    x_test = np.array([[features(task, "normalized")[name] for name in names]
                       for task in test])
    center = np.median(x_train, axis=0)
    scale = np.maximum(np.std(x_train, axis=0), 1e-6)
    x_train = np.clip((x_train - center) / scale, -5, 5)
    x_test = np.clip((x_test - center) / scale, -5, 5)
    gains = np.array([
        [replay_gain(task, algo, outcomes, probe) for algo in ALGOS]
        for task in train
    ])
    scores = []
    for point in x_test:
        nearest = np.argsort(np.sum((x_train - point) ** 2, axis=1))[:k]
        local = gains[nearest]
        score = np.mean(local, axis=0)
        if risk_penalty:
            score -= risk_penalty * np.std(local, axis=0, ddof=1) / np.sqrt(len(nearest))
        scores.append(score)
    return np.asarray(scores)


def select(scores, threshold=0.0):
    choices = []
    for row in scores:
        index = int(np.argmax(row))
        choices.append(ALGOS[index] if row[index] > threshold else DEFAULT_ALGO)
    return choices


def record_policy(records, test, outcomes, probe, split, method, scores,
                  threshold=0.0, adapt_n=0):
    choices = select(scores, threshold)
    for task, chosen in zip(test, choices):
        gain = replay_gain(task, chosen, outcomes, probe)
        records.append({
            "protocol": split["protocol"], "family": task["family"],
            "fold": split["fold"], "probe_evals": probe, "method": method,
            "threshold": threshold, "adapt_n": adapt_n,
            "instance_id": task["instance_id"], "chosen": chosen,
            "gain": gain, "switched": chosen != DEFAULT_ALGO,
            "oracle_gain": max(replay_gain(task, algo, outcomes, probe) for algo in ALGOS),
        })


def split_designs(target, designs, n_splits=3):
    groups = [designs[task["instance_id"]] for task in target]
    for fold, (train_idx, test_idx) in enumerate(
        GroupKFold(n_splits=n_splits).split(np.arange(len(target)), groups=groups)
    ):
        available = sorted({groups[i] for i in train_idx})
        selected = set(np.random.default_rng(42 + fold).choice(
            available, size=2, replace=False
        ))
        adapt = [target[i] for i in train_idx if groups[i] in selected]
        test = [target[i] for i in test_idx]
        if not adapt or {designs[t["instance_id"]] for t in adapt} & {
            designs[t["instance_id"]] for t in test
        }:
            raise ValueError("Target adaptation design overlaps held-out design")
        yield fold, adapt, test


def evaluate(views, outcomes, designs, probes=PROBES):
    records, splits = [], []
    for probe in probes:
        tasks = views[probe]
        for family in sorted({task["family"] for task in tasks}):
            source = [task for task in tasks if task["family"] != family]
            target = [task for task in tasks if task["family"] == family]
            if not source or not target:
                raise ValueError("Source and target must each contain tasks")
            source_mean = mean_scores(source, target, outcomes, probe)
            source_normalized = replay_scores(source, target, outcomes, probe)
            source_raw = replay_scores(source, target, outcomes, probe, mode="raw")
            split = {"protocol": "zero_shot_family", "family": family,
                     "fold": None, "probe_evals": probe,
                     "source_n": len(source), "adapt_n": 0, "test_n": len(target)}
            splits.append(split)
            for method, scores in (
                ("default", np.zeros_like(source_mean)),
                ("fixed_source_schedule", source_mean),
                ("source_replay_raw", source_raw),
                ("source_replay_normalized", source_normalized),
            ):
                record_policy(records, target, outcomes, probe, split, method, scores)
            for fold, adapt, test in split_designs(target, designs):
                split = {"protocol": "held_out_design", "family": family,
                         "fold": fold, "probe_evals": probe,
                         "source_n": len(source), "adapt_n": len(adapt),
                         "test_n": len(test),
                         "adapt_designs": len({designs[t["instance_id"]] for t in adapt}),
                         "test_designs": len({designs[t["instance_id"]] for t in test})}
                splits.append(split)
                policies = (
                    ("default", np.zeros((len(test), len(ALGOS)))),
                    ("fixed_source_schedule", mean_scores(source, test, outcomes, probe)),
                    ("fixed_target_schedule", mean_scores(adapt, test, outcomes, probe)),
                    ("target_replay_model", replay_scores(adapt, test, outcomes, probe)),
                    ("pooled_replay_model", replay_scores(
                        source + adapt, test, outcomes, probe,
                        target_ids={task["instance_id"] for task in adapt}
                    )),
                    ("target_replay_knn", nearest_scores(adapt, test, outcomes, probe)),
                    ("target_knn_risk_penalty", nearest_scores(
                        adapt, test, outcomes, probe, risk_penalty=1.64
                    )),
                )
                for method, scores in policies:
                    record_policy(records, test, outcomes, probe, split, method,
                                  scores, adapt_n=len(adapt))
                    if method in ("target_replay_model", "pooled_replay_model"):
                        record_policy(records, test, outcomes, probe, split,
                                      method + "_threshold_005", scores,
                                      threshold=0.05, adapt_n=len(adapt))
    return records, splits


def summarize(records):
    grouped = defaultdict(list)
    for row in records:
        grouped[(row["protocol"], row["family"], row["probe_evals"],
                 row["method"])].append(row)
    summary = []
    for (protocol, family, probe, method), rows in sorted(grouped.items()):
        if protocol == "held_out_design" and len({r["instance_id"] for r in rows}) != len(rows):
            raise ValueError("Held-out design test instances repeated across folds")
        summary.append({
            "protocol": protocol, "family": family, "probe_evals": probe,
            "method": method, "n": len(rows),
            "mean_gain": float(np.mean([r["gain"] for r in rows])),
            "harm_rate": float(np.mean([r["gain"] < -1e-8 for r in rows])),
            "switch_rate": float(np.mean([r["switched"] for r in rows])),
            "oracle_mean_gain": float(np.mean([r["oracle_gain"] for r in rows])),
        })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", type=Path, required=True)
    args = parser.parse_args()
    views = {
        probe: load_tasks(DEFAULT_DIRS, probe_evals=probe, skip_short=True)
        for probe in PROBES
    }
    ids = {probe: {task["instance_id"] for task in tasks} for probe, tasks in views.items()}
    shared = set.intersection(*ids.values())
    if not shared:
        raise ValueError("No tasks have all three observed probe lengths")
    views = {
        probe: [task for task in tasks if task["instance_id"] in shared]
        for probe, tasks in views.items()
    }
    designs = design_keys(DEFAULT_DIRS)
    outcomes = load_replay(DEFAULT_DIRS)
    if not {(iid, algo) for iid in shared for algo in ALGOS} <= set(outcomes):
        raise ValueError("Missing or unexpected candidate trajectories")
    records, splits = evaluate(views, outcomes, designs)
    report = {
        "protocol": "Audited two-family offline replay: default seed0 probe, independent candidate seed0 restart, best incumbent kept; at most 30 solver calls.",
        "data_universe": "Isolated audited PDE batches, not the older curated paper/training universe.",
        "source_directories": [str(path) for path in DEFAULT_DIRS],
        "observed_task_counts": {str(probe): len(ids[probe]) for probe in PROBES},
        "common_task_count": len(shared),
        "limitations": [
            "Only two families for zero-shot transfer",
            "No optimizer state transfer; candidate restart is counterfactual",
            "Target adaptation uses full historical candidate seed0 trajectories; not deployment-costed",
            "Held-out design still shares objective expressions within a family",
            "Exploratory methods and probe sizes, not chosen on an independent validation family",
            "Tasks whose default run ended before the longest probe are excluded from every probe comparison",
            "Threshold 0.05 and neighbor risk penalty 1.64 are exploratory, not calibrated guarantees",
        ],
        "splits": splits, "results": summarize(records),
    }
    args.out_dir.mkdir(parents=True, exist_ok=False)
    (args.out_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
        encoding="utf-8",
    )
    print(f"Saved {len(records)} predictions and {len(report['results'])} summaries to {args.out_dir}")


if __name__ == "__main__":
    main()
