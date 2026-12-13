"""Evaluate best-algorithm prediction from static features and one early curve."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupKFold

from scripts.train_curve_policy import _checkpoint_features_from_events, _instance_features


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIRS = (
    ROOT / "results/expansion_20261110_budget30/ex_optimcontrol_inverse_v2_balance",
    ROOT / "results/expansion_20261110_budget30/ex_vi_obstacle_v2_balance",
)
DEFAULT_ALGO = "SciPy-Nelder-Mead"
PROBE_EVALS = 10


def rows(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def objective_features(expression):
    match = re.search(r"result\.get\('([^']+)'", expression)
    target = re.search(r"\)\s*-\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", expression)
    return {
        "objective_metric": match.group(1) if match else "unknown",
        "target_value": float(target.group(1)) if target else 0.0,
        "has_target": int(target is not None),
    }


def winner_set(values):
    best = min(values.values())
    return {
        algo for algo, value in values.items()
        if math.isclose(value, best, rel_tol=1e-9, abs_tol=1e-8)
    }


def load_tasks(directories, probe_evals=PROBE_EVALS, skip_short=False):
    tasks = []
    for directory in directories:
        directory = Path(directory)
        instances = {row["instance_id"]: row for row in rows(directory / "problem_instance.jsonl")}
        summaries = {
            row["run_id"]: row
            for row in rows(directory / "run_summary.jsonl")
            if row["backend_lib"] == "SciPy" and row["method"] == "Nelder-Mead" and row["seed"] == 0
        }
        default_run = {row["instance_id"]: rid for rid, row in summaries.items()}
        traces = defaultdict(list)
        for event in rows(directory / "iteration_event.jsonl"):
            rid = event["run_id"]
            if rid in summaries and 1 <= event["eval_index"] <= probe_evals:
                traces[rid].append(event)

        for row in rows(directory / "dataset.jsonl"):
            iid = row["instance_id"]
            values = {}
            for candidate in row["candidates"]:
                algo = f"{candidate['optimizer']}-{candidate['method']}"
                runs = candidate["runs"]
                if len(runs) != 3 or any(run.get("solver_valid") is not True for run in runs):
                    raise ValueError(f"Incomplete or invalid candidate for {iid}: {algo}")
                values[algo] = sum(float(run["best_value"]) for run in runs) / len(runs)
            if len(values) != 9 or DEFAULT_ALGO not in values:
                raise ValueError(f"Unexpected candidate set for {iid}")
            trace = sorted(traces[default_run[iid]], key=lambda event: event["eval_index"])
            indices = [event["eval_index"] for event in trace]
            if indices != list(range(1, probe_evals + 1)):
                if skip_short and indices and indices == list(range(1, len(indices) + 1)):
                    continue
                raise ValueError(f"Missing early default trajectory for {iid}")
            if any(event.get("solver_status") != "ok" for event in trace):
                raise ValueError(f"Failed early solver evaluation for {iid}")
            checkpoint = _checkpoint_features_from_events(trace, [probe_evals])[probe_evals]
            static = _instance_features(instances[iid])
            static.update(objective_features(row["objective_expression"]))
            curve = {
                f"early_{key}": float(value) if value is not None else -1.0
                for key, value in checkpoint.items()
            }
            tasks.append({
                "instance_id": iid,
                "family": row["problem_type"],
                "objective_expression": row["objective_expression"],
                "static": static,
                "curve": curve,
                "values": values,
            })
    if len({task["instance_id"] for task in tasks}) != len(tasks):
        raise ValueError("Duplicate task identifiers across sources")
    if len({tuple(sorted(task["values"])) for task in tasks}) != 1:
        raise ValueError("Candidate sets differ across sources")
    return tasks


def features(task, algo, mode):
    result = {"candidate_algo": algo}
    if mode in ("static", "combined"):
        result.update(task["static"])
    if mode in ("curve", "combined"):
        result.update(task["curve"])
    return result


def model_predictions(train, test, mode, seed):
    algos = sorted(train[0]["values"])
    x_train, y_train = [], []
    for task in train:
        best = min(math.log1p(value) for value in task["values"].values())
        for algo in algos:
            x_train.append(features(task, algo, mode))
            y_train.append(math.log1p(task["values"][algo]) - best)
    frame = pd.DataFrame(x_train).fillna(0.0)
    categories = [name for name in ("candidate_algo", "objective_metric") if name in frame.columns]
    for name in categories:
        frame[name] = frame[name].astype(str)
    model = CatBoostRegressor(
        iterations=250, depth=4, learning_rate=0.05, l2_leaf_reg=5,
        loss_function="RMSE", random_seed=seed, thread_count=1, verbose=False,
    )
    model.fit(frame, y_train, cat_features=categories)

    x_test = [features(task, algo, mode) for task in test for algo in algos]
    test_frame = pd.DataFrame(x_test).reindex(columns=frame.columns).fillna(0.0)
    for name in categories:
        test_frame[name] = test_frame[name].astype(str)
    predicted = model.predict(test_frame).reshape(len(test), len(algos))
    return [algos[int(np.argmin(scores))] for scores in predicted]


def evaluate(tasks, seed=42):
    families = sorted({task["family"] for task in tasks})
    if len(families) < 2:
        raise ValueError("At least two families are needed for transfer evaluation")
    groups = [f"{task['family']}::{task['objective_expression']}" for task in tasks]
    indices = np.arange(len(tasks))
    splits = [
        ("grouped_objective_5fold", list(train), list(test))
        for train, test in GroupKFold(n_splits=5).split(indices, groups=groups)
    ]
    splits.extend(
        ("leave_one_family_out", [i for i, task in enumerate(tasks) if task["family"] != family],
         [i for i, task in enumerate(tasks) if task["family"] == family])
        for family in families
    )

    records = []
    for protocol, train_ids, test_ids in splits:
        train = [tasks[i] for i in train_ids]
        test = [tasks[i] for i in test_ids]
        counts = Counter(algo for task in train for algo in winner_set(task["values"]))
        majority = sorted(counts, key=lambda algo: (-counts[algo], algo))[0]
        decisions = {
            "default": [DEFAULT_ALGO] * len(test),
            "train_majority": [majority] * len(test),
        }
        for mode in ("static", "curve", "combined"):
            decisions[mode] = model_predictions(train, test, mode, seed)
        for index, task in enumerate(test):
            values = task["values"]
            best = min(values.values())
            winners = winner_set(values)
            for mode, selections in decisions.items():
                selected = selections[index]
                records.append({
                    "protocol": protocol,
                    "family": task["family"],
                    "instance_id": task["instance_id"],
                    "objective_expression": task["objective_expression"],
                    "mode": mode,
                    "chosen": selected,
                    "is_optimal": selected in winners,
                    "unique_optimum": len(winners) == 1,
                    "log_regret": math.log1p(values[selected]) - math.log1p(best),
                    "log_gain_vs_default": math.log1p(values[DEFAULT_ALGO]) - math.log1p(values[selected]),
                })
    return records


def summarize(records):
    grouped = defaultdict(list)
    for row in records:
        grouped[(row["protocol"], row["mode"])].append(row)
    return {
        protocol: {
            mode: {
                "n": len(subset),
                "tie_aware_accuracy": float(np.mean([row["is_optimal"] for row in subset])),
                "unique_n": sum(row["unique_optimum"] for row in subset),
                "unique_accuracy": float(np.mean([
                    row["is_optimal"] for row in subset if row["unique_optimum"]
                ])) if any(row["unique_optimum"] for row in subset) else None,
                "mean_log_regret": float(np.mean([row["log_regret"] for row in subset])),
                "mean_log_gain_vs_default": float(np.mean([
                    row["log_gain_vs_default"] for row in subset
                ])),
                "win_rate_vs_default": float(np.mean([
                    row["log_gain_vs_default"] > 1e-8 for row in subset
                ])),
                "loss_rate_vs_default": float(np.mean([
                    row["log_gain_vs_default"] < -1e-8 for row in subset
                ])),
            }
            for (p, mode), subset in sorted(grouped.items()) if p == protocol
        }
        for protocol in sorted({row["protocol"] for row in records})
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    tasks = load_tasks(DEFAULT_DIRS)
    records = evaluate(tasks, seed=args.seed)
    report = {
        "protocol": "9 candidates, 30 solver evaluations per run, 3 seeds per final label",
        "probe": "Only SciPy-Nelder-Mead seed 0, evaluations 1-10; final result uses 30 evaluations",
        "limitation": "Offline prediction of independent full runs; warm-up cost and optimizer-state transfer are not included in policy utility.",
        "data_universe": "Two audited, isolated PDE batches; not the existing curated paper/training universe.",
        "source_directories": [str(path) for path in DEFAULT_DIRS],
        "n_tasks": len(tasks),
        "n_all_tied": sum(len(winner_set(task["values"])) == 9 for task in tasks),
        "n_unique_winner": sum(len(winner_set(task["values"])) == 1 for task in tasks),
        "results": summarize(records),
    }
    args.out_dir.mkdir(parents=True, exist_ok=False)
    (args.out_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
