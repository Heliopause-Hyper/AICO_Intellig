"""Leave-one-family-out, equal-eight-evaluation offline routing diagnostic."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier


FAMILIES = ("inverse", "heat", "advection", "thmf", "iaea")
ALGORITHMS = ("SciPy-Powell", "Hyperopt-Random")
PROBE = 3
REMAINING = 5
FEATURE_SETS = {
    "static": ("static",),
    "early_curve": ("curve",),
    "combined": ("static", "curve"),
}


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def feasible_best(events):
    values = [
        float(row["loss_value"])
        for row in events
        if row.get("feasible_flag") and row.get("solver_status") == "ok"
        and row.get("loss_value") is not None
    ]
    return min(values) if values else None


def features(instance, prefix):
    lower = instance["var_lower_bound_json"]
    upper = instance["var_upper_bound_json"]
    widths = [float(b) - float(a) for a, b in zip(lower, upper)]
    losses = [float(row["loss_value"]) for row in prefix]
    best = list(np.minimum.accumulate(losses))
    scale = max(abs(losses[0]), 1e-6)
    last_improvement = max(
        index for index, value in enumerate(best)
        if index == 0 or value < best[index - 1] - 1e-12
    )
    objective = instance.get("objective_type") or ""
    return {
        "static": [
            float(instance["decision_dim"]),
            float(instance.get("num_constraints", 0)),
            float(instance.get("constraint_density", 0)),
            math.log1p(max(widths)),
            math.log1p(sum(widths) / len(widths)),
            math.log1p(max(widths) / max(min(widths), 1e-9)),
            float(objective == "target_matching"),
            float(objective == "max"),
        ],
        "curve": [
            float(np.clip((losses[0] - best[-1]) / scale, 0, 5)),
            float(np.clip(np.mean(best) / scale, -5, 5)),
            sum(bool(row["feasible_flag"]) for row in prefix) / len(prefix),
            float(len(prefix) - last_improvement - 1),
            float(np.clip((losses[-1] - best[-1]) / scale, -5, 5)),
        ],
    }


def load(root):
    tasks = []
    excluded = Counter()
    seen_ids = set()
    for family in FAMILIES:
        for instance_path in sorted((root / family).glob(
            "*/tasks/*/attempt_*/data/problem_instance.jsonl"
        )):
            folder = instance_path.parent
            instance, = read_rows(instance_path)
            iid = instance["instance_id"]
            if iid in seen_ids:
                raise ValueError(f"Duplicate instance: {iid}")
            seen_ids.add(iid)
            runs = read_rows(folder / "optimizer_run.jsonl")
            if len(runs) != 2 or any(row["seed"] != 0 for row in runs):
                raise ValueError(f"Unexpected optimizer runs: {iid}")
            traces = defaultdict(list)
            for event in read_rows(folder / "iteration_event.jsonl"):
                traces[event["run_id"]].append(event)
            by_algo = {}
            for run in runs:
                algo = f"{run['backend_lib']}-{run['optimizer_name']}"
                trace = sorted(traces[run["run_id"]], key=lambda event: event["eval_index"])
                if algo in by_algo or len(trace) != 8 or [
                    event["eval_index"] for event in trace
                ] != list(range(1, 9)):
                    raise ValueError(f"Missing eight-step trajectory: {iid} {algo}")
                if any(
                    row["solver_status"] != "ok"
                    or row["loss_value"] is None
                    or not math.isfinite(float(row["loss_value"]))
                    for row in trace
                ):
                    raise ValueError(f"Invalid solver evaluation: {iid} {algo}")
                by_algo[algo] = trace
            if set(by_algo) != set(ALGORITHMS):
                raise ValueError(f"Unexpected candidate algorithms: {iid}")
            default, random = by_algo[ALGORITHMS[0]], by_algo[ALGORITHMS[1]]
            baseline = feasible_best(default)
            prefix = feasible_best(default[:PROBE])
            candidate = feasible_best(random[:REMAINING])
            if baseline is None or prefix is None or candidate is None:
                excluded[family] += 1
                continue
            switched = min(prefix, candidate)
            scale = max(abs(baseline), abs(prefix), abs(candidate), 1e-6)
            gain = (baseline - switched) / scale
            tasks.append({
                "id": iid, "family": family, "gain": gain,
                "beneficial": gain > 1e-6,
                "features": features(instance, default[:PROBE]),
            })
    if len(seen_ids) != 549:
        raise ValueError(f"Unexpected source universe: {len(seen_ids)} instead of 549")
    return tasks, excluded


def summarize(rows):
    gains = [row["gain"] if row["switch"] else 0.0 for row in rows]
    return {
        "n": len(rows),
        "switch_rate": float(np.mean([row["switch"] for row in rows])),
        "win_rate": float(np.mean([gain > 1e-6 for gain in gains])),
        "harm_rate": float(np.mean([gain < -1e-6 for gain in gains])),
        "mean_normalized_gain": float(np.mean(gains)),
    }


def evaluate(tasks):
    decisions = []
    folds = []
    for held_out in FAMILIES:
        train = [task for task in tasks if task["family"] != held_out]
        test = [task for task in tasks if task["family"] == held_out]
        if not train or not test or {task["id"] for task in train} & {task["id"] for task in test}:
            raise ValueError(f"Invalid leave-one-family-out fold: {held_out}")
        folds.append({"held_out_family": held_out, "train": len(train), "test": len(test)})
        majority = sum(task["beneficial"] for task in train) > len(train) / 2
        choices = {
            "always_powell": [False] * len(test),
            "always_switch": [True] * len(test),
            "train_majority": [majority] * len(test),
            "oracle": [task["beneficial"] for task in test],
        }
        for name, parts in FEATURE_SETS.items():
            x_train = np.asarray([
                [value for part in parts for value in task["features"][part]]
                for task in train
            ])
            x_test = np.asarray([
                [value for part in parts for value in task["features"][part]]
                for task in test
            ])
            labels = np.asarray([task["beneficial"] for task in train])
            if len(set(labels)) == 1:
                probs = np.full(len(test), float(labels[0]))
            else:
                model = RandomForestClassifier(
                    n_estimators=120, min_samples_leaf=8, max_features=0.8,
                    random_state=42, n_jobs=1,
                )
                model.fit(x_train, labels)
                probs = model.predict_proba(x_test)[:, list(model.classes_).index(True)]
            choices[name] = list(probs > 0.5)
            choices[f"{name}_conservative"] = list(probs > 0.65)
        for name, selected in choices.items():
            for task, switch in zip(test, selected):
                decisions.append({
                    "family": held_out, "instance_id": task["id"],
                    "policy": name, "switch": bool(switch), "gain": task["gain"],
                })
    overall = {}
    family_results = {}
    for policy in sorted({row["policy"] for row in decisions}):
        subset = [row for row in decisions if row["policy"] == policy]
        overall[policy] = summarize(subset)
        family_results[policy] = {
            family: summarize([row for row in subset if row["family"] == family])
            for family in FAMILIES
        }
    return decisions, folds, overall, family_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    tasks, excluded = load(args.source)
    decisions, folds, overall, family_results = evaluate(tasks)
    report = {
        "protocol": "LOFO: 3 Powell evaluations, then either 5 fresh Random evaluations or 5 more Powell evaluations; 8 total per policy",
        "limitation": "Offline independent-restart replay, one seed and two algorithms only; not a deployed state-transfer policy.",
        "eligibility": "Only instances with a feasible Powell prefix/full run and feasible Random five-step prefix; others excluded.",
        "source": str(args.source.resolve()),
        "total_instances": 549, "eligible": len(tasks),
        "excluded_by_family": dict(excluded), "folds": folds,
        "beneficial_switches": sum(task["beneficial"] for task in tasks),
        "overall": overall, "by_family": family_results,
    }
    args.out.mkdir(parents=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.out / "decisions.jsonl").open("w") as handle:
        for row in decisions:
            handle.write(json.dumps(row) + "\n")
    print(json.dumps({key: report[key] for key in (
        "total_instances", "eligible", "excluded_by_family", "beneficial_switches",
        "overall",
    )}, indent=2))


if __name__ == "__main__":
    main()
