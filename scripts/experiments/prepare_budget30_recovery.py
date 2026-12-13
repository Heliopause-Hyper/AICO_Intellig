"""Prepare isolated continuations of interrupted budget-30 PDE batches."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts.generate_classification_data import (
    _advection2d_family_v1_generate_instances,
    _blackscholes2d_family_v1_generate_instances,
    _shard_keep,
)


ROOT = Path(__file__).resolve().parents[2]
BATCHES = {
    "advection": (
        "ex_advection_budget30_full_20261112.json",
        "advection_budget30_full_20261112",
        _advection2d_family_v1_generate_instances,
    ),
    "blackscholes": (
        "ex_blackscholes_budget30_full_20261112.json",
        "blackscholes_budget30_large_20261112",
        _blackscholes2d_family_v1_generate_instances,
    ),
}


def rows(path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{number}: invalid JSON") from exc


def grouped(path):
    result = defaultdict(list)
    for row in rows(path):
        result[row["instance_id"]].append(row)
    return result


def complete_instances(source, tasks, config):
    expected = {
        (candidate["optimizer"], candidate["method"], seed)
        for candidate in config["candidates"]
        for seed in config["seeds"]
    }
    if len(expected) != len(config["candidates"]) * len(config["seeds"]):
        raise ValueError("Duplicate candidate/seed combinations")

    runs = grouped(source / "runs.jsonl")
    optimizers = grouped(source / "optimizer_run.jsonl")
    summaries = grouped(source / "run_summary.jsonl")
    datasets = grouped(source / "dataset.jsonl")
    problems = grouped(source / "problem_instance.jsonl")
    events = Counter(row["run_id"] for row in rows(source / "iteration_event.jsonl"))
    valid = set()

    for task in tasks:
        iid = task["instance_id"]
        r, o, s = runs[iid], optimizers[iid], summaries[iid]
        if not all(len(group) == len(expected) for group in (r, o, s)):
            continue
        if len(datasets[iid]) != 1 or len(problems[iid]) != 1:
            continue
        dataset = datasets[iid][0]
        if any(dataset[key] != json.loads(json.dumps(task[key])) for key in
               ("problem_type", "opt_params", "param_ranges", "objective_expression")):
            raise ValueError(f"Generated task changed: {iid}")
        if {
            (row["optimizer"], row["method"], row["seed"]) for row in r
        } != expected:
            continue
        if {
            (row["backend_lib"], row["optimizer_name"], row["seed"]) for row in o
        } != expected:
            continue
        run_ids = {row["run_id"] for row in o}
        if len(run_ids) != len(expected):
            continue
        if {row["run_id"] for row in r} != run_ids:
            continue
        if {row["run_id"] for row in s} != run_ids:
            continue
        summary_by_id = {row["run_id"]: row for row in s}
        for row in o:
            run_id = row["run_id"]
            count = events[run_id]
            if count < 1 or count > config["budget"]["max_iterations"]:
                break
            if summary_by_id[run_id]["num_evals"] != count:
                break
            run_dir = (
                source / "runs" / task["problem_type"]
                / f"{row['backend_lib']}_{row['optimizer_name']}" / run_id
            )
            try:
                trajectory = json.loads((run_dir / "trajectory.json").read_text())
                result = json.loads((run_dir / "result.json").read_text())
            except (OSError, json.JSONDecodeError):
                break
            if len(trajectory) != count or result["seed"] != row["seed"]:
                break
        else:
            valid.add(iid)
    return valid


def prepare(batch, output):
    config_name, source_name, generator = BATCHES[batch]
    config = json.loads((ROOT / "training" / config_name).read_text())
    tasks = generator(config, config["budget"], config["seeds"])
    task_ids = [task["instance_id"] for task in tasks]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("Generated tasks do not have unique IDs")

    original = ROOT / "results" / source_name
    sources = sorted(original.glob("shard_0?")) if batch == "blackscholes" else [original]
    if len(sources) != config.get("shard_count", 1):
        raise ValueError("Missing original shards")
    complete = set()
    for index, source in enumerate(sources):
        saved = source.parent / f"config_shard_{index:02d}.json" if batch == "blackscholes" else source / "config_used.json"
        saved_config = json.loads(saved.read_text())
        expected_config = {**config, "shard_index": index} if batch == "blackscholes" else config
        if saved_config != expected_config:
            raise ValueError(f"Saved configuration changed: {saved}")
        selected = [
            task for task in tasks
            if _shard_keep(
                task["problem_type"], task["opt_params"],
                task["objective_expression"], index, len(sources)
            )
        ]
        complete.update(complete_instances(source, selected, config))

    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    continuation = {
        **config,
        "auto": False,
        "shard_count": 1,
        "shard_index": 0,
        "instances": [task for task in tasks if task["instance_id"] not in complete],
    }
    (output / "config.json").write_text(json.dumps(continuation, ensure_ascii=False, indent=2) + "\n")
    manifest = {
        "source": str(original),
        "expected_tasks": len(tasks),
        "validated_complete_tasks": len(complete),
        "recovery_tasks": len(continuation["instances"]),
        "runs_per_task": len(config["candidates"]) * len(config["seeds"]),
        "validated_instance_ids": sorted(complete),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in manifest.items() if key != "validated_instance_ids"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", choices=BATCHES)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.batch, args.output)
