"""Run a separate, audited two-algorithm budget-8 FreeFEM tier."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from scripts.paper_experiments.run_budget30_recovery import ROOT, preflight, task_is_complete


FAMILIES = ("inverse", "heat", "advection", "thmf", "iaea")
CACHED_FAMILIES = frozenset(("inverse", "thmf", "iaea"))
TARGET = 120
BUDGET = {"max_iterations": 8, "time_limit_s": 600.0}
CANDIDATES = [
    {"optimizer": "SciPy", "method": "Powell"},
    {"optimizer": "Hyperopt", "method": "Random"},
]


def source_tasks(relative, start=0):
    path = ROOT / relative
    return json.loads(path.read_text())["instances"][start:]


def designs():
    groups = {
        "inverse": source_tasks("results/balance_20261119/inverse/full/config.json"),
        "heat": (
            source_tasks("results/balance_20261119/heat/full/config.json")
            + source_tasks("results/balance_next_20261119/heat/full/config.json")
            + source_tasks("results/balance_20261119/heat/pilot/config.json")
        ),
        "advection": source_tasks("results/advection_budget30_recovery_20261119/config.json", 10),
        "thmf": (
            source_tasks("results/balance_next_20261119/thmf/full/config.json")
            + source_tasks("results/balance_next_20261119/thmf/pilot/config.json", 1)
        ),
        "iaea": source_tasks("results/balance_20261119/iaea/full/config.json"),
    }
    selected = {}
    all_ids = set()
    for family in FAMILIES:
        tasks = groups[family][:TARGET]
        if len(tasks) < 2:
            raise ValueError(f"{family}: fewer than two available designs")
        updated = []
        for task in tasks:
            instance_id = task["instance_id"]
            if instance_id in all_ids:
                raise ValueError(f"Duplicate design ID: {instance_id}")
            all_ids.add(instance_id)
            typed = {**(task.get("typed_config_json") or {}),
                     "budget_eval": BUDGET["max_iterations"],
                     "budget_walltime_sec": BUDGET["time_limit_s"]}
            if family in CACHED_FAMILIES and any(
                word in (task["objective_expression"] + json.dumps(typed.get("constraints", []))).lower()
                for word in ("cpu", "time", "duration", "elapsed")
            ):
                raise ValueError(f"Time-dependent objective or constraint: {instance_id}")
            updated.append({**task, "typed_config_json": typed})
        selected[family] = updated
    return selected


def selection_digest(groups):
    payload = json.dumps(groups, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def prepare(path):
    groups = designs()
    if path.exists():
        raise FileExistsError(f"Fast-tier directory already exists: {path}")
    path.mkdir(parents=True)
    manifest = {
        "tier": "freefem_budget8_two_algorithms_one_seed",
        "counts": {name: len(tasks) for name, tasks in groups.items()},
        "design_sha256": selection_digest(groups),
        "cached_families": sorted(CACHED_FAMILIES),
        "sources": {
            "inverse": ["balance_20261119/inverse/full"],
            "heat": ["balance_20261119/heat/full", "balance_next_20261119/heat/full",
                     "balance_20261119/heat/pilot"],
            "advection": ["advection_budget30_recovery_20261119/config.json:from_index_10"],
            "thmf": ["balance_next_20261119/thmf/full", "balance_next_20261119/thmf/pilot:from_index_1"],
            "iaea": ["balance_20261119/iaea/full"],
        },
    }
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for family in FAMILIES:
        for phase, tasks in (("pilot", groups[family][:2]), ("full", groups[family][2:])):
            folder = path / family / phase
            folder.mkdir(parents=True)
            config = {
                "auto": False,
                "resume": True,
                "stable_instance_ids": True,
                "experiment_tier": manifest["tier"],
                "enable_exact_eval_cache": family in CACHED_FAMILIES,
                "budget": BUDGET,
                "seeds": [0],
                "candidates": CANDIDATES,
                "instances": tasks,
            }
            (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
            (folder / "manifest.json").write_text(
                json.dumps({"recovery_tasks": len(tasks), "runs_per_task": 2}, indent=2) + "\n"
            )
    print(f"Prepared {manifest['counts']} in {path}", flush=True)


def complete_task(folder, index):
    task_dir = folder / "tasks" / f"{index:04d}"
    return any(
        task_is_complete(attempt / "data", 2)
        for attempt in sorted(task_dir.glob("attempt_*"))
    )


def run_phase(folder):
    config = json.loads((folder / "config.json").read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    tasks = config["instances"]
    if len(tasks) != manifest["recovery_tasks"] or manifest["runs_per_task"] != 2:
        raise ValueError(f"Invalid phase manifest: {folder}")
    if not tasks:
        return
    if config["budget"] != BUDGET or config["seeds"] != [0] or config["candidates"] != CANDIDATES:
        raise ValueError(f"Fast-tier budget, seed or candidates changed: {folder}")
    if config.get("experiment_tier") != "freefem_budget8_two_algorithms_one_seed":
        raise ValueError(f"Missing tier provenance: {folder}")
    if config.get("enable_exact_eval_cache") is not (folder.parent.name in CACHED_FAMILIES):
        raise ValueError(f"Unsafe cache setting: {folder}")
    if len({task["instance_id"] for task in tasks}) != len(tasks):
        raise ValueError(f"Duplicate instance ID: {folder}")

    preflight(tasks[0])
    for index, task in enumerate(tasks):
        job_config = {**config, "instances": [task]}
        for attempt in range(3):
            job = folder / "tasks" / f"{index:04d}" / f"attempt_{attempt}"
            output = job / "data"
            if job.exists():
                if json.loads((job / "config.json").read_text()) != job_config:
                    raise ValueError(f"Existing attempt has changed configuration: {job}")
                if task_is_complete(output, 2):
                    break
                continue
            job.mkdir(parents=True)
            config_path = job / "config.json"
            config_path.write_text(json.dumps(job_config, indent=2) + "\n")
            print(f"{folder}: {index + 1}/{len(tasks)} attempt {attempt}", flush=True)
            with (job / "run.log").open("w") as log:
                result = subprocess.run(
                    [sys.executable, "-u", "-m", "scripts.generate_classification_data",
                     "--config", str(config_path), "--out_dir", str(output)],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False,
                )
            if result.returncode == 0 and task_is_complete(output, 2):
                break
            print(f"Audit failed: {job} (exit {result.returncode})", flush=True)
        else:
            raise RuntimeError(f"Three failed attempts: {folder} task {index}")
        if (index + 1) % 10 == 0 or index + 1 == len(tasks):
            print(f"Verified {index + 1}/{len(tasks)} in {folder}", flush=True)


def run_all(path):
    manifest = json.loads((path / "manifest.json").read_text())
    groups = designs()
    if (
        manifest["counts"] != {name: len(groups[name]) for name in FAMILIES}
        or manifest["design_sha256"] != selection_digest(groups)
    ):
        raise ValueError("Source design selection has changed since preparation")
    for family in FAMILIES:
        run_phase(path / family / "pilot")
    if not all(
        complete_task(path / family / "pilot", index)
        for family in FAMILIES for index in range(2)
    ):
        raise RuntimeError("A pilot failed audit; full phases will not run")
    print("All family pilots passed; starting full phases", flush=True)
    for family in FAMILIES:
        run_phase(path / family / "full")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run-all"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    (prepare if args.action == "prepare" else run_all)(directory)
