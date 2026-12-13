"""Validate, then extend CORCA state and burnup instances serially."""

import argparse
import fcntl
import json
import math
import random
import subprocess
import sys
from pathlib import Path

from scripts.generate_classification_data import _make_stable_instance_id_v2
from scripts.paper_experiments.queue_family_balance import prior_designs, signature
from scripts.paper_experiments.run_budget30_recovery import ROOT, preflight, task_is_complete


KINDS = ("state", "burnup")
COUNT_PER_KIND = 20
CONFIG = {
    "auto": False,
    "resume": True,
    "stable_instance_ids": True,
    "budget": {"max_iterations": 8, "time_limit_s": 300.0},
    "seeds": [0],
    "candidates": [
        {"optimizer": "SciPy", "method": "Powell"},
        {"optimizer": "Hyperopt", "method": "Random"},
    ],
}


def generate(kind, count=COUNT_PER_KIND):
    seeds = {"state": 20261120, "burnup": 20261121, "xenon": 20261122}
    rng = random.Random(seeds[kind])
    tasks = []
    for index in range(count):
        if kind == "state":
            names = (("Pp:", "Tin:"), ("Prk:", "Tin:"), ("Pp:", "Prk:"))[index % 3]
            space = {
                "Pp:": (14.2, 16.7, 0.5, 1.2),
                "Prk:": (20.0, 90.0, 12.0, 35.0),
                "Tin:": (287.0, 300.0, 3.0, 7.0),
            }
            problem_type, template, metric = "corca_state", "default", "keff"
            expression = "result.get('FQ', 1e10)"
        elif kind == "burnup":
            names = (("burnup_steps_1", "rod_1"), ("burnup_steps_1",), ("rod_1",))[index % 3]
            space = {
                "burnup_steps_1": (55.0, 100.0, 12.0, 30.0),
                "rod_1": (180.0, 225.0, 12.0, 30.0),
            }
            problem_type, template, metric = "corca_evol", "burnup", "burnup_finished"
            expression = (
                "abs(result.get('burnup_finished', 1e10) - 90.0) "
                "+ 100.0 * abs(result.get('keff', 1e10) - 1.0)"
            )
        else:
            names = (("power_1", "rod_1"), ("power_1",), ("rod_1",))[index % 3]
            space = {
                "power_1": (0.2, 0.9, 0.15, 0.4),
                "rod_1": (90.0, 220.0, 20.0, 75.0),
            }
            problem_type, template, metric = "corca_xenon", "xenon", "AO"
            expression = (
                "abs(result.get('AO', 1e10) + 50.0) "
                "+ 50.0 * abs(result.get('keff', 1e10) - 1.0)"
            )
        bounds = {}
        for name in names:
            low, high, width_min, width_max = space[name]
            width = rng.uniform(width_min, width_max)
            start = rng.uniform(low, high - width)
            bounds[name] = [round(start, 5), round(start + width, 5)]
        typed = {
            "physics_domain": "neutronics",
            "task_type": "calibration" if kind != "state" else "design_optimization",
            "objective_type": "target_matching" if kind != "state" else "min",
            "template_name": template,
            "primary_metric": metric,
        }
        if kind == "state":
            typed["objective_protocol"] = (
                "Built-in critical-boron search: keff in [1.033, 1.035], "
                "FQ <= 3.5; minimize FQ with infeasibility penalties"
            )
        task = {
            "problem_type": problem_type,
            "opt_params": list(names),
            "param_ranges": bounds,
            "objective_expression": expression,
            "typed_config_json": typed,
        }
        instance_id = _make_stable_instance_id_v2(
            {**task, "budget": CONFIG["budget"], "seeds": CONFIG["seeds"]}
        )
        task["instance_id"] = typed["instance_id"] = instance_id
        tasks.append(task)
    return tasks


def prepare(path):
    groups = {kind: generate(kind) for kind in KINDS}
    seen = prior_designs()
    identifiers = set()
    for tasks in groups.values():
        for task in tasks:
            iid = task["instance_id"]
            design = signature(task["param_ranges"])
            if iid in identifiers or design in seen:
                raise ValueError(f"Duplicate CORCA design: {iid}")
            identifiers.add(iid)
            seen.add(design)
    path.mkdir()
    for kind, tasks in groups.items():
        for phase, subset in (("pilot", tasks[:1]), ("full", tasks[1:])):
            folder = path / kind / phase
            folder.mkdir(parents=True)
            (folder / "config.json").write_text(
                json.dumps({**CONFIG, "instances": subset}, indent=2) + "\n"
            )
            (folder / "manifest.json").write_text(
                json.dumps({"recovery_tasks": len(subset), "runs_per_task": 2}, indent=2) + "\n"
            )
    print(f"Prepared {len(identifiers)} CORCA instances in {path}", flush=True)


def sync_state(path):
    tasks = generate("state")
    for phase, subset in (("pilot", tasks[:1]), ("full", tasks[1:])):
        folder = path / "state" / phase
        if (folder / "tasks").exists():
            raise RuntimeError(f"State tasks already started: {folder}")
        config_path = folder / "config.json"
        config = json.loads(config_path.read_text())
        if config["instances"] == subset:
            continue
        if len(config["instances"]) != len(subset):
            raise ValueError(f"Changed state task count: {folder}")
        config["instances"] = subset
        config_path.write_text(json.dumps(config, indent=2) + "\n")
    print("Synced unstarted state objectives and stable IDs", flush=True)


def valid_task(output, expected_runs, metric):
    if not task_is_complete(output, expected_runs):
        return False
    for trajectory in (output / "runs").rglob("trajectory.json"):
        evaluations = json.loads(trajectory.read_text())
        if not any(
            event.get("result", {}).get("success") is True
            and math.isfinite(float(event["result"].get(metric, float("nan"))))
            and math.isfinite(float(event["objective_raw"]))
            and abs(float(event["objective_raw"])) < 1e6
            for event in evaluations
        ):
            return False
    return True


def run_phase(folder):
    config = json.loads((folder / "config.json").read_text())
    expected = json.loads((folder / "manifest.json").read_text())["runs_per_task"]
    tasks = config["instances"]
    if len(tasks) != json.loads((folder / "manifest.json").read_text())["recovery_tasks"]:
        raise ValueError(f"Changed task count: {folder}")
    if len(config["candidates"]) * len(config["seeds"]) != expected:
        raise ValueError(f"Changed candidates: {folder}")
    preflight(tasks[0])
    for index, task in enumerate(tasks):
        for attempt in range(2):
            job = folder / "tasks" / f"{index:04d}" / f"attempt_{attempt}"
            output = job / "data"
            if job.exists():
                previous = json.loads((job / "config.json").read_text())
                if previous["instances"] != [task]:
                    raise ValueError(f"Changed task: {job}")
                if valid_task(output, expected, task["typed_config_json"]["primary_metric"]):
                    break
                continue
            job.mkdir(parents=True)
            (job / "config.json").write_text(
                json.dumps({**config, "instances": [task]}, indent=2) + "\n"
            )
            print(f"{folder}: {index + 1}/{len(tasks)} {task['instance_id']} attempt {attempt}", flush=True)
            with (job / "run.log").open("w") as log:
                result = subprocess.run(
                    [
                        sys.executable, "-u", "-m", "scripts.generate_classification_data",
                        "--config", str(job / "config.json"), "--out_dir", str(output),
                    ],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False,
                )
            if result.returncode == 0 and valid_task(
                output, expected, task["typed_config_json"]["primary_metric"]
            ):
                break
            print(f"Failed CORCA audit: {job} (exit {result.returncode})", flush=True)
        else:
            raise RuntimeError(f"No valid CORCA result after two attempts: {task['instance_id']}")
    print(f"Completed {len(tasks)} verified CORCA tasks in {folder}", flush=True)


def execute(path):
    lock = path / "corca.lock"
    with lock.open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for kind in ("burnup", "state"):
            for phase in ("pilot", "full"):
                print(f"Starting {kind}/{phase}", flush=True)
                run_phase(path / kind / phase)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "sync-state", "run"))
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    action = {"prepare": prepare, "sync-state": sync_state, "run": execute}[args.action]
    action(args.directory.resolve())
