"""Run missing budget-30 tasks in isolated, auditable directories."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

from scripts.audit_expansion_health import audit
from scripts.experiments.prepare_budget30_recovery import rows


ROOT = Path(__file__).resolve().parents[2]


def task_is_complete(output, expected_runs):
    if not output.is_dir():
        return False
    report = audit(output)
    if not report["passed"] or report["runs"] != expected_runs:
        return False
    if len((output / "dataset.jsonl").read_text().splitlines()) != 1:
        return False
    if len((output / "problem_instance.jsonl").read_text().splitlines()) != 1:
        return False
    if any(
        row["solver_status"] != "ok"
        or not math.isfinite(float(row["objective_raw"]))
        or abs(float(row["objective_raw"])) >= 1e9
        for row in rows(output / "iteration_event.jsonl")
    ):
        return False
    trajectories = list((output / "runs").rglob("trajectory.json"))
    return len(trajectories) == expected_runs and all(
        (path.parent / "result.json").is_file() for path in trajectories
    )


def preflight(task):
    from src.problem_config import ProblemConfig
    from src.simulator_interface import SimulatorFactory

    problem = ProblemConfig().get_problem_config(task["problem_type"])
    simulator = SimulatorFactory.create_simulator(problem["simulator_type"])
    params = {
        name: (float(bounds[0]) + float(bounds[1])) / 2
        for name, bounds in task["param_ranges"].items()
    }
    result = simulator.run_simulation(problem["template_name"], params)
    metric = task["typed_config_json"]["primary_metric"]
    if not result.get("success") or not math.isfinite(float(result.get(metric, float("nan")))):
        raise RuntimeError(f"Simulator preflight failed for {metric}: {result}")
    print(f"Simulator preflight passed: {metric}={result[metric]}", flush=True)


def run(recovery, retry_index=None):
    config = json.loads((recovery / "config.json").read_text())
    manifest = json.loads((recovery / "manifest.json").read_text())
    tasks = config["instances"]
    expected_runs = manifest["runs_per_task"]
    if len(tasks) != manifest["recovery_tasks"]:
        raise ValueError("Recovery task count does not match the manifest")
    if len({task["instance_id"] for task in tasks}) != len(tasks):
        raise ValueError("Duplicate recovery task IDs")
    if len(config["candidates"]) * len(config["seeds"]) != expected_runs:
        raise ValueError("Candidate/seed count changed")
    if not config["resume"] or config["budget"]["max_iterations"] != 30:
        raise ValueError("Recovery budget or mode changed")

    preflight(tasks[0])
    print(f"Recovery: {recovery}; tasks: {len(tasks)}", flush=True)
    for index, task in enumerate(tasks):
        attempts = 4 if index == retry_index else 3
        for attempt in range(attempts):
            job = recovery / "tasks" / f"{index:04d}" / f"attempt_{attempt}"
            job_config = job / "config.json"
            output = job / "data"
            if job.exists():
                previous = json.loads(job_config.read_text())
                if previous["instances"] != [task]:
                    raise ValueError(f"Task changed at {job}")
                if task_is_complete(output, expected_runs):
                    break
                continue

            job.mkdir(parents=True)
            job_config.write_text(
                json.dumps({**config, "instances": [task]}, ensure_ascii=False, indent=2) + "\n"
            )
            print(f"{index + 1}/{len(tasks)} {task['instance_id']} attempt {attempt}", flush=True)
            with (job / "run.log").open("w") as log:
                result = subprocess.run(
                    [
                        sys.executable, "-u", "-m", "scripts.generate_classification_data",
                        "--config", str(job_config), "--out_dir", str(output),
                    ],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False,
                )
            if result.returncode == 0 and task_is_complete(output, expected_runs):
                break
            print(f"Task did not pass audit: {job} (exit {result.returncode})", flush=True)
        else:
            raise RuntimeError(f"{attempts} attempts failed for {task['instance_id']}")

        if index == 1:
            print("Two-task preflight passed; continuing the batch", flush=True)
        if (index + 1) % 10 == 0 or index + 1 == len(tasks):
            print(f"Completed {index + 1}/{len(tasks)} recovery tasks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recovery", type=Path)
    parser.add_argument("--retry-index", type=int, help="允许指定的零基任务编号追加一次尝试")
    args = parser.parse_args()
    run(args.recovery, args.retry_index)
