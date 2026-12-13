"""Stage a second, gated extension toward 470 designs per smaller PDE family."""

import argparse
import json
import subprocess
from pathlib import Path

from scripts.generate_classification_data import (
    _heat_family_v1_generate_instances,
    _heat_time_family_v1_generate_instances,
    _iaea_family_v1_generate_instances,
)
from scripts.paper_experiments.queue_family_balance import (
    inverse,
    prior_designs,
    signature,
)
from scripts.paper_experiments.run_budget30_recovery import ROOT, run, task_is_complete


COUNTS = {"thmf": 106, "heat": 70, "inverse": 120, "iaea": 120}


def prepare(path: Path) -> None:
    cfg = json.loads((ROOT / "training/ex_heat_time_budget30_full.json").read_text())
    budget, seeds = cfg["budget"], cfg["seeds"]
    tasks = {
        "thmf": _heat_family_v1_generate_instances(
            {"heat_family_seed": 20261120, "heat_family_count": COUNTS["thmf"]},
            budget, seeds,
        ),
        "heat": _heat_time_family_v1_generate_instances(
            {"heat_time_family_seed": 20261119, "heat_time_family_count": 52 + COUNTS["heat"]},
            budget, seeds,
        )[52:],
        "inverse": inverse(136 + COUNTS["inverse"], cfg)[136:],
        "iaea": _iaea_family_v1_generate_instances(
            {"iaea_family_seed": 20261119, "iaea_family_count": 148 + COUNTS["iaea"]},
            budget, seeds,
        )[148:],
    }
    seen = prior_designs()
    planned_ids = set()
    for old_config in (ROOT / "results/balance_20261119").glob("*/*/config.json"):
        for task in json.loads(old_config.read_text())["instances"]:
            planned_ids.add(task["instance_id"])
            seen.add(signature(task["param_ranges"]))
    for name, group in tasks.items():
        if len(group) != COUNTS[name]:
            raise ValueError(f"{name}: unexpected design count")
        for task in group:
            iid = task["instance_id"]
            design = signature(task["param_ranges"])
            if iid in planned_ids or design in seen:
                raise ValueError(f"{name}: duplicate planned or existing design {iid}")
            planned_ids.add(iid)
            seen.add(design)

    path.mkdir()
    for name, group in tasks.items():
        for phase, subset in (("pilot", group[:2]), ("full", group[2:])):
            folder = path / name / phase
            folder.mkdir(parents=True)
            config = {key: cfg[key] for key in
                      ("budget", "seeds", "candidates", "resume", "stable_instance_ids")}
            config.update(auto=False, instances=subset)
            (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
            (folder / "manifest.json").write_text(
                json.dumps({"recovery_tasks": len(subset), "runs_per_task": 27}, indent=2) + "\n"
            )
    print(f"Prepared {sum(COUNTS.values())} designs in {path}")


def continue_after_pilot(path: Path, pilot_pid: int) -> None:
    # Wait for the existing pilot before auditing its two finished tasks.
    with open(f"/proc/{pilot_pid}/stat") as proc:
        if "python" not in proc.read():
            raise RuntimeError("Pilot process is not the expected Python worker")
    subprocess.run(
        ["tail", "--pid", str(pilot_pid), "-f", "-s", "1", "/dev/null"],
        check=True,
    )
    pilot = path / "pilot"
    for index in range(2):
        task = pilot / "tasks" / f"{index:04d}"
        if not any(task_is_complete(attempt / "data", 27) for attempt in task.glob("attempt_*")):
            raise RuntimeError(f"Pilot task did not pass audit: {task}")
    print("Both pilot tasks passed the full audit; starting the remaining designs", flush=True)
    run(path / "full")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "continue-after-pilot"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--pilot-pid", type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.directory.resolve())
    elif args.action == "run":
        run(args.directory.resolve())
    else:
        if args.pilot_pid is None:
            parser.error("--pilot-pid is required for continue-after-pilot")
        continue_after_pilot(args.directory.resolve(), args.pilot_pid)
