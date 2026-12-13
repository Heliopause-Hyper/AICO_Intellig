"""Queue audited CORCA extensions to roughly 120 designs per subfamily."""

import argparse
import fcntl
import json
from pathlib import Path

from scripts.paper_experiments.queue_corca_balance import CONFIG, generate, run_phase
from scripts.paper_experiments.queue_family_balance import prior_designs, signature
from scripts.paper_experiments.run_budget30_recovery import ROOT


ADDITIONAL = {"state": 53, "burnup": 65, "xenon": 120}
FIRST_BATCH = 20
PREVIOUS = ROOT / "results/corca_balance_20261119"


def prepare(path: Path) -> None:
    groups = {
        "state": generate("state", FIRST_BATCH + ADDITIONAL["state"])[FIRST_BATCH:],
        "burnup": generate("burnup", FIRST_BATCH + ADDITIONAL["burnup"])[FIRST_BATCH:],
        "xenon": generate("xenon", ADDITIONAL["xenon"]),
    }
    seen = prior_designs()
    identifiers = set()
    for config_path in PREVIOUS.glob("*/*/config.json"):
        for task in json.loads(config_path.read_text())["instances"]:
            seen.add(signature(task["param_ranges"]))
            identifiers.add(task["instance_id"])
    for kind, tasks in groups.items():
        if len(tasks) != ADDITIONAL[kind]:
            raise ValueError(f"{kind}: unexpected number of designs")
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
    print(f"Prepared {sum(ADDITIONAL.values())} further designs in {path}", flush=True)


def sync_xenon(path: Path) -> None:
    tasks = generate("xenon", ADDITIONAL["xenon"])
    for phase, subset in (("pilot", tasks[:1]), ("full", tasks[1:])):
        folder = path / "xenon" / phase
        if (folder / "tasks").exists():
            raise RuntimeError(f"Xenon tasks already started: {folder}")
        config_path = folder / "config.json"
        config = json.loads(config_path.read_text())
        config["instances"] = subset
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        (folder / "manifest.json").write_text(
            json.dumps({"recovery_tasks": len(subset), "runs_per_task": 2}, indent=2) + "\n"
        )
    print(f"Synced {len(tasks)} unstarted xenon designs", flush=True)


def execute(path: Path) -> None:
    with (PREVIOUS / "corca.lock").open("r+") as lock:
        print("Waiting for the active CORCA batch to release shared simulator files", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        print("Acquired CORCA simulator lock", flush=True)
        for kind in ("xenon", "burnup", "state"):
            for phase in ("pilot", "full"):
                print(f"Starting {kind}/{phase}", flush=True)
                run_phase(path / kind / phase)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "sync-xenon", "run"))
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    action = {"prepare": prepare, "sync-xenon": sync_xenon, "run": execute}[args.action]
    action(args.directory.resolve())
