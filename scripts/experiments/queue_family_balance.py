"""Prepare and run serial, per-family gated budget-30 extensions."""

import argparse
import itertools
import json
import os
import random
from pathlib import Path

from scripts.generate_classification_data import (
    _heat_time_family_v1_generate_instances,
    _iaea_family_v1_generate_instances,
    _make_stable_instance_id_v2,
)
from scripts.paper_experiments.run_budget30_recovery import run, ROOT


def signature(ranges):
    return tuple(sorted((k, tuple(v)) for k, v in ranges.items()))


def prior_designs():
    found = set()
    for parent, dirs, files in os.walk(ROOT / "results"):
        dirs[:] = [d for d in dirs if d not in ("runs", "curated_datasets")]
        if "problem_instance.jsonl" not in files:
            continue
        with (Path(parent) / "problem_instance.jsonl").open() as src:
            for line in src:
                try:
                    row = json.loads(line)
                    found.add(signature(dict(zip(row["variable_name_json"],
                                                 zip(row["var_lower_bound_json"], row["var_upper_bound_json"])))))
                except (KeyError, ValueError, TypeError):
                    continue
    return found


def inverse(n, cfg):
    rng = random.Random(20261119)
    combinations = [c for d in (1, 2, 3) for c in itertools.combinations(("z0", "z1", "z2"), d)]
    out = []
    for i in range(n):
        names = list(combinations[i % len(combinations)])
        bounds = {k: [round(rng.uniform(.1, 1.0), 6), round(rng.uniform(3.1, 5), 6)] for k in names}
        typed = dict(physics_domain="diffusion", task_type="calibration", objective_type="min",
                     template_name="ex_optimcontrol_inverse", primary_metric="J")
        task = dict(problem_type="ex_optimcontrol_inverse", opt_params=names, param_ranges=bounds,
                    objective_expression="result.get('J', 1e10)", typed_config_json=typed)
        iid = _make_stable_instance_id_v2({**task, "budget": cfg["budget"], "seeds": cfg["seeds"]})
        task["instance_id"] = typed["instance_id"] = iid
        out.append(task)
    return out


def prepare(path):
    cfg = json.loads((ROOT / "training/ex_heat_time_budget30_full.json").read_text())
    tasks = {
        "inverse": inverse(136, cfg),
        "iaea": _iaea_family_v1_generate_instances(dict(iaea_family_seed=20261119, iaea_family_count=148),
                                                     cfg["budget"], cfg["seeds"]),
        "heat": _heat_time_family_v1_generate_instances(dict(heat_time_family_seed=20261119, heat_time_family_count=52),
                                                         cfg["budget"], cfg["seeds"]),
    }
    seen = prior_designs()
    for group in tasks.values():
        for task in group:
            key = signature(task["param_ranges"])
            if key in seen:
                raise RuntimeError(f"Duplicate design {task['instance_id']}")
            seen.add(key)
    path.mkdir()
    for name, group in tasks.items():
        for phase, subset in (("pilot", group[:2]), ("full", group[2:])):
            folder = path / name / phase
            folder.mkdir(parents=True)
            config = {k:cfg[k] for k in ("budget","seeds","candidates","resume","stable_instance_ids")}
            config.update(auto=False, instances=subset)
            (folder / "config.json").write_text(json.dumps(config, indent=2))
            (folder / "manifest.json").write_text(json.dumps(dict(recovery_tasks=len(subset), runs_per_task=27)))


def execute(path):
    for phase in ("pilot", "full"):
        for name in ("inverse", "iaea", "heat"):
            run(path / name / phase)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["prepare", "run"])
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    (prepare if args.action == "prepare" else execute)(args.directory.resolve())
