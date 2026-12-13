"""Compare cached and uncached runs for one existing FreeFEM design."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from scripts.paper_experiments.run_budget30_recovery import ROOT, task_is_complete


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def traces(folder):
    runs = rows(folder / "optimizer_run.jsonl")
    events = rows(folder / "iteration_event.jsonl")
    summaries = {row["run_id"]: row for row in rows(folder / "run_summary.jsonl")}
    by_seed = {}
    for run in runs:
        run_id = run["run_id"]
        trajectory_path, = (folder / "runs").rglob(f"{run_id}/trajectory.json")
        trajectory = json.loads(trajectory_path.read_text())
        run_events = [event for event in events if event["run_id"] == run_id]
        assert len(trajectory) == len(run_events) == summaries[run_id]["num_evals"]
        assert all(
            (event["x_json"], event["objective_raw"], event["solver_status"])
            == (point["x_list"], point["objective_raw"], point["solver_status"])
            for event, point in zip(run_events, trajectory)
        )
        by_seed[run["seed"]] = trajectory, summaries[run_id]
    assert set(by_seed) == {0, 1}
    return by_seed


def probe(source, output, evaluations):
    if output.exists():
        raise FileExistsError(f"Probe output already exists: {output}")
    source_config = json.loads(source.read_text())
    instance = source_config["instances"][0]
    instance = {**instance, "typed_config_json": dict(instance.get("typed_config_json") or {})}
    instance["typed_config_json"]["budget_eval"] = evaluations
    instance["typed_config_json"]["budget_walltime_sec"] = 300.0
    config = {
        "auto": False,
        "resume": False,
        "stable_instance_ids": True,
        "budget": {"max_iterations": evaluations, "time_limit_s": 300.0},
        "seeds": [0, 1],
        "candidates": [{"optimizer": "SciPy", "method": "Powell"}],
        "instances": [instance],
    }
    output.mkdir(parents=True)
    elapsed = {}
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    env.pop("LD_LIBRARY_PATH", None)
    for mode, enabled in (("off", False), ("on", True)):
        config_path = output / f"{mode}.json"
        config_path.write_text(json.dumps({**config, "enable_exact_eval_cache": enabled}, indent=2) + "\n")
        start = time.monotonic()
        with (output / f"{mode}.log").open("w") as log:
            completed = subprocess.run(
                [sys.executable, "-u", "-m", "scripts.generate_classification_data",
                 "--config", str(config_path), "--out_dir", str(output / mode)],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False,
            )
        elapsed[mode] = time.monotonic() - start
        if completed.returncode or not task_is_complete(output / mode, 2):
            raise RuntimeError(f"{mode} run failed audit (exit {completed.returncode})")
        print(f"{mode}: {elapsed[mode]:.1f} seconds; audit passed", flush=True)

    plain, cached = traces(output / "off"), traces(output / "on")
    compared_fields = ("params", "x_list", "objective_raw", "loss_value",
                       "score_value", "constraint_violation_total", "feasible_flag",
                       "solver_status", "result")
    for seed in (0, 1):
        old, new = plain[seed][0], cached[seed][0]
        assert len(old) == len(new)
        for before, after in zip(old, new):
            assert all(before[field] == after[field] for field in compared_fields), (seed, before, after)
    hits = sum(cached[seed][1]["num_cache_hits"] for seed in (0, 1))
    calls = sum(cached[seed][1]["num_freefem_calls"] for seed in (0, 1))
    events = sum(len(plain[seed][0]) for seed in (0, 1))
    assert hits + calls == events
    report = {
        "source": str(source),
        "evaluations_per_seed": evaluations,
        "events_per_mode": events,
        "cache_hits": hits,
        "physical_calls_cached": calls,
        "physical_calls_uncached": events,
        "elapsed_seconds": elapsed,
        "full_outputs_and_trajectories_equal": True,
        "both_audits_passed": True,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--evaluations", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.evaluations < 1:
        parser.error("evaluations must be positive")
    probe(arguments.source_config.resolve(), arguments.output.resolve(), arguments.evaluations)
