"""Read-only validation of one raw experiment bundle before curated export."""

import argparse
import json
from collections import Counter
from pathlib import Path


def _rows(paths):
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def audit(bundle):
    bundle = Path(bundle)
    shards = sorted(path for path in bundle.glob("shard_*") if path.is_dir())
    sources = shards if shards else [bundle]
    missing = [
        str(source / name)
        for source in sources
        for name in ("optimizer_run.jsonl", "run_summary.jsonl", "iteration_event.jsonl", "stats.json")
        if not (source / name).is_file()
    ]
    run_paths = [source / "optimizer_run.jsonl" for source in sources if (source / "optimizer_run.jsonl").is_file()]
    event_paths = [source / "iteration_event.jsonl" for source in sources if (source / "iteration_event.jsonl").is_file()]
    summary_paths = [source / "run_summary.jsonl" for source in sources if (source / "run_summary.jsonl").is_file()]

    runs = list(_rows(run_paths))
    summaries = list(_rows(summary_paths))
    summary_ids = [row["run_id"] for row in summaries]
    events = Counter()
    eval_counts = Counter()
    ok_runs = set()
    for row in _rows(event_paths):
        events[row.get("solver_status") or "unknown"] += 1
        eval_counts[row["run_id"]] += 1
        if row.get("solver_status") == "ok":
            ok_runs.add(row["run_id"])
    run_ids = [row["run_id"] for row in runs]
    over_budget_runs = sum(
        eval_counts[row["run_id"]] > int(row["assigned_budget_eval"])
        for row in runs
        if row.get("assigned_budget_eval") is not None
    )
    mismatched_eval_counts = sum(
        int(row["num_evals"]) != eval_counts[row["run_id"]]
        for row in summaries
        if row.get("num_evals") is not None
    )
    runs_without_ok = sum(run_id not in ok_runs for run_id in run_ids)
    false_success = sum(
        row.get("run_status") == "success" and row["run_id"] not in ok_runs
        for row in runs
    )
    report = {
        "bundle": str(bundle),
        "shards": len(sources),
        "runs": len(runs),
        "run_summaries": len(summary_ids),
        "solver_events": dict(events),
        "runs_without_ok": runs_without_ok,
        "ok_run_fraction": (len(runs) - runs_without_ok) / len(runs) if runs else 0.0,
        "false_success": false_success,
        "over_budget_runs": over_budget_runs,
        "mismatched_eval_counts": mismatched_eval_counts,
        "missing_files": missing,
        "duplicate_runs": len(run_ids) - len(set(run_ids)),
        "unmatched_summaries": len(set(run_ids) ^ set(summary_ids)),
    }
    report["passed"] = bool(
        runs and events.get("ok", 0) > 0 and not runs_without_ok and not false_success
        and not missing and not report["duplicate_runs"]
        and not report["unmatched_summaries"]
        and not over_budget_runs and not mismatched_eval_counts
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    report = audit(args.bundle)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
