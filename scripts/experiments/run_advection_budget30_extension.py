"""Run a new PDE-family smoke test, then the full batch only after audit."""

import json
import subprocess
import sys
from pathlib import Path

from scripts.audit_expansion_health import audit
from scripts.generate_classification_data import _advection2d_family_v1_generate_instances


ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "results/advection_budget30_smoke_20261112"
FULL = ROOT / "results/advection_budget30_full_20261112"


def run(config, output):
    subprocess.run(
        [
            sys.executable, "-u", "-m", "scripts.generate_classification_data",
            "--config", f"training/ex_advection_budget30_{config}_20261112.json",
            "--out_dir", str(output),
        ],
        cwd=ROOT,
        check=True,
    )


def main():
    smoke_config = json.loads(
        (ROOT / "training/ex_advection_budget30_smoke_20261112.json").read_text()
    )
    full_config = json.loads(
        (ROOT / "training/ex_advection_budget30_full_20261112.json").read_text()
    )
    assert {key: value for key, value in smoke_config.items() if key not in ("advection_family_count", "resume")} == {
        key: value for key, value in full_config.items() if key not in ("advection_family_count", "resume")
    }
    assert smoke_config["advection_family_count"] == 2
    assert full_config["advection_family_count"] == 120
    assert len(full_config["candidates"]) == 9 and len(full_config["seeds"]) == 3
    assert full_config["budget"]["max_iterations"] == 30
    tasks = _advection2d_family_v1_generate_instances(
        full_config, full_config["budget"], full_config["seeds"]
    )
    assert len(tasks) == len({task["instance_id"] for task in tasks}) == 120
    if SMOKE.exists() or FULL.exists():
        raise FileExistsError("Refusing to overwrite a previous advection batch.")
    print("Starting 2-task smoke batch", flush=True)
    run("smoke", SMOKE)
    report = audit(SMOKE)
    print(f"Smoke audit: {json.dumps(report, ensure_ascii=False)}", flush=True)
    if not (report["passed"] and report["runs"] == report["run_summaries"] == 54):
        raise RuntimeError("Smoke failed; full batch was not started.")
    print("Starting 120-task full batch; expected 3,240 runs", flush=True)
    run("full", FULL)
    report = audit(FULL)
    (FULL / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"Full audit: {json.dumps(report, ensure_ascii=False)}", flush=True)
    if not (report["passed"] and report["runs"] == report["run_summaries"] == 3240):
        raise RuntimeError("Full batch incomplete or unhealthy.")


if __name__ == "__main__":
    main()
