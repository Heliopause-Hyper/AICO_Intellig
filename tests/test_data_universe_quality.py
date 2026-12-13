import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_expansion_health import audit
from scripts.build_data_universes import build_assignments, read_json, QUALITY_EXCLUSIONS_PATH


class TestDataUniverseQuality(unittest.TestCase):
    def test_bad_pde_batch_stays_in_full_archive_only(self):
        excluded = read_json(QUALITY_EXCLUSIONS_PATH)
        path = "results/expansion_20260918/ex_vi_obstacle_v2_balance"
        row = {"path": path, "run_summary_lines": "9720", "runs_lines": "9720"}
        assignment = build_assignments([row], set(), excluded)[0]
        self.assertEqual(assignment["paper_include"], 0)
        self.assertEqual(assignment["training_include"], 0)
        self.assertEqual(assignment["full_archive_include"], 1)
        self.assertIn("missing getARGV.idp", assignment["paper_reason"])

    def test_unlisted_batch_is_not_excluded_by_quality_manifest(self):
        row = {
            "path": "results/example_clean_v1",
            "run_summary_lines": "27",
            "runs_lines": "27",
        }
        assignment = build_assignments([row], set(), read_json(QUALITY_EXCLUSIONS_PATH))[0]
        self.assertEqual(assignment["paper_include"], 1)
        self.assertEqual(assignment["training_include"], 1)

    def test_audit_rejects_optimizer_success_without_solver_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "optimizer_run.jsonl").write_text(
                json.dumps({"run_id": "r1", "run_status": "success"}) + "\n"
            )
            (directory / "run_summary.jsonl").write_text(
                json.dumps({"run_id": "r1", "best_objective": 1e10}) + "\n"
            )
            (directory / "iteration_event.jsonl").write_text(
                json.dumps({"run_id": "r1", "solver_status": "crash"}) + "\n"
            )
            (directory / "stats.json").write_text('{"total": 1}')
            result = audit(directory)
            self.assertFalse(result["passed"])
            self.assertEqual(result["false_success"], 1)
            self.assertEqual(result["runs_without_ok"], 1)

    def test_audit_rejects_solver_calls_over_assigned_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "optimizer_run.jsonl").write_text(
                json.dumps({"run_id": "r1", "run_status": "success", "assigned_budget_eval": 2}) + "\n"
            )
            (directory / "run_summary.jsonl").write_text(
                json.dumps({"run_id": "r1", "num_evals": 3, "best_objective": 1.0}) + "\n"
            )
            (directory / "iteration_event.jsonl").write_text(
                "".join(json.dumps({"run_id": "r1", "solver_status": "ok"}) + "\n" for _ in range(3))
            )
            (directory / "stats.json").write_text('{"total": 1}')
            result = audit(directory)
            self.assertFalse(result["passed"])
            self.assertEqual(result["over_budget_runs"], 1)


if __name__ == "__main__":
    unittest.main()
