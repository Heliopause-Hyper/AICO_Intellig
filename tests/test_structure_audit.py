import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from scripts.experiments.structure_study import audit_data as audit


class StructureAuditTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "results/batch"
        self.universe = self.root / "results/curated_datasets/universes/training"
        self.universe.mkdir(parents=True)
        (self.universe / "experiment_paths.txt").write_text("results/batch\n")
        (self.universe / "summary.json").write_text('{"generated_at":"fixture"}')
        (self.root / "training").mkdir()
        self.exclusions = self.root / "training/experiment_quality_exclusions.json"
        self.exclusions.write_text("{}")
        self.out = self.root / "reports"

    def fixture(self, folder, pool=audit.PAIR, seeds=(0, 1, 2), full=False):
        folder.mkdir(parents=True)
        tables = {k: [] for k in audit.TABLES}
        tables["problem_instance"].append(dict(
            instance_id="one", template_name="thmf", problem_type="heat",
            variable_name_json=["k1"], decision_dim=1,
            typed_config_json={"primary_metric": "meantemp", "task_name": "match"}))
        for algo in pool:
            lib, method = algo.split(":")
            for seed in seeds:
                rid = f"{lib}_{method}_{seed}"
                common = dict(run_id=rid, instance_id="one", seed=seed, backend_lib=lib,
                              optimizer_name=method)
                tables["optimizer_run"].append(dict(common, assigned_budget_eval=2,
                                                    assigned_budget_walltime=90))
                tables["run_summary"].append(dict(common, num_evals=2, method=method))
                steps = []
                for t in (1, 2):
                    params = dict.fromkeys(audit.THMF, 0.5) if full else {}
                    params["k1"] = t / 10
                    tables["iteration_event"].append(dict(run_id=rid, eval_index=t, solver_status="ok",
                                                          loss_value=1, feasible_flag=False))
                    steps.append(dict(params=params, result={"meantemp": t}, solver_status="ok"))
                path = folder / "runs/heat" / f"{lib}_{method}" / rid
                path.mkdir(parents=True)
                (path / "trajectory.json").write_text(json.dumps(steps))
        for name, data in tables.items():
            self.write(folder, name, data)
        return tables

    def write(self, folder, table, records):
        (folder / (table + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in records))

    def execute(self, *args, code=0):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = audit.main(["--out", str(self.out), "--budget", "2", *args], self.root)
        self.assertEqual(rc, code)
        self.assertTrue((self.out / "summary.md").read_text())
        return audit.read(self.out / "audit.json")

    def test_complete_block_and_read_only(self):
        self.fixture(self.base, audit.POOL, full=True)
        before = {p: p.stat().st_mtime_ns for p in self.base.rglob("*")}
        result = self.execute()
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in self.base.rglob("*")})
        self.assertEqual(result["distinct_instances"]["training"]["thmf"]["pool9_exact_io"], 1)
        f = result["bundles"][0]["families"]["thmf"]
        self.assertEqual(f["tasks"]["match"]["pair_exact"], 1)
        self.assertEqual(f["counts"]["infeasible_evaluations"], 54)
        self.assertEqual(f["io"]["six_inputs_and_meantemp"], 54)
        self.assertEqual(f["io"]["distinct_six_input_points"], 2)
        self.assertEqual(f["io"]["identical_input_sequences:SciPy:Powell"], 1)
        with self.assertRaises(SystemExit):
            self.execute()

    def test_manifest_selects_shard_not_merged_copy(self):
        self.fixture(self.base)
        self.fixture(self.base / "shard_00")
        p = self.root / "results/manifests/results__batch.json"
        p.parent.mkdir()
        p.write_text(json.dumps({"canonical_paths": {
            t+".jsonl": ["results/batch/shard_00/"+t+".jsonl"] for t in audit.TABLES}}))
        f = self.execute()["bundles"][0]["families"]["thmf"]
        self.assertEqual(f["counts"]["runs"], 6)
        self.assertEqual(f["io"]["named_inputs_and_meantemp"], 12)
        self.assertNotIn("six_inputs_and_meantemp", f["io"])

    def test_wrong_indices_duplicate_cells_overrun_and_bad_rows(self):
        data = self.fixture(self.base)
        events = data["iteration_event"]
        events[1]["eval_index"] = 1
        events.append(dict(events[-1], eval_index=3))
        self.write(self.base, "iteration_event", events)
        with (self.base / "iteration_event.jsonl").open("a") as out:
            out.write("{\n")
        for table in ("optimizer_run", "run_summary"):
            self.write(self.base, table, data[table] + [dict(data[table][1], run_id="duplicate")])
        b = self.execute()["bundles"][0]
        self.assertEqual(b["issues"]["bad_row:iteration_event.jsonl"], 1)
        c = b["families"]["thmf"]["counts"]
        self.assertEqual(c["duplicate_protocol_cells"], 1)
        self.assertEqual(c["over_budget"], 1)
        self.assertEqual(c["broken_event_sequence_or_count"], 3)
        self.assertNotIn("pair_linked", c)

    def test_do_not_pool_across_batches_or_walltime_limits(self):
        self.fixture(self.base, seeds=(0, 1))
        extra = self.root / "results/new"
        data = self.fixture(extra)
        data["problem_instance"][0]["typed_config_json"]["targets"] = {"meantemp_target": 0.4}
        self.write(extra, "problem_instance", data["problem_instance"])
        data["optimizer_run"][0]["assigned_budget_walltime"] = 60
        self.write(extra, "optimizer_run", data["optimizer_run"])
        report = self.execute("--extra", "results/new")
        self.assertEqual(report["overlap"]["thmf"], 1)
        self.assertEqual(report["conflicting_task_ids"]["thmf"], 1)
        for group in report["distinct_instances"].values():
            self.assertEqual(group["thmf"], {"with_runs": 1})

    def test_early_stop_and_missing_trajectory(self):
        data = self.fixture(self.base)
        self.write(self.base, "iteration_event", data["iteration_event"][:-1])
        data["run_summary"][-1]["num_evals"] = 1
        self.write(self.base, "run_summary", data["run_summary"])
        next(self.base.glob("runs/*/*/*/trajectory.json")).rename(self.base / "hidden.json")
        f = self.execute()["bundles"][0]["families"]["thmf"]
        self.assertEqual(f["counts"]["pair_linked"], 1)
        self.assertNotIn("pair_exact", f["counts"])
        self.assertEqual(f["io"]["missing_trajectory"], 1)

    def test_missing_required_metric_keeps_budget_coverage(self):
        self.fixture(self.base)
        path = next(self.base.glob("runs/*/*/*/trajectory.json"))
        steps = audit.read(path)
        steps[0]["result"] = {"maxtemp": 1.0}
        path.write_text(json.dumps(steps))
        f = self.execute("--family", "thmf")["bundles"][0]["families"]["thmf"]
        self.assertEqual(f["counts"]["pair_exact"], 1)
        self.assertNotIn("pair_exact_io", f["counts"])
        self.assertEqual(f["io"]["missing_primary_metric"], 1)

    def test_supplement_only_and_shards(self):
        base = self.root / "results/new"
        self.fixture(base / "shard_00", seeds=(0, 1))
        self.fixture(base / "shard_01", seeds=(2,))
        report = self.execute("--extra-only", "--extra", "results/new")
        self.assertEqual(len(report["bundles"]), 1)
        self.assertEqual(report["distinct_instances"]["supplement"]["thmf"]["pair_exact_io"], 1)

    def test_sqlite_fallback(self):
        self.fixture(self.base)
        original = next(self.base.glob("runs/*/*/*/trajectory.json"))
        moved = self.base / "legacy.json"
        original.rename(moved)
        con = sqlite3.connect(str(self.base / "optimization_history.db"))
        con.execute("CREATE TABLE optimization_records (run_id TEXT, trajectory_path TEXT)")
        con.execute("INSERT INTO optimization_records VALUES (?,?)",
                    (original.parent.name, "results/batch/legacy.json"))
        con.commit()
        con.close()
        result = self.execute()
        self.assertEqual(result["distinct_instances"]["training"]["thmf"]["pair_exact_io"], 1)

    def test_no_data_or_excluded(self):
        self.exclusions.write_text('{"results/batch":"known bad"}')
        r = self.execute("--extra", "results/absent", code=1)
        self.assertEqual(r["index"]["excluded"]["results/batch"], "known bad")
        self.assertEqual(r["bundles"][0]["status"], "no_runs")
