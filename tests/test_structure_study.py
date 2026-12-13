import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from scripts.experiments.structure_study import audit_data, study


class StudyTest(unittest.TestCase):
    def test_early_stop_infeasible_and_motion(self):
        meta = dict(decision_dim=2, var_lower_bound_json=[0, 0], var_upper_bound_json=[1, 2])
        seq = [dict(x_json=[0, 0], feasible_flag=False, loss_value=-100, solver_status="ok"),
               dict(x_json=[0, 2], feasible_flag=True, loss_value=0, solver_status="ok")]
        t = study.trace(seq, meta, {})
        self.assertEqual((t["short"], t["loss_30"], t["best_at"]), (1, 0.5, 2))
        self.assertEqual((t["step_length"], t["axis_fraction"]), (1, 1))
        self.assertEqual(study.trace(seq[:1], meta, {})["loss_30"], 1)

    def test_no_test_label_in_rule(self):
        data = []
        for i in range(41):
            a = 0 if i < 20 else 1
            winner = study.POOL[a]
            loss = {k: 0.8 for k in study.POOL}
            loss[winner] = 0
            data.append(dict(family="a", objective=str(a), constrained="False", fold=0, loss=loss))
        data.append(dict(family="b", objective="0", constrained="False", fold=1,
                         loss={a: float(a != study.POOL[0]) for a in study.POOL}))
        scores = [r for r in study.evaluate(data) if r["family"] == "b"]
        self.assertEqual(len(scores), 2)
        self.assertTrue(all(r["gain"] == 1 for r in scores))
        data[-1]["loss"] = {a: float(a == study.POOL[0]) for a in study.POOL}
        self.assertTrue(all(r["gain"] == -1 for r in study.evaluate(data) if r["family"] == "b"))

    def test_audit_to_study(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            root = Path(d)
            u = root / "results/curated_datasets/universes/training"
            u.mkdir(parents=True)
            (u / "experiment_paths.txt").write_text("")
            (u / "summary.json").write_text("{}")
            (root / "training").mkdir()
            (root / "training/experiment_quality_exclusions.json").write_text("{}")
            p = root / "results/expansion_20261110_budget30/thmf_expand_v2"
            p.mkdir(parents=True)
            paths = {k: [] for k in audit_data.TABLES}
            for iid in ("one", "two"):
                paths["problem_instance"].append(dict(instance_id=iid, template_name="thmf",
                                                       objective_type="min"))
                for a in study.POOL:
                    lib, method = a.split(":")
                    for z in study.SEEDS:
                        rid = iid + a + str(z)
                        row = dict(run_id=rid, instance_id=iid, seed=z, backend_lib=lib, optimizer_name=method)
                        paths["optimizer_run"].append(dict(row, assigned_budget_eval=30,
                                                           assigned_budget_walltime=90))
                        paths["run_summary"].append(dict(row, num_evals=1))
                        paths["iteration_event"].append(dict(run_id=rid, eval_index=1, solver_status="ok",
                                                             loss_value=0.0, feasible_flag=False))
            paths["iteration_event"][-1]["eval_index"] = 2
            for k, rows in paths.items():
                (p / (k+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
            audit_data.main(["--extra-only", "--extra", str(p), "--out", str(root/"audit")], root)
            out = root / "study"
            study.study(root/"audit/audit.json", out, root)
            diag = audit_data.read(out/"diagnostics.json")
            self.assertEqual(diag["included"], {"thmf": 1})
            self.assertEqual(diag["expected"], diag["included"])
            with (out/"powell_vs_nm.csv").open() as f:
                self.assertEqual(next(csv.DictReader(f))["instances"], "2")
            self.assertEqual(diag["exclusions"]["pool9"]["incomplete"], 1)
            with self.assertRaises(FileExistsError):
                study.study(root/"audit/audit.json", out, root)
