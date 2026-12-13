import contextlib
import csv
import hashlib
import io
import itertools
import json
import tarfile
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from statistics import mean

from scripts.experiments.structure_study import landscape as exp
from scripts.experiments.structure_study import study


def problem(i, fold):
    cfg = dict(family_version="v1", primary_metric="active_frac", targets={"active_frac_target": 1.0})
    m = dict(instance_id=str(i), template_name="ex_vi_obstacle", problem_type="test",
             variable_name_json=["x"], var_lower_bound_json=[0], var_upper_bound_json=[1],
             decision_dim=1, typed_config_json=cfg, objective_type="target_matching", num_constraints=0)
    return dict(iid=str(i), family=m["template_name"], box_id=str(i), box_known=True,
                bundle=Path("fixture"), fold=fold, task="match", objective=m["objective_type"], meta=m)


def sample(tpe, ng):
    r = problem(1, 0)
    scores = {a: [1.0] * 3 for a in study.POOL}
    scores.update({exp.TPE: tpe, exp.NG: ng})
    r["loss"] = {a: mean(vals) for a, vals in scores.items()}
    r["block"] = {(a, z): dict(loss_30=v, no_feasible=False)
                  for a, vals in scores.items() for z, v in enumerate(vals)}
    return r


class LandscapeTest(unittest.TestCase):
    def test_per_seed_and_held_out_are_different(self):
        row = exp.instance_stats(sample([0, 0, 0.9], [0.4] * 3))
        self.assertEqual(row["winner"], exp.TPE)
        self.assertFalse(row["stable_winner"])
        self.assertAlmostEqual(row["oracle_gain"], 0.1)
        self.assertAlmostEqual(row["held_seed_gain"], -0.5/3)
        self.assertEqual(row["prefix_eligible"], 0)
        self.assertIsNone(row["distinct_" + exp.TPE])

    def test_ties_and_missing_points(self):
        row = exp.instance_stats(sample([0.4] * 3, [0.4] * 3))
        self.assertEqual(row["winner"], "tie")
        self.assertEqual(row["held_seed_gain"], 0)
        self.assertEqual(row["prefix_equal"], 0)
        issues = Counter()
        self.assertEqual(exp.physical_points(None, problem(0, 0), {}, issues), [])
        self.assertEqual(issues["missing_or_wrong_length"], 1)

    def test_family_weighting_and_delete_box(self):
        a = exp.instance_stats(sample([0.1]*3, [0.3]*3))
        b = dict(a, gain_tpe=0, box="b")
        c = dict(a, family="second", gain_tpe=-0.4)
        groups = list(exp.summarize([a, b, c]))
        self.assertAlmostEqual(groups[0]["gain_tpe"], -0.15)
        self.assertEqual(groups[1]["min_delete_box_gain"], 0)
        self.assertAlmostEqual(groups[1]["max_delete_box_gain"], 0.2)

    def test_equal_sample_size(self):
        values = [3, 8, 2, 6, 5, 4, 7, 2]
        self.assertAlmostEqual(exp.expected_best(values), mean(min(x) for x in itertools.combinations(values, 5)))

    def test_holdout_and_fallback(self):
        test, near, far = problem(1, 0), problem(2, 1), problem(3, 1)
        near["points"] = [((0.4+i/100,), "active_frac", 0) for i in range(5)]
        far["points"] = [((i/100,), "active_frac", 1) for i in range(5)]
        test["points"] = far["points"]
        for excluded in (test, dict(far, box_id="1"), dict(far, fold=0)):
            self.assertFalse(exp.response_features(test, [near, excluded])["supported"])
        features = exp.response_features(test, [near, far, test])
        self.assertTrue(features["switch"])
        self.assertEqual(features["reach"], 1)
        self.assertEqual(features["near"], 5)
        far["meta"]["typed_config_json"]["family_version"] = "other"
        self.assertFalse(exp.response_features(test, [near, far])["switch"])

    def test_policy_and_baselines_ignore_held_out_scores(self):
        test = sample([0.1]*3, [0.5]*3)
        near = sample([0.6]*3, [0.4]*3)
        far = sample([0.6]*3, [0.4]*3)
        near.update(problem(2, 1))
        far.update(problem(3, 1))
        near["points"] = [((0.4+i/100,), "active_frac", 0) for i in range(5)]
        far["points"] = [((i/100,), "active_frac", 1) for i in range(5)]
        test["points"] = []
        rows = [test, near, far]
        a = next(exp.evaluate_response(rows))
        test["loss"][exp.TPE] = 0.9
        b = next(exp.evaluate_response(rows))
        for result in (a, b):
            self.assertTrue(result["switch"])
            self.assertEqual(result["fixed"], exp.NG)
            self.assertEqual(result["task"], exp.NG)
        self.assertAlmostEqual(a["vs_fixed"], 0.4)
        self.assertAlmostEqual(b["vs_task"], -0.4)

    def test_named_inputs_match_event_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trajectory.json"
            step = dict(solver_status="ok", params={"x": 0.5}, result={"success": True, "active_frac": 0.1})
            path.write_text(json.dumps([step]))
            digest = hashlib.sha256(repr([(0.5,)]).encode()).hexdigest()
            cell = dict(evals=1, input_hash=digest)
            issues = Counter()
            self.assertEqual(len(exp.physical_points(path, problem(1, 0), cell, issues)), 1)
            cell["input_hash"] = "different"
            self.assertEqual(exp.physical_points(path, problem(1, 0), cell, issues), [])
            self.assertEqual(issues["input_mismatch"], 1)

    def test_archive_and_missing_support(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            root = Path(temp)
            bundle = Path("results/expansion_20261110_budget30/sample")
            folder = root / bundle
            folder.mkdir(parents=True)
            (root/"training").mkdir()
            (root/"training/experiment_quality_exclusions.json").write_text("{}")
            p = problem(1, 0)
            config = dict(budget=30, seeds=study.SEEDS, pool=study.POOL,
                          bundles=[dict(group="supplement", path=str(bundle))],
                          distinct_instances=dict(supplement={p["family"]: dict(pool9_linked=1)}))
            report = root / "audit.json"
            report.write_text(json.dumps(config))
            tables = dict(problem_instance=[p["meta"]], optimizer_run=[], run_summary=[], iteration_event=[],
                          dataset=[dict(instance_id="1", objective_expression="x")], runs=[])
            for a in study.POOL:
                for z in study.SEEDS:
                    lib, method = a.split(":")
                    rid = a + str(z)
                    row = dict(run_id=rid, instance_id="1", seed=z, backend_lib=lib, optimizer_name=method)
                    tables["optimizer_run"].append(dict(row, assigned_budget_eval=30, assigned_budget_walltime=90))
                    tables["run_summary"].append(dict(row, num_evals=20))
                    tables["runs"].append(dict(row, execution_time=2))
                    for i in range(20):
                        tables["iteration_event"].append(dict(run_id=rid, eval_index=i+1, x_json=[i/20],
                            solver_status="ok", feasible_flag=True, loss_value=0 if a == exp.TPE else 1))
            for key, vals in tables.items():
                (folder/(key+".jsonl")).write_text("".join(json.dumps(v)+"\n" for v in vals))
            out = root/"e34"
            exp.main(report, out, root)
            with tarfile.open(root/"e34.tar.gz") as tar:
                self.assertIn("e34/reach.csv", tar.getnames())
            with (out/"runs.csv").open() as f:
                records = list(csv.DictReader(f))
                self.assertEqual(len(records), 27)
                self.assertEqual(records[0]["execution_time"], "2")
                self.assertEqual(records[0]["raw_best"], "1")
            with (out/"instances.csv").open() as f:
                row = next(csv.DictReader(f))
                self.assertEqual(row["stable_winner"], exp.TPE)
                self.assertEqual(row["prefix_equal"], "3")
            with (out/"reach.csv").open() as f:
                self.assertEqual(next(csv.DictReader(f))["supported"], "False")
            with self.assertRaises(FileExistsError):
                exp.main(report, out, root)
