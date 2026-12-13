import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.generate_classification_data import _mean_best_for_label, _run_one
from src.algorithm_library import AlgorithmLibrary
from src.simulator_interface import FreeFEMSimulator


class TestFreeFEMExpansion(unittest.TestCase):
    def test_de_does_not_exceed_shared_evaluation_budget(self):
        class Simulator:
            def run_simulation(self, template_name, params):
                return {"success": True, "value": float(params["gmax"])}

        optimizer = AlgorithmLibrary()
        optimizer.max_iterations = 5
        result = _run_one(
            Simulator(), optimizer, "ex_vi_obstacle", "ex_vi_obstacle",
            {"gmax": (0.0, 1.0)}, ["gmax"], "SciPy", "DE",
            "result.get('value', 1e10)", 0,
        )
        self.assertEqual(len(result["iteration_history"]), 5)
        self.assertTrue(result["budget_reached"])
        self.assertTrue(all(ev["solver_status"] == "ok" for ev in result["iteration_history"]))

    def test_label_uses_valid_trajectory_even_without_optimizer_convergence(self):
        runs = [
            {"success": False, "solver_valid": True, "best_value": 5.0},
            {"success": True, "solver_valid": True, "best_value": 3.0},
        ]
        self.assertEqual(_mean_best_for_label(runs), 4.0)
        runs[1]["solver_valid"] = False
        self.assertEqual(_mean_best_for_label(runs), float("inf"))

    def test_include_path_comes_from_executable_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp)
            executable = prefix / "bin" / "FreeFem++"
            include = prefix / "lib" / "ff++" / "4.15" / "idp"
            executable.parent.mkdir()
            executable.touch()
            include.mkdir(parents=True)
            (include / "getARGV.idp").touch()
            with patch.dict(os.environ, {"FF_INCLUDEPATH": "/existing"}, clear=True):
                env = FreeFEMSimulator(str(executable))._runtime_env()
            self.assertEqual(env["FF_INCLUDEPATH"].split(os.pathsep), ["/existing", str(include)])

    def test_optimizer_success_cannot_mask_all_solver_failures(self):
        class FailedSimulator:
            def run_simulation(self, template_name, params):
                return {"success": False, "error": "missing getARGV.idp"}

        class Optimizer:
            random_seed = 0

            def calculate_objective(self, result, config, problem_type):
                return 1e10

            def run_scipy(self, objective, param_ranges, method):
                objective([0.5])
                return {"success": True, "best_value": 1e10}

        result = _run_one(
            FailedSimulator(), Optimizer(), "ex_vi_obstacle", "ex_vi_obstacle",
            {"gmax": (0.0, 1.0)}, ["gmax"], "SciPy", "Nelder-Mead",
            "result.get('err', 1e10)", 0,
        )
        self.assertFalse(result["success"])
        self.assertIsNone(result["best_value"])
        self.assertEqual(result["iteration_history"][0]["solver_status"], "crash")


if __name__ == "__main__":
    unittest.main()
