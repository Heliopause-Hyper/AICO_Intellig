import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.paper_experiments.queue_corca_balance import generate
from src.simulator_interface import CORCAXenonSimulator


def output(keff):
    fields = {
        "AO": -59.51,
        "DI": -52.36,
        "Boron_Concentration": 1103.91,
        "Effective_Increment_Factor": keff,
        "Rod_Position": 135.87,
        "FDH": 0.0,
        "FQ": 0.0,
    }
    return "\n".join(
        f"@{name}_BEG\n{value}\n@{name}_END" for name, value in fields.items()
    )


class TestCORCAXenonOutput(unittest.TestCase):
    def test_new_designs_use_real_metrics_and_distinct_ranges(self):
        tasks = generate("xenon", 120)
        self.assertEqual(len({task["instance_id"] for task in tasks}), 120)
        self.assertEqual(len({str(task["param_ranges"]) for task in tasks}), 120)
        self.assertTrue(all("xenon_steps" not in task["opt_params"] for task in tasks))
        self.assertTrue(all("AO" in task["objective_expression"] for task in tasks))

    def test_parser_uses_real_keff_and_rejects_missing_metrics(self):
        parsed = CORCAXenonSimulator._parse_xenon_output(output(0.99998))
        self.assertEqual(parsed["keff"], 0.99998)
        self.assertEqual(parsed["boron_concentration"], 1103.91)
        with self.assertRaisesRegex(ValueError, "Missing"):
            CORCAXenonSimulator._parse_xenon_output("@AO_BEG\n1\n@AO_END")

    def test_simulation_rounds_step_count_and_requires_fresh_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "apply").mkdir()
            (root / "result").mkdir()
            (root / "apply" / "exec_pre_xenon").write_text("unused\n")
            simulator = CORCAXenonSimulator(lpd=str(root))
            out = root / "result" / "SimuOutXenon.out"
            out.write_text(output(0.99991))

            with patch("src.simulator_interface.subprocess.run", return_value=SimpleNamespace(returncode=0)):
                stale = simulator.run_simulation("xenon", {"xenon_steps": 1.8})
            self.assertFalse(stale["success"])
            self.assertIn("Fresh", stale["error"])

            def run_solver(*args, **kwargs):
                out.write_text(output(1.00234))
                return SimpleNamespace(returncode=0)

            with patch("src.simulator_interface.subprocess.run", side_effect=run_solver):
                result = simulator.run_simulation("xenon", {"xenon_steps": 1.8})
            self.assertTrue(result["success"])
            self.assertEqual(result["xenon_finished"], 2)
            self.assertEqual(result["keff"], 1.00234)
            self.assertIn("XENON STEP2", (root / "apply" / "SimuInputXenon.inp").read_text())


if __name__ == "__main__":
    unittest.main()
