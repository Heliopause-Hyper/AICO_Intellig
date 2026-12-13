import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.generate_classification_data import main
from scripts.paper_experiments.exact_eval_cache import ExactFreeFEMCache


class CountingSimulator:
    def __init__(self):
        self.calls = 0

    def run_simulation(self, template_name, params):
        self.calls += 1
        return {"success": True, "keff": 1.0 + 0.01 * float(params["D21"])}


class TestExactEvaluationCache(unittest.TestCase):
    def test_exact_success_only_and_defensive_copies(self):
        simulator = CountingSimulator()
        cache = ExactFreeFEMCache(simulator)
        first = cache.run_simulation("iaea", {"D21": 0.375})
        first["keff"] = 9.0
        second = cache.run_simulation("iaea", {"D21": 0.375})
        self.assertEqual(second["keff"], 1.00375)
        self.assertTrue(cache.last_cache_hit)
        self.assertEqual(simulator.calls, 1)
        cache.run_simulation("iaea", {"D21": 0.37500000000000006})
        self.assertEqual(simulator.calls, 2)

        class FailingSimulator:
            def __init__(self):
                self.calls = 0

            def run_simulation(self, template_name, params):
                self.calls += 1
                return {"success": False, "error": "transient"}

        failure = FailingSimulator()
        guarded = ExactFreeFEMCache(failure)
        guarded.run_simulation("iaea", {"D21": 0.375})
        guarded.run_simulation("iaea", {"D21": 0.375})
        self.assertEqual(failure.calls, 2)
        self.assertEqual(guarded.hits, 0)

        cache.run_simulation("iaea", {"D21": 0.375, "__timeout_s": 10})
        cache.run_simulation("iaea", {"D21": 0.375, "__timeout_s": 10})
        self.assertEqual(simulator.calls, 4)
        self.assertEqual(cache.hits, 1)

    def test_volatile_solver_outputs_are_not_cached(self):
        class TimedSimulator:
            def __init__(self):
                self.calls = 0

            def run_simulation(self, template_name, params):
                self.calls += 1
                return {"success": True, "loss": 0.5, "cpu": float(self.calls)}

        simulator = TimedSimulator()
        cache = ExactFreeFEMCache(simulator)
        first = cache.run_simulation("ex_advection2d", {"a": 0.5})
        second = cache.run_simulation("ex_advection2d", {"a": 0.5})
        self.assertNotEqual(first["cpu"], second["cpu"])
        self.assertEqual(simulator.calls, 2)
        self.assertEqual(cache.hits, 0)

    def test_nonfinite_solver_outputs_are_not_cached(self):
        class NonfiniteSimulator:
            def __init__(self):
                self.calls = 0

            def run_simulation(self, template_name, params):
                self.calls += 1
                return {"success": True, "keff": float("nan")}

        simulator = NonfiniteSimulator()
        cache = ExactFreeFEMCache(simulator)
        cache.run_simulation("iaea", {"D21": 0.375})
        cache.run_simulation("iaea", {"D21": 0.375})
        self.assertEqual(simulator.calls, 2)
        self.assertEqual(cache.hits, 0)

    def test_full_recording_retains_evaluations_with_cache_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            instance = {
                "instance_id": "inst_cache_trial",
                "problem_type": "neutron_diffusion_family_v1",
                "opt_params": ["D21"],
                "param_ranges": {"D21": [0.35, 0.4]},
                "objective_expression": "abs(result.get('keff', 1e10) - 1.01)",
                "typed_config_json": {
                    "instance_id": "inst_cache_trial",
                    "template_name": "iaea",
                    "primary_metric": "keff",
                },
            }
            config = {
                "auto": False,
                "stable_instance_ids": True,
                "budget": {"max_iterations": 5, "time_limit_s": 90},
                "seeds": [0, 1],
                "candidates": [{"optimizer": "SciPy", "method": "Powell"}],
                "instances": [instance],
            }
            results = {}
            for enabled in (False, True):
                simulator = CountingSimulator()
                config_path = root / f"config_{enabled}.json"
                config_path.write_text(json.dumps({**config, "enable_exact_eval_cache": enabled}))
                output = root / f"out_{enabled}"
                with (
                    patch.object(sys, "argv", ["generate", "--config", str(config_path), "--out_dir", str(output)]),
                    patch("src.simulator_interface.SimulatorFactory.create_simulator", return_value=simulator),
                ):
                    self.assertEqual(main(), 0)
                events = [json.loads(line) for line in (output / "iteration_event.jsonl").read_text().splitlines()]
                summaries = [json.loads(line) for line in (output / "run_summary.jsonl").read_text().splitlines()]
                results[enabled] = events, summaries, simulator.calls

            plain, plain_summaries, plain_calls = results[False]
            cached, cached_summaries, cached_calls = results[True]
            self.assertEqual(len(plain), len(cached))
            self.assertEqual(
                [(row["x_json"], row["objective_raw"]) for row in plain],
                [(row["x_json"], row["objective_raw"]) for row in cached],
            )
            self.assertGreater(sum(row["cache_hit"] for row in cached), 0)
            self.assertLess(cached_calls, plain_calls)
            self.assertEqual(sum(row["num_evals"] for row in cached_summaries), len(cached))
            self.assertEqual(sum(row["num_cache_hits"] for row in cached_summaries), plain_calls - cached_calls)
            self.assertNotIn("cache_hit", plain[0])
            self.assertNotIn("num_cache_hits", plain_summaries[0])

    def test_time_dependent_constraint_disables_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {
                "auto": False,
                "stable_instance_ids": True,
                "enable_exact_eval_cache": True,
                "budget": {"max_iterations": 5, "time_limit_s": 90},
                "seeds": [0, 1],
                "candidates": [{"optimizer": "SciPy", "method": "Powell"}],
                "instances": [{
                    "instance_id": "time_constraint_trial",
                    "problem_type": "neutron_diffusion_family_v1",
                    "opt_params": ["D21"],
                    "param_ranges": {"D21": [0.35, 0.4]},
                    "objective_expression": "abs(result.get('keff', 1e10) - 1.01)",
                    "typed_config_json": {
                        "instance_id": "time_constraint_trial",
                        "constraints": [{"metric": "cpu_time", "type": "<=", "value": 10}],
                    },
                }],
            }
            path = root / "config.json"
            path.write_text(json.dumps(config))
            simulator = CountingSimulator()
            output = root / "out"
            with (
                patch.object(sys, "argv", ["generate", "--config", str(path), "--out_dir", str(output)]),
                patch("src.simulator_interface.SimulatorFactory.create_simulator", return_value=simulator),
            ):
                self.assertEqual(main(), 0)
            events = [json.loads(line) for line in (output / "iteration_event.jsonl").read_text().splitlines()]
            self.assertEqual(simulator.calls, len(events))
            self.assertTrue(events)
            self.assertTrue(all("cache_hit" not in event for event in events))


if __name__ == "__main__":
    unittest.main()
