import json
import tempfile
import unittest
from pathlib import Path

from scripts.paper_experiments.queue_fast_tier import (
    CACHED_FAMILIES,
    FAMILIES,
    designs,
    prepare,
    run_phase,
    selection_digest,
)


class TestFastTierQueue(unittest.TestCase):
    def test_prepared_configs_are_isolated_and_auditable(self):
        groups = designs()
        self.assertEqual(
            {name: len(tasks) for name, tasks in groups.items()},
            {"inverse": 120, "heat": 120, "advection": 84, "thmf": 105, "iaea": 120},
        )
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "fast"
            prepare(folder)
            manifest = json.loads((folder / "manifest.json").read_text())
            self.assertEqual(manifest["design_sha256"], selection_digest(groups))
            all_ids = []
            for family in FAMILIES:
                for phase in ("pilot", "full"):
                    base = folder / family / phase
                    config = json.loads((base / "config.json").read_text())
                    tasks = config["instances"]
                    all_ids.extend(task["instance_id"] for task in tasks)
                    self.assertEqual(config["budget"]["max_iterations"], 8)
                    self.assertEqual(config["seeds"], [0])
                    self.assertEqual(len(config["candidates"]), 2)
                    self.assertEqual(config["enable_exact_eval_cache"], family in CACHED_FAMILIES)
                    self.assertEqual(
                        len(tasks),
                        json.loads((base / "manifest.json").read_text())["recovery_tasks"],
                    )
                    self.assertTrue(all(task["typed_config_json"]["budget_eval"] == 8 for task in tasks))
            self.assertEqual(len(all_ids), len(set(all_ids)))
            self.assertEqual(len(all_ids), 549)

            unsafe = folder / "advection" / "pilot" / "config.json"
            config = json.loads(unsafe.read_text())
            config["enable_exact_eval_cache"] = True
            unsafe.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "Unsafe cache setting"):
                run_phase(unsafe.parent)


if __name__ == "__main__":
    unittest.main()
