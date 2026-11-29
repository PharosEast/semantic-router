"""The search tree is a deterministic, read-only projection of the evidence bundle."""

import json
import unittest

import test_schedule
from recipe_lab import loop, search_tree


class SearchTreeTest(unittest.TestCase):
    def setUp(self):
        self.f = test_schedule.ScheduleTest()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)

    def complete(self):
        step = self.f.poll()
        while step["status"] == "run":
            slot = step["next"]
            seconds = 6 if slot["role"] == "candidate" else 8
            step = self.f.poll(self.f.fresh_run(slot, seconds=seconds))
        return step

    def test_completed_study_attaches_to_the_window_and_rewards_elapsed_advance(self):
        step = self.complete()
        self.assertEqual(step["status"], "advance")
        tree = search_tree.build(
            self.f.ledger,
            self.f.base,
            fast="B",
            cards=[self.f.card],
        )
        trigger = tree["root"]["families"][0]
        self.assertEqual(trigger["family"], "trigger")
        window = next(
            item
            for item in trigger["classes"]
            if item["class_id"] == "window:1:8"
        )
        self.assertEqual(window["n"], 1)
        self.assertEqual(window["reward_mean"], 1.0)
        self.assertEqual(window["trials"][0]["decision"], "advance")
        self.assertEqual(tree["root"]["stats"]["n"], 1)
        self.assertEqual(tree["evidence"]["cards"][0]["card_sha256"], window["trials"][0]["card_sha256"])

    def test_repeated_projection_is_byte_stable_and_keeps_declared_classes(self):
        first = search_tree.build(self.f.ledger, self.f.base, fast="B")
        second = search_tree.build(self.f.ledger, self.f.base, fast="B")
        self.assertEqual(
            json.dumps(first, sort_keys=True, ensure_ascii=False),
            json.dumps(second, sort_keys=True, ensure_ascii=False),
        )
        self.assertEqual(first["evidence"]["cards"], [])
        trigger = first["root"]["families"][0]
        self.assertEqual(
            [item["class_id"] for item in trigger["classes"]], ["window:1:3"]
        )
        self.assertEqual(trigger["classes"][0]["n"], 0)
        self.assertIsNone(trigger["classes"][0]["changed_requests"])

    def test_direct_semantic_targets_are_report_only(self):
        inventory = {
            "families": {
                "trigger": {
                    "late_tool_results": {"parent_compatible": False},
                    "tool_result_window_upper": {"targets": [], "reason": "none"},
                },
                "binding": {"first_tool_model": {"targets": []}},
            },
            "decisions": [],
            "decision_priorities": [],
            "choice_labels": [],
            "projection_boundaries": [],
            "semantic_thresholds": [
                {
                    "signal": "confidence",
                    "shape": "direct_predicate",
                    "before": 0.5,
                    "editable": False,
                    "reason": "a direct predicate has no editor",
                }
            ],
        }
        _, excluded, families = search_tree._inventory_classes(inventory, "a", "b")
        self.assertEqual(
            [item["class_id"] for item in excluded],
            ["semantic:confidence:direct_predicate"],
        )
        semantic = next(item for item in families if item["family"] == "semantic")
        self.assertFalse(semantic["editable"])
        self.assertIn("report-only", semantic["reason"])

    def test_cli_requires_fast(self):
        with self.assertRaises(SystemExit):
            loop.main(
                [
                    "--workspace",
                    str(self.f.run.workspace),
                    "tree",
                    "--parent",
                    self.f.base,
                ]
            )
