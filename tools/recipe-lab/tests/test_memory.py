"""Selective memory exports the ancestor path, Pareto front and recent window."""

import io
import json
import unittest
from contextlib import redirect_stdout

import test_schedule
from recipe_lab import loop, memory, search_tree


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.f = test_schedule.ScheduleTest()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        # The schedule fixture rewrites its own packet; keep the two verified
        # records the planner and next command may re-read.
        rows = [
            self.f.ledger.measure(ident) for ident in (self.f.base, self.f.measured)
        ]
        self.f.ledger.path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        step = self.f.poll()
        while step["status"] == "run":
            slot = step["next"]
            step = self.f.poll(self.f.fresh_run(slot))
        self.assertEqual(step["status"], "advance")

    def next(self, *extra):
        output = io.StringIO()
        with redirect_stdout(output):
            loop.main(
                [
                    "--workspace",
                    str(self.f.run.workspace),
                    "next",
                    "--schedule-card",
                    str(self.f.card),
                    *extra,
                ]
            )
        return json.loads(output.getvalue())

    def test_selective_export_has_the_three_parts(self):
        result = self.next(
            "--memory", "selective", "--parent", self.f.base, "--fast", "B"
        )
        selected = result["memory"]
        self.assertEqual(selected["schema"], "recipe-lab-selective-memory-v1")
        self.assertEqual(
            [item["level"] for item in selected["ancestors"][:3]],
            ["root", "family", "class"],
        )
        self.assertEqual(len(selected["recent"]), 1)
        self.assertEqual(selected["recent"][0]["decision"], "advance")
        self.assertEqual(len(selected["pareto"]), 1)
        self.assertEqual(selected["pareto"][0]["reward"], 1.0)
        self.assertEqual(selected["reference"]["class_id"], "window:1:8")

    def test_default_next_is_unchanged(self):
        result = self.next()
        self.assertNotIn("memory", result)

    def test_selective_memory_is_byte_stable(self):
        tree = search_tree.build(
            self.f.ledger, self.f.base, fast="B", cards=[self.f.card]
        )
        first = memory.selective(tree)
        second = memory.selective(tree)
        self.assertEqual(
            json.dumps(first, sort_keys=True, ensure_ascii=False),
            json.dumps(second, sort_keys=True, ensure_ascii=False),
        )
