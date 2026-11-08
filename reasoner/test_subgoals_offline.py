#!/usr/bin/env python3
"""Offline unit test of reasoner/subgoals.py — the parser/validator the smoke
judges Cosmos-Reason2 by. No GPU, no torch, no model: stdlib only.

    python3 reasoner/test_subgoals_offline.py          # host
    make reasoner.test                                 # same thing
    python /opt/brainstack/test_subgoals_offline.py    # inside the image (build step)

Prints "  ok <test>" per case and "subgoals: N failed, M passed", exit 1 on any
failure — the same shape as the other stacks' offline suites so
scripts/test_offline.sh can summarise it.
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import subgoals as sg  # noqa: E402

INSTRUCTION = "pick up the black bowl between the plate and the ramekin and place it on the plate"
GOOD = ["locate the black bowl between the plate and the ramekin",
        "move the gripper above the black bowl",
        "lower and close the gripper on the bowl",
        "lift the bowl",
        "move above the plate",
        "lower the bowl onto the plate and release"]


def failed_names(checks):
    return [c.name for c in checks if not c.ok]


class ParseGood(unittest.TestCase):
    def test_bare_array(self):
        import json
        out, checks = sg.evaluate(json.dumps(GOOD), INSTRUCTION)
        self.assertEqual(out, GOOD)
        self.assertEqual(failed_names(checks), [])
        self.assertEqual([c.name for c in checks],
                         ["valid_json", "count_2_to_8", "entries_non_empty",
                          "entries_not_instruction"])

    def test_object_with_subgoals_key(self):
        import json
        out, checks = sg.evaluate(json.dumps({"subgoals": GOOD[:3]}), INSTRUCTION)
        self.assertEqual(out, GOOD[:3])
        self.assertEqual(failed_names(checks), [])

    def test_markdown_fence_and_prose(self):
        text = "Sure, here is the plan:\n```json\n[\"move above the bowl\", \"grasp the bowl\"]\n```\n"
        out, checks = sg.evaluate(text, INSTRUCTION)
        self.assertEqual(out, ["move above the bowl", "grasp the bowl"])
        self.assertEqual(failed_names(checks), [])

    def test_think_block_is_ignored(self):
        text = ("<think>\nThe image shows [a bowl] and {plate}; I should plan 3 steps.\n</think>\n\n"
                "<answer>\n[\"approach the bowl\", \"grasp the bowl\", \"place it on the plate\"]\n</answer>")
        out, checks = sg.evaluate(text, INSTRUCTION)
        self.assertEqual(len(out), 3)
        self.assertEqual(failed_names(checks), [])

    def test_unterminated_think_block_fails(self):
        # max_new_tokens hit while still reasoning: nothing after <think>
        text = "<think>\nFirst I look at the image, there is a bowl [maybe two]..."
        out, checks = sg.evaluate(text, INSTRUCTION)
        self.assertEqual(out, [])
        self.assertIn("valid_json", failed_names(checks))

    def test_minimum_two(self):
        out, checks = sg.evaluate('["reach the bowl", "lift the bowl"]', INSTRUCTION)
        self.assertEqual(failed_names(checks), [])

    def test_maximum_eight(self):
        eight = [f"step {i}" for i in range(8)]
        import json
        _, checks = sg.evaluate(json.dumps(eight), INSTRUCTION)
        self.assertEqual(failed_names(checks), [])


class ParseBad(unittest.TestCase):
    def test_malformed_json(self):
        out, checks = sg.evaluate('["move above the bowl", "grasp the bowl"', INSTRUCTION)
        self.assertEqual(out, [])
        self.assertEqual(failed_names(checks),
                         ["valid_json", "count_2_to_8", "entries_non_empty",
                          "entries_not_instruction"])

    def test_no_json_at_all(self):
        out, checks = sg.evaluate("I would first approach the bowl, then grasp it.", INSTRUCTION)
        self.assertEqual(out, [])
        self.assertIn("valid_json", failed_names(checks))

    def test_empty_reply(self):
        out, checks = sg.evaluate("", INSTRUCTION)
        self.assertEqual(out, [])
        self.assertIn("valid_json", failed_names(checks))

    def test_non_string_entries(self):
        _, checks = sg.evaluate('[{"step": "approach"}, 2, "grasp"]', INSTRUCTION)
        self.assertIn("valid_json", failed_names(checks))

    def test_object_without_subgoals_key(self):
        _, checks = sg.evaluate('{"plan": ["approach", "grasp"]}', INSTRUCTION)
        self.assertIn("valid_json", failed_names(checks))

    def test_too_few(self):
        out, checks = sg.evaluate('["pick up the bowl and place it on the plate"]', INSTRUCTION)
        self.assertEqual(len(out), 1)
        self.assertEqual(failed_names(checks), ["count_2_to_8"])

    def test_zero_entries(self):
        _, checks = sg.evaluate("[]", INSTRUCTION)
        self.assertEqual(failed_names(checks), ["count_2_to_8"])

    def test_too_many(self):
        import json
        nine = [f"move to waypoint {i}" for i in range(9)]
        _, checks = sg.evaluate(json.dumps(nine), INSTRUCTION)
        self.assertEqual(failed_names(checks), ["count_2_to_8"])

    def test_blank_entry(self):
        _, checks = sg.evaluate('["approach the bowl", "   ", "grasp the bowl"]', INSTRUCTION)
        self.assertEqual(failed_names(checks), ["entries_non_empty"])

    def test_echoed_instruction(self):
        import json
        _, checks = sg.evaluate(json.dumps([INSTRUCTION, "release the bowl"]), INSTRUCTION)
        self.assertEqual(failed_names(checks), ["entries_not_instruction"])

    def test_echo_ignores_case_spacing_and_period(self):
        import json
        echo = "  " + INSTRUCTION.upper().replace(" ", "  ") + ". "
        _, checks = sg.evaluate(json.dumps([echo, "release the bowl"]), INSTRUCTION)
        self.assertEqual(failed_names(checks), ["entries_not_instruction"])

    def test_multiple_failures_reported_together(self):
        import json
        _, checks = sg.evaluate(json.dumps([INSTRUCTION, ""]), INSTRUCTION)
        self.assertEqual(failed_names(checks), ["entries_non_empty", "entries_not_instruction"])


class Prompt(unittest.TestCase):
    def test_messages_shape(self):
        msgs = sg.build_messages(INSTRUCTION)
        self.assertEqual([m["role"] for m in msgs], ["system", "user"])
        user = msgs[1]["content"]
        self.assertEqual(user[0], {"type": "image"})
        self.assertIn(INSTRUCTION, user[1]["text"])
        self.assertIn("JSON array", msgs[0]["content"][0]["text"])
        self.assertNotIn("<think>", msgs[0]["content"][0]["text"])

    def test_thinking_suffix(self):
        msgs = sg.build_messages(INSTRUCTION, thinking=True)
        self.assertIn("<think>", msgs[0]["content"][0]["text"])

    def test_long_entries(self):
        self.assertEqual(sg.long_entries(["ok", "x" * 121]), [1])
        self.assertEqual(sg.long_entries(["ok"]), [])


class _Result(unittest.TextTestResult):
    def addSuccess(self, test):
        super().addSuccess(test)
        print(f"  ok {test.id().rsplit('.', 1)[-1]}")


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(resultclass=_Result, verbosity=0, stream=open(os.devnull, "w"))
    res = runner.run(suite)
    for test, tb in res.failures + res.errors:
        print(f"  FAIL {test.id().rsplit('.', 1)[-1]}\n{tb}")
    failed = len(res.failures) + len(res.errors)
    passed = res.testsRun - failed
    print(f"subgoals: {failed} failed, {passed} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
