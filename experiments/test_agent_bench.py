"""Offline tests. No model calls, code execution or Docker daemon required."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from agent_bench import compare, grade, solve, submission, summarize


def tool(source, ident="t1"):
    fn = {"name": "run_tests", "arguments": json.dumps({"source": source})}
    return {"tool_calls": [{"type": "function", "id": ident, "function": fn}]}


def reply(message, tokens=4, finish="tool_calls"):
    return {"choices": [{"message": message, "finish_reason": finish}],
            "usage": {"completion_tokens": tokens}}


class BenchTest(unittest.TestCase):
    task = ("Fix this.", "grader", 5)

    def setUp(self):
        self.cfg = SimpleNamespace(mode="tools", attempts=3, budget=10,
                                   model="muse", seed=42, effort="high")
        self.check = Mock(return_value={"passed": 5})

    def test_repair_keeps_call_id_feedback_and_remaining_budget(self):
        first = tool("broken", "abc")
        ask = Mock(side_effect=[reply(first), reply(tool("fixed", "xyz"), 6)])
        self.check.side_effect = [{"passed": 3, "feedback": "stale key"}, {"passed": 5}]
        row = solve(self.task, self.cfg, ask, self.check)
        a, b = [c.args[0] for c in ask.call_args_list]
        self.assertEqual((a["max_tokens"], b["max_tokens"]), (10, 6))
        self.assertEqual(len(a["messages"]), 1)
        assistant, feedback = b["messages"][-2:]
        self.assertEqual(assistant["tool_calls"], first["tool_calls"])
        self.assertEqual(feedback, {"role": "tool", "tool_call_id": "abc",
                                    "content": "3/5 passed. stale key"})
        self.assertEqual(self.check.call_args_list,
                         [call("broken", "grader", 5), call("fixed", "grader", 5)])
        self.assertEqual((row["status"], row["tokens"]), ("solved", 10))
        self.assertEqual(summarize([row])["retries"], 1)

    def test_invalid_calls_consume_budget_without_grading(self):
        bad = tool("x")
        bad["tool_calls"][0]["function"]["arguments"] = "{"
        multiple = {"tool_calls": tool("x")["tool_calls"] * 2}
        ask = Mock(side_effect=[reply(bad), reply(multiple), reply(tool("x", ""), 2)])
        row = solve(self.task, self.cfg, ask, self.check)
        self.check.assert_not_called()
        self.assertEqual((row["status"], row["tokens"]), ("budget", 10))
        self.assertEqual(summarize([row])["valid_submissions"], 0)

    def test_truncation_does_not_grade_a_complete_looking_call(self):
        row = solve(self.task, self.cfg, lambda _: reply(tool("x"), 10, "length"), self.check)
        self.check.assert_not_called()
        self.assertEqual(row["status"], "truncated")

    def test_invalid_usage_aborts(self):
        for value in (None, 0, -1, 11, True, 1.5, "3"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                solve(self.task, self.cfg, lambda _: reply(tool("x"), value), self.check)
        self.check.assert_not_called()

    def test_fenced_code(self):
        self.cfg.mode = "code"
        block = "```python\nx = 42\n```"
        self.assertIsNone(submission({"content": "prose " + block}, "code"))
        self.assertIsNone(submission({"content": block + "\n" + block}, "code"))
        ask = Mock(return_value=reply({"content": block}, finish="stop"))
        row = solve(self.task, self.cfg, ask, self.check)
        self.assertNotIn("tools", ask.call_args.args[0])
        self.check.assert_called_once_with("x = 42", "grader", 5)
        self.assertEqual(row["status"], "solved")

    def test_failed_trials_and_timeouts_count_toward_throughput(self):
        self.cfg.attempts = 1
        ask = Mock(return_value=reply(tool("x")))
        self.check.side_effect = [{"passed": 0, "timeout": True, "feedback": "timeout"},
                                  {"passed": 5}]
        failed, solved = [solve(self.task, self.cfg, ask, self.check) for _ in range(2)]
        self.assertEqual(failed["status"], "attempt_limit")
        failed["wall_s"], solved["wall_s"] = 40, 20
        summary = summarize([failed, solved])
        self.assertEqual((summary["solved"], summary["trials"]), (1, 2))
        self.assertEqual(summary["timeouts"], 1)
        self.assertEqual(summary["completion_tokens"], 8)
        self.assertEqual(summary["median_solved_s"], 20)
        self.assertEqual(summary["solved_per_hour"], 60)

    @patch("agent_bench.subprocess.run")
    def test_isolated_grader_uses_stdin_and_local_image_only(self, run):
        run.return_value = SimpleNamespace(returncode=0, stdout=b'{"passed": 1}')
        grade("sample_source", "test_suite", 1, "image")
        command = run.call_args.args[0]
        self.assertIn("--network=none", command)
        self.assertIn("--pull=never", command)
        self.assertIn("--read-only", command)
        self.assertNotIn("sample_source", " ".join(command))
        self.assertEqual(json.loads(run.call_args.kwargs["input"]), ["sample_source", "test_suite"])
        run.return_value = SimpleNamespace(returncode=125, stdout=b'')
        with self.assertRaises(RuntimeError):
            grade("source", "test_suite", 1, "image")

    def test_pairing_and_rejecting_incomplete_or_mismatched_trials(self):
        trial = solve(self.task, self.cfg, lambda _: reply(tool("x")), self.check)
        config = dict(vars(self.cfg), rounds=1, suite_id="suite", image_id="image")
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / s for s in ("base", "adapter", "fusion")]
            for path, seconds in zip(paths, [30, 20, 17]):
                rows = [dict(config, **trial, task=t, round=1, variant=path.name)
                        for t in ("retry", "scheduler", "ttl")]
                for r in rows:
                    r["wall_s"] = seconds
                if path.name == "fusion":
                    rows[0]["status"] = "budget"
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            summary = compare(paths)
            self.assertEqual(summary["fusion_vs_adapter"],
                             {"mutually_solved": 2, "median_seconds_saved": 3})
            self.assertEqual(summary["fusion"]["solved"], 2)
            rows[0]["budget"] += 1
            paths[-1].write_text("".join(json.dumps(r) + "\n" for r in rows))
            with self.assertRaises(ValueError):
                compare(paths)
            paths[-1].write_text(json.dumps(rows[1]))
            with self.assertRaises(ValueError):
                compare(paths)
