"""The adoption gate: grade a run against its holdout, then record the verdict.

These use a fake runtime so the decision logic is exercised without a GPU or a
model download. The run directory, ledger, and grade file are real.
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import ledger, review, settings  # noqa: E402
from tutee.util import write_json, write_jsonl  # noqa: E402

HOLDOUT = [
    {
        "id": index,
        "fingerprint": f"fingerprint-{index}",
        "topic": "commit-message",
        "instruction": f"Write a commit message for change {index}",
        "answer": f"fix: update change {index}",
        "system": "",
    }
    for index in range(3)
]


class FakeRuntime:
    def __init__(self, answers):
        self.answers = answers
        self.prompts = []
        self.closed = False

    def generate(self, instruction, system="", *, max_new, temperature):
        self.prompts.append((instruction, system, max_new, temperature))
        return self.answers.get(instruction, "unrelated output")

    def close(self):
        self.closed = True


class GateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_home = os.environ.get("TUTEE_HOME")
        os.environ["TUTEE_HOME"] = self.temp.name
        self.run_dir = Path(self.temp.name) / "runs" / "run-gate"
        self.data_dir = self.run_dir / "data"
        self.data_dir.mkdir(parents=True)
        write_jsonl(self.data_dir / "train.jsonl", [])
        write_jsonl(self.data_dir / "holdout.jsonl", HOLDOUT)
        write_json(self.data_dir / "manifest.json", {"base": "org/student"})
        self.adapter = self.run_dir / "adapter"
        self.adapter.mkdir()
        (self.adapter / "adapter_config.json").write_text("{}", encoding="utf-8")

        self.conn = ledger.connect()
        ledger.new_run(
            self.conn,
            run_id="run-gate",
            topic="commit-message",
            base="org/student",
            strategy="sft",
            data_dir=self.data_dir,
            manifest={"base": "org/student"},
        )
        ledger.update_run(self.conn, "run-gate", status="trained")
        self.run = ledger.get_run(self.conn, "run-gate")
        self.cfg = settings.Config.defaults()
        self.cfg.fit.min_holdout = len(HOLDOUT)

    def tearDown(self):
        self.conn.close()
        self.temp.cleanup()
        if self.old_home is None:
            os.environ.pop("TUTEE_HOME", None)
        else:
            os.environ["TUTEE_HOME"] = self.old_home

    def grade(self, base_answers, student_answers):
        base = FakeRuntime(base_answers)
        student = FakeRuntime(student_answers)
        progress = []
        with patch.object(review.runtime, "load", side_effect=[base, student]) as load:
            result = review.grade(self.conn, self.cfg, self.run, progress=progress.append)
        return result, base, student, load, progress

    def test_a_passing_run_is_ready_and_recorded(self):
        answers = {row["instruction"]: row["answer"] for row in HOLDOUT}
        result, base, student, load, progress = self.grade(
            {row["instruction"]: "totally unrelated words" for row in HOLDOUT},
            answers,
        )

        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["reasons"], [])
        self.assertEqual(result["scores"]["n"], len(HOLDOUT))
        self.assertEqual(result["scores"]["match"], 1.0)
        self.assertEqual(result["scores"]["base"], result["base_scores"]["match"])
        self.assertEqual(result["scores"]["teacher_fmt"], 1.0)
        self.assertTrue(base.closed)
        self.assertTrue(student.closed)
        self.assertEqual(load.call_count, 2)
        self.assertEqual(load.call_args_list[0].kwargs["base"], "org/student")
        self.assertEqual(load.call_args_list[1].kwargs["adapter_dir"], self.adapter)
        self.assertEqual(
            progress,
            ["grading base model on 3 examples", "grading adapter on 3 examples"],
        )

        stored = ledger.get_run(self.conn, "run-gate")
        self.assertEqual(stored["status"], "ready")
        self.assertEqual(stored["metrics"]["scores"]["match"], 1.0)
        grade_file = json.loads((self.data_dir / "grade.json").read_text(encoding="utf-8"))
        self.assertEqual(grade_file["status"], "ready")

    def test_a_failing_run_is_rejected_with_reasons(self):
        result, _base, _student, _load, _progress = self.grade(
            {row["instruction"]: "totally unrelated words" for row in HOLDOUT},
            {row["instruction"]: "unrelated output" for row in HOLDOUT},
        )

        self.assertEqual(result["status"], "rejected")
        self.assertTrue(any("match" in reason for reason in result["reasons"]))
        self.assertEqual(ledger.get_run(self.conn, "run-gate")["status"], "rejected")
        grade_file = json.loads((self.data_dir / "grade.json").read_text(encoding="utf-8"))
        self.assertEqual(grade_file["reasons"], result["reasons"])

    def test_a_run_without_a_holdout_is_not_graded(self):
        write_jsonl(self.data_dir / "holdout.jsonl", [])
        with patch.object(review.runtime, "load") as load:
            with self.assertRaisesRegex(review.ReviewError, "no holdout"):
                review.grade(self.conn, self.cfg, self.run)
        load.assert_not_called()

    def test_a_missing_adapter_is_not_graded(self):
        (self.adapter / "adapter_config.json").unlink()
        self.adapter.rmdir()
        with self.assertRaisesRegex(review.ReviewError, "adapter not found"):
            review.grade(self.conn, self.cfg, self.run)


if __name__ == "__main__":
    unittest.main()
