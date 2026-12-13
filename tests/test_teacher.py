import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import ledger, settings, teacher  # noqa: E402


class FakeTeacher:
    def __init__(self, answers):
        self.answers = answers
        self.calls = 0
        self.closed = False

    def generate(self, instruction, system="", *, max_new, temperature):
        answer = self.answers[self.calls % len(self.answers)]
        self.calls += 1
        return answer

    def close(self):
        self.closed = True


class TeacherTests(unittest.TestCase):
    def test_consensus_picks_the_matching_answer(self):
        picked = teacher._pick(
            [
                "feat: add parser gate\n\nKeep the change small.",
                "feat: add parser gate\n\nKeep the change small and tested.",
                "docs: rewrite the readme",
            ]
        )
        self.assertIn("parser gate", picked)

    def test_no_agreement_means_no_example(self):
        self.assertIsNone(
            teacher._pick(
                [
                    "alpha beta gamma delta",
                    "one two three four",
                    "red green blue yellow",
                ]
            )
        )

    def test_single_sample_is_kept(self):
        self.assertEqual(teacher._pick(["chore: bump deps"]), "chore: bump deps")


class AugmentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_home = os.environ.get("TUTEE_HOME")
        os.environ["TUTEE_HOME"] = self.temp.name
        self.conn = ledger.connect()
        self.cfg = settings.Config.defaults()
        self.cfg.teacher.enabled = True
        self.cfg.teacher.repo = "org/teacher"
        self.cfg.teacher.samples = 2
        self.profile = SimpleNamespace(has_cuda=False)

    def tearDown(self):
        self.conn.close()
        self.temp.cleanup()
        if self.old_home is None:
            os.environ.pop("TUTEE_HOME", None)
        else:
            os.environ["TUTEE_HOME"] = self.old_home

    def capture(self, count=2):
        for index in range(count):
            ledger.add_capture(
                self.conn,
                source="anthropic",
                instruction=f"Write a commit message for teacher change {index}",
                answer=f"feat: add teacher change {index}",
                topic="commit-message",
            )

    def test_consensus_answers_are_written_outside_the_ledger(self):
        self.capture()
        fake = FakeTeacher(["fix: keep the parser guard"])
        with (
            patch.object(teacher.hardware, "detect", return_value=self.profile),
            patch.object(teacher.runtime, "load", return_value=fake) as load,
        ):
            result = teacher.augment(self.conn, self.cfg, "commit-message")

        self.assertEqual(result["added"], 2)
        self.assertEqual(result["skipped"], 0)
        self.assertTrue(fake.closed)
        self.assertEqual(load.call_count, 1)
        rows = teacher.load("commit-message")
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["source"] == "local-teacher" for row in rows))
        self.assertTrue(all(row["instruction_key"] for row in rows))
        self.assertEqual(len(ledger.captures(self.conn, "commit-message")), 2)

    def test_a_second_pass_does_not_call_the_model_again(self):
        self.capture()
        fake = FakeTeacher(["fix: keep the parser guard"])
        with (
            patch.object(teacher.hardware, "detect", return_value=self.profile),
            patch.object(teacher.runtime, "load", return_value=fake),
        ):
            teacher.augment(self.conn, self.cfg, "commit-message")

        with (
            patch.object(teacher.hardware, "detect", return_value=self.profile),
            patch.object(teacher.runtime, "load") as load,
        ):
            result = teacher.augment(self.conn, self.cfg, "commit-message")
        self.assertEqual(result["added"], 0)
        load.assert_not_called()

    def test_disagreeing_samples_are_skipped(self):
        self.capture(1)
        fake = FakeTeacher(["alpha beta gamma", "one two three"])
        with (
            patch.object(teacher.hardware, "detect", return_value=self.profile),
            patch.object(teacher.runtime, "load", return_value=fake),
        ):
            result = teacher.augment(self.conn, self.cfg, "commit-message")
        self.assertEqual(result["added"], 0)
        self.assertEqual(result["skipped"], 1)

    def test_augment_rejects_missing_inputs(self):
        with self.assertRaisesRegex(teacher.TeacherError, "disabled"):
            teacher.augment(self.conn, settings.Config.defaults(), "commit-message")

        self.cfg.teacher.enabled = True
        with self.assertRaisesRegex(teacher.TeacherError, "no captures"):
            teacher.augment(self.conn, self.cfg, "commit-message")


if __name__ == "__main__":
    unittest.main()
