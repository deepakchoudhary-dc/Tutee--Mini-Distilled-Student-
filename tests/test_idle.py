import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import idle, ledger, settings  # noqa: E402


class IdleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_home = os.environ.get("TUTEE_HOME")
        os.environ["TUTEE_HOME"] = self.temp.name
        self.conn = ledger.connect()
        self.cfg = settings.Config.defaults()
        self.cfg.fit.min_examples = 40
        self.cfg.fit.min_holdout = 15
        self.cfg.idle.cooldown_hours = 0

    def tearDown(self):
        self.conn.close()
        self.temp.cleanup()
        if self.old_home is None:
            os.environ.pop("TUTEE_HOME", None)
        else:
            os.environ["TUTEE_HOME"] = self.old_home

    def fill(self, count=60):
        ledger.ensure_topic(self.conn, "commit-message", "Commit Message")
        for index in range(count):
            ledger.add_capture(
                self.conn,
                source="anthropic",
                instruction=f"Write a commit message for change {index} in module {index}",
                answer=f"feat: add change {index}",
                topic="commit-message",
            )

    def test_ready_topic_is_a_candidate(self):
        self.fill()
        items = idle.candidates(self.conn, self.cfg)
        self.assertEqual(items[0]["topic"], "commit-message")
        self.assertEqual(items[0]["action"], "train")

    def test_active_run_blocks_duplicate_training(self):
        self.fill()
        ledger.new_run(
            self.conn,
            run_id="run-active",
            topic="commit-message",
            base="base",
            strategy="sft",
            data_dir=Path(self.temp.name) / "run-active" / "data",
            manifest={"source_captures": 60},
        )
        ledger.update_run(self.conn, "run-active", status="training")
        self.assertEqual(idle.candidates(self.conn, self.cfg), [])

    def test_trained_run_is_graded_not_retrained(self):
        self.fill()
        ledger.new_run(
            self.conn,
            run_id="run-trained",
            topic="commit-message",
            base="base",
            strategy="sft",
            data_dir=Path(self.temp.name) / "run-trained" / "data",
            manifest={"source_captures": 60},
        )
        ledger.update_run(self.conn, "run-trained", status="trained")
        items = idle.candidates(self.conn, self.cfg)
        self.assertEqual(items[0]["action"], "grade")
        self.assertEqual(items[0]["run"], "run-trained")

    def test_rejected_run_waits_for_new_captures(self):
        self.fill()
        ledger.new_run(
            self.conn,
            run_id="run-old",
            topic="commit-message",
            base="base",
            strategy="sft",
            data_dir=Path(self.temp.name) / "run-old" / "data",
            manifest={"source_captures": 60},
        )
        ledger.update_run(self.conn, "run-old", status="rejected")
        self.assertEqual(idle.candidates(self.conn, self.cfg), [])
        self.fill(61)
        self.assertEqual(idle.candidates(self.conn, self.cfg)[0]["action"], "train")

    def test_deployed_topic_is_not_trained_again(self):
        self.fill()
        ledger.new_run(
            self.conn,
            run_id="run-good",
            topic="commit-message",
            base="base",
            strategy="sft",
            data_dir=Path(self.temp.name) / "run-good" / "data",
        )
        ledger.update_run(self.conn, "run-good", status="ready")
        ledger.deploy(self.conn, "commit-message", "run-good", "adapter")
        self.assertEqual(idle.candidates(self.conn, self.cfg), [])


if __name__ == "__main__":
    unittest.main()
