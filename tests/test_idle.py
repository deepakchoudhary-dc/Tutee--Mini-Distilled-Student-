import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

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

    def test_retention_cleanup_applies_configured_age_limit(self):
        self.cfg.app.retention_days = 1
        self.cfg.app.max_records = 0
        ledger.add_capture(
            self.conn,
            source="anthropic",
            instruction="Write a commit message for an old change",
            answer="fix: old",
            topic="commit-message",
            created_at="2020-01-01T00:00:00+00:00",
        )
        self.assertEqual(idle.prune_records(self.cfg), (1, 0))
        self.assertEqual(ledger.stats(self.conn)["unique"], 0)

    def test_worker_prunes_on_startup_when_idle_training_is_disabled(self):
        self.cfg.idle.enabled = False
        stop = Mock()
        stop.is_set.return_value = False
        stop.wait.return_value = True
        with (
            # A freshly booted machine: uptime is far below the hourly interval.
            patch.object(idle.time, "monotonic", return_value=5.0),
            patch.object(idle, "prune_records") as prune,
            patch.object(idle, "tick") as tick,
        ):
            idle.Worker(self.cfg, stop).run()
        prune.assert_called_once_with(self.cfg)
        tick.assert_not_called()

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

    def test_quiet_waits_for_idle_time_and_low_load(self):
        with patch.object(idle.hardware, "user_idle_seconds", return_value=None):
            self.assertFalse(idle.quiet(self.cfg)[0])
        with patch.object(idle.hardware, "user_idle_seconds", return_value=60):
            self.assertFalse(idle.quiet(self.cfg)[0])
        with (
            patch.object(idle.hardware, "user_idle_seconds", return_value=600),
            patch.object(idle.hardware, "cpu_percent", return_value=5),
            patch.object(idle.hardware, "gpu_percent", return_value=0),
        ):
            self.assertTrue(idle.quiet(self.cfg)[0])

    def test_tick_starts_a_job_and_clears_the_lock(self):
        self.fill()
        during = {}

        def fake_work(cfg, item, log_path):
            during["lock"] = idle.lock_file().exists()
            during["item"] = item
            return 0

        with (
            patch.object(idle, "quiet", return_value=(True, "quiet")),
            patch.object(idle.runtime, "missing_packages", return_value=[]),
            patch.object(idle, "work", side_effect=fake_work),
        ):
            payload = idle.tick(self.cfg)

        self.assertIsNotNone(payload)
        self.assertEqual(payload["action"], "train")
        self.assertEqual(during["item"]["topic"], "commit-message")
        self.assertTrue(during["lock"])
        self.assertFalse(idle.lock_file().exists())

    def test_tick_does_nothing_when_the_machine_is_busy(self):
        self.fill()
        with (
            patch.object(idle, "quiet", return_value=(False, "user active")),
            patch.object(idle.runtime, "missing_packages", return_value=[]),
            patch.object(idle, "work") as work,
        ):
            self.assertIsNone(idle.tick(self.cfg))
        work.assert_not_called()

    def test_work_teaches_then_trains_with_grade(self):
        self.cfg.teacher.enabled = True
        calls = []

        def fake_run(command, log_path):
            calls.append(command)
            return 0

        with (
            patch.object(idle.runtime, "missing_packages", return_value=[]),
            patch.object(idle, "_run", side_effect=fake_run),
        ):
            code = idle.work(
                self.cfg,
                {"action": "train", "topic": "commit-message"},
                Path(self.temp.name) / "idle.log",
            )

        self.assertEqual(code, 0)
        self.assertIn("teach", calls[0])
        self.assertIn("train", calls[1])
        self.assertIn("--grade", calls[1])

    def test_work_grades_an_existing_run_without_teaching(self):
        calls = []
        with patch.object(
            idle, "_run", side_effect=lambda command, log_path: calls.append(command) or 0
        ):
            code = idle.work(
                self.cfg,
                {"action": "grade", "run": "run-1"},
                Path(self.temp.name) / "idle.log",
            )

        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 1)
        self.assertIn("grade", calls[0])
        self.assertIn("run-1", calls[0])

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
