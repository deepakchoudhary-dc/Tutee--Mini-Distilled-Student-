import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import handoff, intake, ledger, settings  # noqa: E402


class FakeRuntime:
    def __init__(self, answer="fix: generated answer"):
        self.answer = answer
        self.calls = []
        self.closed = False

    def generate(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.answer

    def close(self):
        self.closed = True


class HandoffTests(unittest.TestCase):
    def test_clean_commit_strips_wrapping(self):
        self.assertEqual(
            handoff.clean_commit('```\nCommit message: fix: add gate\n```\n'),
            "fix: add gate\n",
        )

    def test_clean_commit_keeps_body_and_limits_subject(self):
        long_subject = "feat: " + "x" * 80
        cleaned = handoff.clean_commit(f"{long_subject}\n\n\nbody line\n")
        lines = cleaned.splitlines()
        self.assertLessEqual(len(lines[0]), 72)
        self.assertEqual(lines[1], "")
        self.assertEqual(lines[2], "body line")
        self.assertTrue(cleaned.endswith("\n"))

    def test_client_names(self):
        self.assertEqual(intake.client_name("claude-cli/1.0"), "claude-code")
        self.assertEqual(intake.client_name("codex/0.2"), "codex")
        self.assertEqual(intake.client_name(""), "api")


class AdoptionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_home = os.environ.get("TUTEE_HOME")
        os.environ["TUTEE_HOME"] = self.temp.name
        self.conn = ledger.connect()
        self.cfg = settings.Config.defaults()
        self.adapter = Path(self.temp.name) / "runs" / "run-ready" / "adapter"
        self.adapter.mkdir(parents=True)
        ledger.new_run(
            self.conn,
            run_id="run-ready",
            topic="commit-message",
            base="org/student",
            strategy="sft",
            data_dir=Path(self.temp.name) / "runs" / "run-ready" / "data",
        )
        ledger.update_run(
            self.conn,
            "run-ready",
            status="ready",
            adapter_dir=str(self.adapter),
        )

    def tearDown(self):
        self.conn.close()
        self.temp.cleanup()
        if self.old_home is None:
            os.environ.pop("TUTEE_HOME", None)
        else:
            os.environ["TUTEE_HOME"] = self.old_home

    def test_adopt_deploys_the_ready_run_and_installs_the_hook(self):
        repo = Path(self.temp.name) / "repo"
        with patch.object(
            handoff.host, "install_hook", return_value={"hook": "prepare-commit-msg"}
        ) as install:
            result = handoff.adopt(
                self.conn, self.cfg, "run-ready", install_hook=True, repo=repo
            )

        self.assertEqual(result["topic"], "commit-message")
        self.assertEqual(result["adapter"], str(self.adapter))
        self.assertIn("hook", result)
        install.assert_called_once_with(repo)
        deployed = ledger.deployment(self.conn, "commit-message")
        self.assertEqual(deployed["run_id"], "run-ready")
        self.assertEqual(deployed["adapter_dir"], str(self.adapter))

    def test_adopt_refuses_a_rejected_run_and_quotes_the_reason(self):
        ledger.new_run(
            self.conn,
            run_id="run-rejected",
            topic="commit-message",
            base="org/student",
            strategy="sft",
            data_dir=Path(self.temp.name) / "runs" / "run-rejected" / "data",
        )
        ledger.update_run(
            self.conn,
            "run-rejected",
            status="rejected",
            metrics={"reasons": ["match 0.300 is below 0.550"]},
        )
        with self.assertRaisesRegex(handoff.HandoffError, "match 0.300"):
            handoff.adopt(self.conn, self.cfg, "run-rejected")
        self.assertIsNone(ledger.deployment(self.conn, "commit-message"))

    def test_adopt_requires_the_adapter_files(self):
        self.adapter.rmdir()
        with self.assertRaisesRegex(handoff.HandoffError, "adapter directory is missing"):
            handoff.adopt(self.conn, self.cfg, "run-ready")

    def test_ask_uses_the_deployed_adapter(self):
        ledger.deploy(self.conn, "commit-message", "run-ready", str(self.adapter))
        fake = FakeRuntime()
        with patch.object(handoff.runtime, "load", return_value=fake) as load:
            answer = handoff.ask(self.cfg, self.conn, "commit-message", "write it", max_new=7)

        self.assertEqual(answer, "fix: generated answer")
        self.assertTrue(fake.closed)
        load.assert_called_once_with(
            self.cfg, adapter_dir=str(self.adapter), base="org/student"
        )
        self.assertEqual(fake.calls[0][1], {"max_new": 7, "temperature": 0.0})

    def test_ask_without_a_deployment_is_an_error(self):
        with self.assertRaisesRegex(handoff.HandoffError, "no adapter is adopted"):
            handoff.ask(self.cfg, self.conn, "commit-message", "write it")

    def test_commit_message_returns_cleaned_output(self):
        ledger.deploy(self.conn, "commit-message", "run-ready", str(self.adapter))
        fake = FakeRuntime("```\nCommit message: fix: use the cache\n\nbody\n```")
        with patch.object(handoff.runtime, "load", return_value=fake):
            result = handoff.commit_message(self.cfg, self.conn, "diff --git a/x b/x")
        self.assertEqual(result, "fix: use the cache\n\nbody\n")
        self.assertTrue(fake.closed)

    def test_commit_message_skips_empty_diff_or_missing_adapter(self):
        self.assertIsNone(handoff.commit_message(self.cfg, self.conn, "  "))
        self.assertIsNone(handoff.commit_message(self.cfg, self.conn, "diff --git a/x b/x"))


if __name__ == "__main__":
    unittest.main()
