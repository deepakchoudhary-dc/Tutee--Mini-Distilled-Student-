import contextlib
import io
import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import cli, ledger  # noqa: E402


class CliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_home = os.environ.get("TUTEE_HOME")
        self.old_trainer = os.environ.get("TUTEE_TRAINER")
        os.environ["TUTEE_HOME"] = self.temp.name
        os.environ.pop("TUTEE_TRAINER", None)

    def tearDown(self):
        logger = logging.getLogger("tutee")
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)
        if self.old_home is None:
            os.environ.pop("TUTEE_HOME", None)
        else:
            os.environ["TUTEE_HOME"] = self.old_home
        if self.old_trainer is None:
            os.environ.pop("TUTEE_TRAINER", None)
        else:
            os.environ["TUTEE_TRAINER"] = self.old_trainer
        self.temp.cleanup()

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def fill(self, count=45):
        conn = ledger.connect()
        try:
            ledger.ensure_topic(conn, "commit-message", "Commit Message")
            for index in range(count):
                ledger.add_capture(
                    conn,
                    source="anthropic",
                    instruction=f"Write a commit message for change {index} in module {index}",
                    answer=f"feat: add change {index}",
                    topic="commit-message",
                )
        finally:
            conn.close()

    def test_setup_report_and_status(self):
        code, out, _err = self.run_cli("setup", "--yes")
        self.assertEqual(code, 0)
        self.assertIn("config written", out)
        code, out, _err = self.run_cli("report")
        self.assertEqual(code, 0)
        self.assertIn("captures: 0", out)
        code, out, _err = self.run_cli("capture", "status")
        self.assertEqual(code, 0)
        self.assertIn("stopped", out)
        code, out, _err = self.run_cli("config", "show")
        self.assertEqual(code, 0)
        self.assertIn("[fit]", out)
        code, out, _err = self.run_cli("model", "list")
        self.assertEqual(code, 0)
        self.assertIn("coder-0.5b", out)
        code, out, _err = self.run_cli("model", "custom", "org/coder")
        self.assertEqual(code, 0)
        self.assertIn("org/coder", out)
        code, out, _err = self.run_cli("model", "use", "auto")
        self.assertEqual(code, 0)
        self.assertIn("model set to", out)

    def test_config_set_and_idle_status(self):
        self.assertEqual(self.run_cli("setup", "--yes")[0], 0)
        code, out, _err = self.run_cli("config", "set", "idle.min_idle_minutes", "1")
        self.assertEqual(code, 0)
        self.assertIn("idle.min_idle_minutes = 1", out)
        code, out, _err = self.run_cli("config", "set", "app.port", "89")
        self.assertEqual(code, 1)
        self.assertIn("between 1024 and 65535", _err)
        code, out, _err = self.run_cli("idle", "status")
        self.assertEqual(code, 0)
        self.assertIn("idle training: on", out)
        self.assertIn("machine:", out)

    def test_train_dry_run_and_fake_trainer(self):
        self.assertEqual(self.run_cli("setup", "--yes")[0], 0)
        self.fill(60)
        code, out, err = self.run_cli("train", "commit-message", "--dry-run", "--no-frontier")
        self.assertEqual(code, 0, err)
        self.assertIn("dry run", out)
        conn = ledger.connect()
        try:
            planned = ledger.runs(conn)
        finally:
            conn.close()
        self.assertEqual(planned[0]["status"], "planned")

        fake = Path(self.temp.name) / "fake_trainer.py"
        fake.write_text(
            "import json, sys\n"
            "from pathlib import Path\n"
            "job = json.loads(Path(sys.argv[1]).read_text())\n"
            "adapter = Path(job['adapter_dir'])\n"
            "adapter.mkdir(parents=True, exist_ok=True)\n"
            "(adapter / 'adapter_config.json').write_text('{}')\n"
            "print('fake trainer ok')\n",
            encoding="utf-8",
        )
        os.environ["TUTEE_TRAINER"] = f'"{sys.executable}" "{fake}"'
        code, out, err = self.run_cli("train", "commit-message", "--no-frontier")
        self.assertEqual(code, 0, err)
        self.assertIn("trained:", out)
        conn = ledger.connect()
        try:
            runs = ledger.runs(conn)
        finally:
            conn.close()
        trained = [run for run in runs if run["status"] == "trained"]
        self.assertEqual(len(trained), 1)
        self.assertTrue((Path(trained[0]["data_dir"]).parent / "adapter").exists())
        code, _out, err = self.run_cli("adopt", trained[0]["id"])
        self.assertEqual(code, 1)
        self.assertIn("not adoptable", err)
        code, out, _err = self.run_cli("report")
        self.assertEqual(code, 0)
        self.assertIn("trained", out)

    def test_records_prune_and_purge(self):
        self.assertEqual(self.run_cli("setup", "--yes")[0], 0)
        self.fill(10)
        code, out, _err = self.run_cli("records", "prune", "--days", "0", "--max", "0")
        self.assertEqual(code, 0)
        self.assertIn("remaining: 10", out)
        teacher_file = Path(self.temp.name) / "teacher" / "commit-message.jsonl"
        teacher_file.parent.mkdir(parents=True, exist_ok=True)
        teacher_file.write_text('{"answer":"local practice data"}\n', encoding="utf-8")
        code, out, _err = self.run_cli("records", "purge", "--yes")
        self.assertEqual(code, 0)
        self.assertIn("purged", out)
        self.assertFalse(teacher_file.exists())


if __name__ == "__main__":
    unittest.main()
