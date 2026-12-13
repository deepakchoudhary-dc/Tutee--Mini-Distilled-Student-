import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import ledger  # noqa: E402


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = Path(self.temp.name) / "ledger.db"
        self.conn = ledger.connect(self.db)

    def tearDown(self):
        self.conn.close()
        self.temp.cleanup()

    def add(self, instruction="Write a commit message for this diff", answer="fix: x"):
        ledger.ensure_topic(self.conn, "commit-message", "Commit Message")
        return ledger.add_capture(
            self.conn,
            source="anthropic",
            instruction=instruction,
            answer=answer,
            topic="commit-message",
            client="claude-code",
            model="claude",
            tokens_in=3,
            tokens_out=4,
        )

    def test_add_and_dedup(self):
        first = self.add()
        second = self.add()
        self.assertEqual(first, second)
        self.conn.close()
        self.conn = ledger.connect(self.db)
        third = self.add()
        self.assertEqual(third, first)
        rows = ledger.captures(self.conn)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["seen"], 3)
        self.assertEqual(ledger.stats(self.conn)["requests"], 3)

    def test_topics_and_rename(self):
        self.add()
        rows = ledger.topics(self.conn)
        self.assertEqual(rows[0]["slug"], "commit-message")
        self.assertEqual(rows[0]["captures"], 1)
        self.assertTrue(ledger.rename_topic(self.conn, "commit-message", "Commits"))
        self.assertEqual(ledger.topics(self.conn)[0]["label"], "Commits")

    def test_merge(self):
        self.add()
        ledger.ensure_topic(self.conn, "other", "Other")
        ledger.merge_topics(self.conn, "commit-message", "other")
        self.assertEqual(ledger.stats(self.conn)["unique"], 1)
        self.assertFalse(any(row["slug"] == "commit-message" for row in ledger.topics(self.conn)))

    def test_prune_and_purge(self):
        self.add()
        old, overflow = ledger.prune(self.conn, 0, 0)
        self.assertEqual((old, overflow), (0, 0))
        counts = ledger.purge(self.conn)
        self.assertEqual(counts["captures"], 1)
        self.assertEqual(ledger.stats(self.conn)["unique"], 0)

    def test_prune_aged_capture(self):
        self.add(instruction="Write a commit message for an old change")
        self.conn.execute(
            "UPDATE captures SET last_seen = '2020-01-01T00:00:00+00:00'"
        )
        self.conn.commit()
        old, overflow = ledger.prune(self.conn, 1, 0)
        self.assertEqual((old, overflow), (1, 0))
        self.assertEqual(ledger.stats(self.conn)["unique"], 0)

    def test_runs_and_deployments(self):
        run_id = ledger.make_run_id("commit-message")
        self.assertNotIn("+", run_id)
        ledger.new_run(
            self.conn,
            run_id=run_id,
            topic="commit-message",
            base="base",
            strategy="sft",
            data_dir=Path(self.temp.name) / run_id / "data",
            manifest={"x": 1},
        )
        ledger.update_run(self.conn, run_id, status="ready", metrics={"scores": {"match": 0.7}})
        run = ledger.get_run(self.conn, run_id)
        self.assertEqual(run["status"], "ready")
        self.assertEqual(run["metrics"]["scores"]["match"], 0.7)
        ledger.deploy(self.conn, "commit-message", run_id, "adapter")
        self.assertEqual(ledger.deployment(self.conn, "commit-message")["run_id"], run_id)
        self.assertEqual(len(ledger.deployments(self.conn)), 1)
        self.assertTrue(ledger.release(self.conn, "commit-message"))
        self.assertIsNone(ledger.deployment(self.conn, "commit-message"))

    def test_meta(self):
        self.assertEqual(ledger.get_meta(self.conn, "k", "fallback"), "fallback")
        ledger.set_meta(self.conn, "k", "v")
        self.assertEqual(ledger.get_meta(self.conn, "k"), "v")


if __name__ == "__main__":
    unittest.main()
