import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import curriculum, ledger, settings, teacher  # noqa: E402
from tutee.util import write_jsonl  # noqa: E402


class CurriculumTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_home = os.environ.get("TUTEE_HOME")
        os.environ["TUTEE_HOME"] = self.temp.name
        self.conn = ledger.connect(Path(self.temp.name) / "ledger.db")
        self.cfg = settings.Config.defaults()
        self.cfg.fit.min_examples = 40
        self.cfg.fit.min_holdout = 15
        self.cfg.fit.frontier = False

    def tearDown(self):
        self.conn.close()
        if self.old_home is None:
            os.environ.pop("TUTEE_HOME", None)
        else:
            os.environ["TUTEE_HOME"] = self.old_home
        self.temp.cleanup()

    def fill(self, count=60):
        for index in range(count):
            ledger.add_capture(
                self.conn,
                source="anthropic",
                instruction=f"Write a commit message for change {index} in module {index}",
                answer=f"feat: add change {index}",
                topic="commit-message",
            )

    def rows(self):
        return curriculum._clean(ledger.captures(self.conn, "commit-message"))

    def test_split_is_stable_and_disjoint(self):
        self.fill()
        train_a, holdout_a = curriculum.split(self.rows(), self.cfg)
        train_b, holdout_b = curriculum.split(self.rows(), self.cfg)
        self.assertEqual([row["id"] for row in train_a], [row["id"] for row in train_b])
        self.assertEqual([row["id"] for row in holdout_a], [row["id"] for row in holdout_b])
        self.assertEqual(len(holdout_a), 15)
        self.assertFalse({row["id"] for row in train_a} & {row["id"] for row in holdout_a})

    def test_too_few_examples(self):
        self.fill(20)
        with self.assertRaises(curriculum.CurriculumError):
            curriculum.split(self.rows(), self.cfg)

    def test_prepare_writes_data(self):
        self.fill()
        plan = curriculum.prepare(
            self.conn,
            self.cfg,
            "commit-message",
            "run-test",
        )
        self.assertEqual(len(plan.train), 45)
        self.assertTrue((plan.directory / "data" / "train.jsonl").exists())
        self.assertTrue((plan.directory / "data" / "holdout.jsonl").exists())
        self.assertTrue((plan.directory / "data" / "manifest.json").exists())
        self.assertEqual(plan.manifest["train"], 45)

    def test_frontier_drops_mastered(self):
        self.fill(60)
        self.cfg.fit.frontier = True
        self.cfg.fit.samples = 2

        def sampler(instruction, system, temperature, max_new):
            for index in range(0, 60, 2):
                if f"change {index} " in instruction:
                    return f"feat: add change {index}"
            return "docs: unrelated"

        plan = curriculum.prepare(
            self.conn,
            self.cfg,
            "commit-message",
            "run-frontier",
            sampler=sampler,
        )
        self.assertGreater(plan.manifest["dropped_mastered"], 0)
        self.assertLess(len(plan.train), 45)
        self.assertTrue(plan.manifest["frontier"])

    def test_replay_adds_only_unknown_example(self):
        self.fill()
        prior = Path(self.temp.name) / "prior"
        (prior / "data").mkdir(parents=True)
        write_jsonl(
            prior / "data" / "train.jsonl",
            [
                {
                    "instruction": "Write a commit message for an old chore",
                    "answer": "chore: old",
                    "system": "",
                    "fingerprint": "replay-only",
                }
            ],
        )
        ledger.new_run(
            self.conn,
            run_id="run-prior",
            topic="commit-message",
            base="base",
            strategy="sft",
            data_dir=prior / "data",
        )
        plan = curriculum.prepare(
            self.conn,
            self.cfg,
            "commit-message",
            "run-next",
        )
        self.assertEqual(plan.manifest["replay_added"], 1)
        self.assertTrue(any(row["fingerprint"] == "replay-only" for row in plan.train))

    def test_teacher_rows_join_training_only(self):
        self.fill()
        self.cfg.teacher.enabled = True
        self.cfg.teacher.repo = "org/teacher"
        teacher.file_for("commit-message").parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(
            teacher.file_for("commit-message"),
            [
                {
                    "instruction": "Write a commit message for the new parser gate",
                    "answer": "feat: add the parser gate",
                    "system": "",
                    "fingerprint": "teacher-only",
                }
            ],
        )
        plan = curriculum.prepare(self.conn, self.cfg, "commit-message", "run-teacher")
        self.assertEqual(plan.manifest["teacher_added"], 1)
        self.assertTrue(any(row["fingerprint"] == "teacher-only" for row in plan.train))
        self.assertFalse(any(row["fingerprint"] == "teacher-only" for row in plan.holdout))

    def test_teacher_never_leaks_into_holdout(self):
        self.fill()
        self.cfg.teacher.enabled = True
        self.cfg.teacher.repo = "org/teacher"
        _train, holdout = curriculum.split(self.rows(), self.cfg)
        leaked = holdout[0]["instruction"]
        teacher.file_for("commit-message").parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(
            teacher.file_for("commit-message"),
            [
                {
                    "instruction": leaked,
                    "answer": "feat: leaked answer",
                    "system": "",
                    "fingerprint": "teacher-leak",
                }
            ],
        )
        plan = curriculum.prepare(self.conn, self.cfg, "commit-message", "run-leak")
        self.assertEqual(plan.manifest["teacher_added"], 0)
        self.assertFalse(any(row["fingerprint"] == "teacher-leak" for row in plan.train))


if __name__ == "__main__":
    unittest.main()
