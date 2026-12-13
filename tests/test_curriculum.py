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

    def test_unique_prompts_keep_the_split_they_had_before_grouping(self):
        self.fill(75)
        _train, holdout = curriculum.split(self.rows(), self.cfg)
        expected = sorted(
            self.rows(),
            key=lambda row: curriculum.digest(
                f"{self.cfg.fit.seed}:{row['fingerprint']}", 32
            ),
        )[:15]
        self.assertEqual({row["id"] for row in holdout}, {row["id"] for row in expected})

    def test_split_keeps_duplicate_prompts_in_one_partition(self):
        self.fill(60)
        duplicate_instruction = "Write a commit message for change 0 in module 0"
        ledger.add_capture(
            self.conn,
            source="anthropic",
            instruction=duplicate_instruction,
            answer="chore: adjust change 0",
            topic="commit-message",
        )
        train, holdout = curriculum.split(self.rows(), self.cfg)
        train_prompts = {row["instruction"] for row in train}
        holdout_prompts = {row["instruction"] for row in holdout}
        self.assertFalse(train_prompts & holdout_prompts)
        self.assertGreaterEqual(len(train), self.cfg.fit.min_examples)
        self.assertGreaterEqual(len(holdout), self.cfg.fit.min_holdout)

    def test_too_few_examples(self):
        self.fill(20)
        with self.assertRaises(curriculum.CurriculumError):
            curriculum.split(self.rows(), self.cfg)

    def test_split_preserves_configured_training_minimum(self):
        self.fill(54)
        with self.assertRaisesRegex(curriculum.CurriculumError, "need at least 55"):
            curriculum.split(self.rows(), self.cfg)

        ledger.add_capture(
            self.conn,
            source="anthropic",
            instruction="Write a commit message for change 54 in module 54",
            answer="feat: add change 54",
            topic="commit-message",
        )
        train, holdout = curriculum.split(self.rows(), self.cfg)
        self.assertEqual(len(train), 40)
        self.assertEqual(len(holdout), 15)

    def test_frontier_requires_ten_training_rows(self):
        self.fill(60)
        self.cfg.fit.frontier = True
        rows = self.rows()
        initial_train, _ = curriculum.split(rows, self.cfg)
        keep = {row["instruction"] for row in initial_train[:5]}
        answers = {row["instruction"]: row["answer"] for row in rows}

        def sampler(instruction, system, temperature, max_new):
            return "unrelated answer" if instruction in keep else answers[instruction]

        with self.assertRaisesRegex(curriculum.CurriculumError, "fewer than 10"):
            curriculum.prepare(
                self.conn,
                self.cfg,
                "commit-message",
                "run-under-minimum",
                sampler=sampler,
            )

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

    def test_replay_cannot_reintroduce_a_holdout_prompt(self):
        self.fill()
        _train, holdout = curriculum.split(self.rows(), self.cfg)
        held_out = holdout[0]
        prior = Path(self.temp.name) / "prior-leak"
        (prior / "data").mkdir(parents=True)
        write_jsonl(
            prior / "data" / "train.jsonl",
            [
                {
                    "instruction": held_out["instruction"],
                    "answer": "different reference answer",
                    "system": held_out["system"],
                    "fingerprint": "same-prompt-different-answer",
                }
            ],
        )
        ledger.new_run(
            self.conn,
            run_id="run-prior-leak",
            topic="commit-message",
            base="base",
            strategy="sft",
            data_dir=prior / "data",
        )

        plan = curriculum.prepare(self.conn, self.cfg, "commit-message", "run-no-leak")
        self.assertEqual(plan.manifest["replay_added"], 0)
        self.assertFalse(
            any(row["fingerprint"] == "same-prompt-different-answer" for row in plan.train)
        )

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
