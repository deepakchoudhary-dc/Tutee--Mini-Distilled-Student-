import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import teacher  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
