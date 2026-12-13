import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import handoff, intake  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
