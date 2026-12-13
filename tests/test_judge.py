import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import judge  # noqa: E402
from tutee.settings import Gate  # noqa: E402


class JudgeTests(unittest.TestCase):
    def test_similarity(self):
        self.assertEqual(judge.similarity("fix: add cache", "fix: add cache"), 1.0)
        self.assertGreater(judge.similarity("feat: add parser", "feat: add a parser"), 0.8)
        self.assertLess(judge.similarity("feat: add parser", "docs: update readme"), 0.3)

    def test_commit_format(self):
        self.assertTrue(judge.format_ok("commit-message", "fix: validate input\n"))
        self.assertFalse(judge.format_ok("commit-message", "wip"))
        self.assertFalse(judge.format_ok("commit-message", "- fix: wrong style\n"))
        self.assertFalse(judge.format_ok("commit-message", "```\nfix: x\n```"))

    def test_code_format(self):
        good = "Use this:\n```python\nvalue = 1\n```"
        bad = "Use this:\n```python\ndef broken(:\n```"
        self.assertTrue(judge.format_ok("bug-fix", good))
        self.assertFalse(judge.format_ok("bug-fix", bad))

    def test_gate(self):
        ok = judge.Scores(n=15, match=0.60, base=0.50, fmt=0.97, teacher_fmt=1.0)
        self.assertEqual(judge.gate(ok, 15, Gate()), [])
        reasons = judge.gate(
            judge.Scores(n=14, match=0.52, base=0.50, fmt=0.90, teacher_fmt=1.0),
            15,
            Gate(),
        )
        self.assertTrue(any("holdout" in reason for reason in reasons))
        self.assertTrue(any("match" in reason for reason in reasons))
        self.assertTrue(any("format" in reason for reason in reasons))

    def test_score_uses_generator(self):
        rows = [{"instruction": "a", "answer": "fix: a", "system": ""}]
        scores, samples = judge.score(rows, "commit-message", lambda _ask, _sys: "fix: a")
        self.assertEqual(scores.match, 1.0)
        self.assertEqual(scores.fmt, 1.0)
        self.assertEqual(samples[0]["match"], 1.0)


if __name__ == "__main__":
    unittest.main()
