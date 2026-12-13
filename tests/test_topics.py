import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import topics  # noqa: E402


class TopicTests(unittest.TestCase):
    def test_intents(self):
        self.assertEqual(topics.classify("Write a commit message for this diff"), "commit-message")
        self.assertEqual(topics.classify("Fix the failing parser test"), "test-writing")
        self.assertEqual(topics.classify("Review this patch for a race condition"), "code-review")
        self.assertEqual(topics.classify("Explain this function to me"), "code-explain")
        self.assertEqual(topics.classify("Refactor this module"), "refactor")
        self.assertEqual(topics.classify("Write a PowerShell script for backups"), "shell")

    def test_commit_wins_over_bug(self):
        self.assertEqual(
            topics.classify("Write a commit message for the bug fix"),
            "commit-message",
        )

    def test_signature_drops_noise(self):
        sig = topics.signature("Please explain the parser cache in `parse_all()`.")
        self.assertIn("explain", sig)
        self.assertIn("parser", sig)
        self.assertNotIn("please", sig)
        self.assertNotIn("parse_all", sig)

    def test_similar_unknown_texts_group(self):
        first = "Draft a polite status update about the weekly release train"
        second = "Draft a polite weekly status update for the release train"
        one = topics.signature(first)
        two = topics.signature(second)
        self.assertGreater(topics.jaccard(one, two), 0.3)
        slug = topics.new_slug(first)
        known = {slug: one}
        self.assertEqual(topics.pick(two, known), slug)

    def test_route_new_group(self):
        slug, label = topics.route("Summarize customer interview notes about onboarding", {})
        self.assertTrue(slug.startswith("misc-"))
        self.assertTrue(label.startswith("Misc:"))
        again, _ = topics.route(
            "Summarize customer interview notes about onboarding",
            {slug: topics.signature("Summarize customer interview notes about onboarding")},
        )
        self.assertEqual(again, slug)


if __name__ == "__main__":
    unittest.main()
