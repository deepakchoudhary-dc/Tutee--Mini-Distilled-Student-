import math
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import trainer  # noqa: E402


class FakeTokenizer:
    """One token per whitespace-separated word."""

    eos_token_id = 2

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return messages[-1]["content"]

    def __call__(self, text, add_special_tokens=False):
        return types.SimpleNamespace(input_ids=list(range(len(text.split()))))


class EncodeTests(unittest.TestCase):
    def test_final_accumulation_window_uses_its_actual_size(self):
        divisors = [trainer.accumulation_divisor(index, 8, 3) for index in range(8)]
        self.assertEqual(divisors, [3, 3, 3, 3, 3, 3, 2, 2])

    def test_step_boundaries_match_the_scheduled_total(self):
        for total in (1, 7, 8, 9, 64, 65):
            for accum in (1, 3, 8):
                steps = sum(
                    1 for index in range(total) if trainer.should_step(index, total, accum)
                )
                self.assertEqual(steps, math.ceil(total / accum))

    def test_long_prompt_keeps_the_instruction(self):
        row = {"instruction": "HEAD " + "word " * 200, "answer": "short answer"}
        ids, labels = trainer.encode(FakeTokenizer(), row, max_seq=64)
        self.assertEqual(len(ids), 64)
        self.assertEqual(ids[0], 0)  # HEAD, not the truncated tail
        self.assertTrue(all(label == -100 for label in labels[: len(ids) - 3]))

    def test_answer_is_shortened_when_it_does_not_fit(self):
        row = {"instruction": "HEAD", "answer": "word " * 200}
        ids, labels = trainer.encode(FakeTokenizer(), row, max_seq=128)
        self.assertLessEqual(len(ids), 128)
        self.assertEqual(labels.count(-100), 1)  # HEAD
        self.assertEqual(ids[-1], 2)  # EOS stays at the end


if __name__ == "__main__":
    unittest.main()
