import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import runtime  # noqa: E402


class RecordingTokenizer:
    def __init__(self):
        self.messages = None
        self.kwargs = None

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        return "PROMPT"

    def __call__(self, prompt, **kwargs):
        self.kwargs = kwargs
        return {"input_ids": [[1, 2, 3]]}


class PromptTests(unittest.TestCase):
    def test_empty_system_message_is_not_sent(self):
        tokenizer = RecordingTokenizer()
        runtime.Runtime(model=None, tokenizer=tokenizer, base="")._prompt("do the thing")
        self.assertEqual([m["role"] for m in tokenizer.messages], ["user"])

    def test_system_message_comes_first(self):
        tokenizer = RecordingTokenizer()
        runtime.Runtime(model=None, tokenizer=tokenizer, base="")._prompt("do it", "be terse")
        self.assertEqual(tokenizer.messages[0], {"role": "system", "content": "be terse"})
        self.assertEqual(tokenizer.messages[-1]["role"], "user")


class EncodeTests(unittest.TestCase):
    def test_tokenizes_like_the_trainer(self):
        tokenizer = RecordingTokenizer()
        encoded = runtime._encode_prompt(tokenizer, "PROMPT", 512)
        self.assertEqual(encoded["input_ids"], [[1, 2, 3]])
        self.assertFalse(tokenizer.kwargs["add_special_tokens"])
        self.assertTrue(tokenizer.kwargs["truncation"])
        self.assertEqual(tokenizer.kwargs["max_length"], 512)


if __name__ == "__main__":
    unittest.main()
