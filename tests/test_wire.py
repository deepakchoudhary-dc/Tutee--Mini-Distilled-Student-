import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import wire  # noqa: E402


class WireTests(unittest.TestCase):
    def test_multiline_sse_data(self):
        text = 'event: x\ndata: {"a":\ndata: 1}\n\ndata: [DONE]\n\n'
        self.assertEqual(wire.parse_sse(text), [{"a": 1}])

    def test_anthropic_stream(self):
        events = [
            {"type": "message_start", "message": {"model": "claude", "usage": {"input_tokens": 9}}},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "feat: "},
            },
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "tool_use", "id": "t", "name": "Read", "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": '{"path": "a.py"}'},
            },
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use"},
                "usage": {"output_tokens": 5},
            },
        ]
        body = "".join(f"event: x\ndata: {json.dumps(event)}\n\n" for event in events)
        answer = wire.answer_from_sse("anthropic", body)
        self.assertEqual(answer.text, "feat: ")
        self.assertEqual(answer.tools, ["Read"])
        self.assertEqual(answer.stop, "tool_use")
        self.assertEqual(answer.tokens_in, 9)
        self.assertEqual(answer.tokens_out, 5)

    def test_openai_chat_stream(self):
        events = [
            {"model": "gpt", "choices": [{"delta": {"content": "fix: "}}]},
            {"model": "gpt", "choices": [{"delta": {"content": "add"}, "finish_reason": "stop"}]},
            {"usage": {"prompt_tokens": 3, "completion_tokens": 2}},
        ]
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
        answer = wire.answer_from_sse("openai", body)
        self.assertEqual(answer.text, "fix: add")
        self.assertEqual(answer.stop, "stop")
        self.assertEqual(answer.tokens_in, 3)
        self.assertEqual(answer.tokens_out, 2)

    def test_openai_responses_stream(self):
        events = [
            {"type": "response.output_text.delta", "delta": "feat: "},
            {
                "type": "response.completed",
                "response": {
                    "model": "gpt",
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": "feat: add"}],
                        }
                    ],
                    "usage": {"input_tokens": 4, "output_tokens": 2},
                },
            },
        ]
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        answer = wire.answer_from_sse("openai", body)
        self.assertEqual(answer.text, "feat: add")
        self.assertEqual(answer.tokens_in, 4)

    def test_request_skips_tool_result(self):
        body = {
            "model": "claude",
            "system": [{"type": "text", "text": "Be concise."}],
            "messages": [
                {"role": "user", "content": "Explain the parser"},
                {"role": "assistant", "content": "It parses."},
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "content": "file contents"}],
                },
            ],
        }
        view = wire.extract_request("anthropic", body)
        self.assertEqual(view.instruction, "Explain the parser")
        self.assertEqual(view.system, "Be concise.")
        self.assertEqual(view.meta["turns"], 3)

    def test_openai_responses_request(self):
        body = {
            "model": "gpt",
            "instructions": "Be terse.",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Explain x"}],
                }
            ],
        }
        view = wire.extract_request("openai", body)
        self.assertEqual(view.instruction, "Explain x")
        self.assertEqual(view.system, "Be terse.")

    def test_json_answers(self):
        chat = {
            "model": "gpt",
            "choices": [
                {
                    "message": {
                        "content": "hello",
                        "tool_calls": [{"function": {"name": "Read"}}],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2},
        }
        answer = wire.answer_from_json("openai", chat)
        self.assertEqual(answer.text, "hello")
        self.assertEqual(answer.tools, ["Read"])
        self.assertEqual(answer.tokens_out, 2)

        responses = {
            "model": "gpt",
            "output": [
                {"type": "message", "content": [{"type": "output_text", "text": "hi"}]}
            ],
            "usage": {"input_tokens": 2, "output_tokens": 1},
        }
        answer = wire.answer_from_json("openai", responses)
        self.assertEqual(answer.text, "hi")
        self.assertEqual(answer.tokens_in, 2)


if __name__ == "__main__":
    unittest.main()
