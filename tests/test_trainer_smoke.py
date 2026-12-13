"""End-to-end training on a tiny CPU model, only when the ML stack is installed.

The unit tests cover encoding and step arithmetic; this one proves the loop,
LoRA wiring, optimizer choice, and adapter saving still work together.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import trainer  # noqa: E402

try:
    import torch  # noqa: F401
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    HAS_ML = True
except ImportError:  # pragma: no cover - depends on the local install
    HAS_ML = False

INSTRUCTION = "Write a commit message for the staged changes below. diff --git a/x b/x"
ANSWERS = [
    "fix: guard the parser",
    "docs: explain the retry",
    "test: cover the proxy",
    "feat: add the cache",
    "refactor: split the client",
    "chore: bump the pin",
    "ci: run on windows",
    "perf: skip the copy",
]


def build_model(root: Path) -> Path:
    words = sorted({word for text in ANSWERS + [INSTRUCTION] for word in text.split()})
    vocab = {"<unk>": 0, "<pad>": 1, "</s>": 2, "<s>": 3}
    for word in words:
        vocab.setdefault(word, len(vocab))
    raw = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="</s>",
        bos_token="<s>",
        model_max_length=128,
    )
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['role'] }}: "
        "{{ message['content'] }}\n{% endfor %}"
        "{% if add_generation_prompt %}assistant: {% endif %}"
    )
    directory = root / "model"
    LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(vocab),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=128,
        )
    ).save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    return directory


@unittest.skipUnless(HAS_ML, "ML stack is not installed")
class CpuTrainingTests(unittest.TestCase):
    def test_training_loop_saves_an_adapter(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = build_model(root)
            data = root / "data"
            data.mkdir()
            with (data / "train.jsonl").open("w", encoding="utf-8") as handle:
                for answer in ANSWERS:
                    handle.write(
                        json.dumps(
                            {"instruction": INSTRUCTION, "answer": answer, "system": ""}
                        )
                        + "\n"
                    )
            job = {
                "base": str(base),
                "data_dir": str(data),
                "adapter_dir": str(root / "run" / "adapter"),
                "epochs": 1,
                "batch": 1,
                "accum": 3,
                "max_seq": 64,
                "rank": 2,
                "alpha": 4,
                "dropout": 0.0,
                "lr": 0.0002,
                "seed": 17,
                "dtype": "float32",
                "quant": "none",
            }
            job_path = root / "job.json"
            job_path.write_text(json.dumps(job), encoding="utf-8")

            with patch("torch.cuda.is_available", return_value=False):
                code = trainer.main(str(job_path))

            self.assertEqual(code, 0)
            summary = json.loads((root / "run" / "train_summary.json").read_text("utf-8"))
            self.assertEqual(summary["examples"], len(ANSWERS))
            self.assertEqual(summary["optimizer_steps"], 3)  # ceil(8 / 3)
            self.assertEqual(summary["device"], "cpu")
            self.assertTrue((root / "run" / "adapter" / "adapter_model.safetensors").exists())


if __name__ == "__main__":
    unittest.main()
