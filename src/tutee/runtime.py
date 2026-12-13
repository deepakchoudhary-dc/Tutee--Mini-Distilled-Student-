"""Lazy local inference. Nothing here is imported until a model is needed."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path

from . import models
from .settings import Config


class RuntimeUnavailable(RuntimeError):
    pass


def missing_packages() -> list[str]:
    import importlib.util

    missing = [
        name
        for name in ("torch", "transformers", "peft")
        if importlib.util.find_spec(name) is None
    ]
    return missing


def gpu_report() -> tuple[bool, str]:
    try:
        import torch
    except ImportError:
        return False, "torch is not installed"
    if not torch.cuda.is_available():
        return False, "CUDA is not available to torch"
    name = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    return True, f"{name} ({total:.1f} GB)"


def _encode_prompt(tokenizer, prompt: str, limit: int):
    # The chat template already carries the special tokens; adding them again
    # would duplicate BOS on tokenizers that define one.
    return tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=limit,
    )


@dataclass
class Runtime:
    model: object
    tokenizer: object
    base: str
    adapter: str = ""
    device: str = "cuda"
    max_length: int = 768

    @classmethod
    def load(
        cls,
        cfg: Config,
        *,
        adapter_dir: str | Path | None = None,
        base: str | None = None,
        repo: str | None = None,
        quant: str | None = None,
        dtype_name: str | None = None,
        max_seq: int | None = None,
    ) -> Runtime:
        missing = missing_packages()
        if missing:
            raise RuntimeUnavailable(
                "missing Python packages: "
                + ", ".join(missing)
                + ". Install the training stack first (see README)."
            )
        resolved = models.effective(cfg)
        use_quant = quant or resolved.quant
        if use_quant == "nf4":
            import importlib.util

            if importlib.util.find_spec("bitsandbytes") is None:
                raise RuntimeUnavailable(
                    "bitsandbytes is missing; install it or set model.quant='none'"
                )
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_repo = repo or base or resolved.repo
        use_cuda = torch.cuda.is_available()
        if use_quant == "nf4" and not use_cuda:
            raise RuntimeUnavailable(
                "4-bit loading needs an NVIDIA GPU with CUDA; use model.quant='none' "
                "for a slow CPU fallback"
            )
        dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[dtype_name or resolved.dtype]
        if not use_cuda and dtype == torch.float16:
            dtype = torch.float32
        kwargs = {"device_map": {"": 0} if use_cuda else "cpu", "torch_dtype": dtype}
        if use_quant == "nf4":
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        tokenizer = AutoTokenizer.from_pretrained(model_repo, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        # Inference keeps the start of a long prompt: the instruction lives there.
        tokenizer.truncation_side = "right"
        model = AutoModelForCausalLM.from_pretrained(model_repo, **kwargs)
        model.eval()
        adapter = str(adapter_dir or "")
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
            model.eval()
        return cls(
            model=model,
            tokenizer=tokenizer,
            base=model_repo,
            adapter=adapter,
            device="cuda" if use_cuda else "cpu",
            max_length=max_seq or resolved.max_seq,
        )

    def _prompt(self, instruction: str, system: str = "") -> str:
        messages = []
        if system.strip():
            messages.append({"role": "system", "content": system.strip()})
        messages.append({"role": "user", "content": instruction.strip()})
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def generate(
        self,
        instruction: str,
        system: str = "",
        *,
        max_new: int = 384,
        temperature: float = 0.0,
    ) -> str:
        import torch

        prompt = self._prompt(instruction, system)
        limit = max(64, self.max_length - max_new)
        encoded = _encode_prompt(self.tokenizer, prompt, limit)
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        sample = temperature > 0
        kwargs = {
            "max_new_tokens": max_new,
            "do_sample": sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if sample:
            kwargs.update({"temperature": temperature, "top_p": 0.95})
        with torch.inference_mode():
            output = self.model.generate(**encoded, **kwargs)
        new_tokens = output[0][encoded["input_ids"].shape[1] :]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return text.strip()

    def close(self) -> None:
        self.model = None
        self.tokenizer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    @property
    def max_seq(self) -> int:
        return self.max_length


def load(cfg: Config, adapter_dir: str | Path | None = None, base: str | None = None) -> Runtime:
    return Runtime.load(cfg, adapter_dir=adapter_dir, base=base)


class Sampler:
    """Callable adapter used by the curriculum frontier check."""

    def __init__(self, cfg: Config, adapter_dir: str | Path | None = None) -> None:
        self.cfg = cfg
        self.adapter_dir = adapter_dir
        self.runtime: Runtime | None = None

    def __call__(
        self,
        instruction: str,
        system: str,
        temperature: float,
        max_new: int,
    ) -> str:
        if self.runtime is None:
            self.runtime = Runtime.load(self.cfg, adapter_dir=self.adapter_dir)
        return self.runtime.generate(
            instruction,
            system,
            max_new=max_new,
            temperature=temperature,
        )

    def close(self) -> None:
        if self.runtime is not None:
            self.runtime.close()
            self.runtime = None
