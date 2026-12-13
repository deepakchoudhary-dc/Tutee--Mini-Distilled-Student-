"""QLoRA trainer, kept in a subprocess so a CUDA crash cannot kill the CLI.

This is deliberately a small training loop instead of a framework. It masks the
prompt tokens, trains only the answer, uses paged 8-bit AdamW, and keeps the
sequence window small enough for a 4 GB card.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any


def log(message: str) -> None:
    print(message, flush=True)


def _read(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _messages(row: dict[str, Any]) -> list[dict[str, str]]:
    messages = []
    system = (row.get("system") or "").strip()
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": row["instruction"].strip()})
    return messages


def encode(tokenizer, row: dict[str, Any], max_seq: int) -> tuple[list[int], list[int]]:
    prompt = tokenizer.apply_chat_template(
        _messages(row), tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    answer_ids = tokenizer(row["answer"].strip(), add_special_tokens=False).input_ids
    eos = tokenizer.eos_token_id
    if eos is not None:
        answer_ids = answer_ids + [eos]
    if len(answer_ids) > max_seq - 64:
        answer_ids = answer_ids[: max_seq - 65] + ([eos] if eos is not None else [])
    budget = max(32, max_seq - len(answer_ids))
    if len(prompt_ids) > budget:
        # Keep the instruction head: generation truncates from the right too.
        prompt_ids = prompt_ids[:budget]
    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids
    return input_ids, labels


def accumulation_divisor(batch_index: int, total_batches: int, accum: int) -> int:
    window_start = batch_index // accum * accum
    return min(accum, total_batches - window_start)


def should_step(batch_index: int, total_batches: int, accum: int) -> bool:
    return (batch_index + 1) % accum == 0 or batch_index + 1 == total_batches


def batch(tensors, pad_id: int):
    import torch

    width = max(len(item[0]) for item in tensors)
    input_ids, labels, masks = [], [], []
    for ids, target in tensors:
        pad = width - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        labels.append(target + [-100] * pad)
        masks.append([1] * len(ids) + [0] * pad)
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(masks, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


def main(job_path: str) -> int:
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        log(f"error: training dependencies are missing: {exc}")
        log(
            "install them with: pip install torch "
            "--index-url https://download.pytorch.org/whl/cu128"
        )
        log('then: pip install -e ".[ml]"')
        return 3

    if job.get("strategy", "sft") != "sft":
        log(
            "error: strategy 'opd' is not enabled in this build. "
            "Use 'sft'; the curriculum already applies the frontier/replay findings."
        )
        return 4

    seed = int(job.get("seed", 17))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    base = job["base"]
    data_dir = Path(job["data_dir"])
    adapter_dir = Path(job["adapter_dir"])
    adapter_dir.mkdir(parents=True, exist_ok=True)
    rows = _read(data_dir / "train.jsonl")
    if not rows:
        log("error: training file is empty")
        return 5

    use_cuda = torch.cuda.is_available()
    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[job.get("dtype", "float16")]
    if not use_cuda and dtype == torch.float16:
        dtype = torch.float32
    quant = job.get("quant", "nf4")
    log(f"loading {base} on {'cuda' if use_cuda else 'cpu'} ({quant})")
    kwargs: dict[str, Any] = {"torch_dtype": dtype}
    if quant == "nf4":
        if not use_cuda:
            log("error: nf4 needs CUDA; set model.quant='none' to try CPU")
            return 6
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        kwargs["device_map"] = {"": 0}
    elif use_cuda:
        kwargs["device_map"] = {"": 0}
    tokenizer = AutoTokenizer.from_pretrained(base, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    model = AutoModelForCausalLM.from_pretrained(base, **kwargs)
    model.config.use_cache = False
    if quant == "nf4":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    elif hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora = LoraConfig(
        r=int(job.get("rank", 16)),
        lora_alpha=int(job.get("alpha", 32)),
        lora_dropout=float(job.get("dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora)
    model.train()
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()

    max_seq = int(job.get("max_seq", 768))
    tensors = []
    skipped = 0
    for row in rows:
        ids, labels = encode(tokenizer, row, max_seq)
        if len(ids) < 8 or all(label == -100 for label in labels):
            skipped += 1
            continue
        tensors.append((ids, labels))
    if skipped:
        log(f"skipped {skipped} examples that did not fit")
    if not tensors:
        log("error: no examples survived tokenization")
        return 7

    trainable = [p for p in model.parameters() if p.requires_grad]
    lr = float(job.get("lr", 2e-4))
    optimizer = torch.optim.AdamW(trainable, lr=lr)
    if use_cuda:
        # The 8-bit optimizer needs the CUDA kernels; on CPU it raises at step one.
        try:
            import bitsandbytes as bnb

            optimizer = bnb.optim.PagedAdamW8bit(trainable, lr=lr)
        except (ImportError, AttributeError):
            pass

    epochs = int(job.get("epochs", 2))
    batch_size = int(job.get("batch", 1))
    accum = int(job.get("accum", 8))
    steps_per_epoch = max(1, math.ceil(len(tensors) / max(1, batch_size)))
    total_steps = max(1, math.ceil(steps_per_epoch / accum) * epochs)
    warmup = max(1, int(total_steps * 0.05))

    def schedule(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        span = max(1, total_steps - warmup)
        progress = min(1.0, (step - warmup) / span)
        return max(0.05, 0.5 * (1 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and dtype == torch.float16)
    pad_id = tokenizer.pad_token_id or 0
    rng = random.Random(seed)
    started = time.time()
    optimizer_step = 0
    last_loss = 0.0
    log(
        f"training {len(tensors)} examples, {epochs} epoch(s), "
        f"batch {batch_size}, accum {accum}, max_seq {max_seq}"
    )
    try:
        for _ in range(epochs):
            order = list(range(len(tensors)))
            rng.shuffle(order)
            for batch_index, start in enumerate(range(0, len(order), batch_size)):
                chunk = [tensors[index] for index in order[start : start + batch_size]]
                input_ids, attention, labels = batch(chunk, pad_id)
                if use_cuda:
                    input_ids = input_ids.cuda()
                    attention = attention.cuda()
                    labels = labels.cuda()
                with torch.autocast(
                    "cuda", dtype=dtype, enabled=use_cuda and dtype != torch.float32
                ):
                    output = model(
                        input_ids=input_ids,
                        attention_mask=attention,
                        labels=labels,
                    )
                    loss = output.loss
                divisor = accumulation_divisor(batch_index, steps_per_epoch, accum)
                scaler.scale(loss / divisor).backward()
                last_loss = float(loss.detach().cpu())
                if should_step(batch_index, steps_per_epoch, accum):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    # A skipped step (inf/nan) must not advance the schedule.
                    if scaler.get_scale() >= scale_before:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_step += 1
                    if optimizer_step % 5 == 0 or optimizer_step == total_steps:
                        elapsed = time.time() - started
                        log(
                            f"step {optimizer_step}/{total_steps} "
                            f"loss {last_loss:.4f} elapsed {elapsed:.1f}s"
                        )
    except torch.cuda.OutOfMemoryError:
        log(
            "error: CUDA ran out of memory. Try model coder-0.5b, "
            "model.max_seq=512, fit.batch=1, or fit.rank=8."
        )
        return 8
    except KeyboardInterrupt:
        log("interrupted; saving the current adapter")
    finally:
        if use_cuda:
            torch.cuda.empty_cache()

    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    summary = {
        "base": base,
        "examples": len(tensors),
        "skipped": skipped,
        "epochs": epochs,
        "optimizer_steps": optimizer_step,
        "final_loss": last_loss,
        "seconds": round(time.time() - started, 1),
        "device": "cuda" if use_cuda else "cpu",
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if use_cuda else None,
    }
    (adapter_dir.parent / "train_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    log(f"saved adapter to {adapter_dir}")
    log(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "job.json"))
