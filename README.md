# Tutee

A small local model that learns the chores your cloud model keeps doing.

Tutee sits between your coding assistant and the API it already uses. It records the request/answer pairs you already make, groups them by chore, and trains a LoRA adapter for one chore at a time when the machine is idle. You review the adapter against held-out cloud answers before it can handle anything locally. If it disappoints, one command sends that chore back to the cloud.

The name is the idea: the cloud model tutors the local model until the local model can take over.

## How it works

```text
Claude Code / Codex / OpenCode / any compatible CLI / local server
                         |
                         v
                 local capture gateway
                         |
             +-----------+-----------+
             |                       |
     forwarded untouched       normalized text only
             |                       |
             v                       v
        cloud API              SQLite ledger
                                     |
                            topics -> curriculum
                                     |
                              QLoRA adapter
                                     |
                           holdout grade + gate
                                     |
                                adopt / release
```

Every request is still answered by the upstream model until you explicitly adopt an adapter. The gateway only stores text that can become a training pair; tool-call-only turns are ignored.

Tutee trains while the machine is quiet: after a configurable idle period, with low CPU and GPU use, it picks a topic with enough examples, runs the local teacher if one is configured, trains, and grades. It never adopts automatically. Adoption is always your decision.

## What it learns from

Three sources are supported:

- **Any proxied client.** Claude Code, Codex, OpenCode, an SDK, or a local OpenAI-compatible server such as Ollama, LM Studio, or llama.cpp. Point the client at Tutee's OpenAI or Anthropic-compatible URL.
- **Captured cloud answers.** The main teacher. These are real answers to your real chores.
- **An optional local teacher.** A second local model can generate extra practice answers during idle time. Tutee samples a few answers per chore, keeps only the answer closest to the sample consensus, and uses those rows for training only, never for the holdout.

The student is an open-weight causal language model. `model.key = "auto"` picks a size from the detected hardware; you can also choose a catalog entry or any compatible Hugging Face repo.

## Hardware detection

Tutee reads NVIDIA VRAM, system RAM, CPU count, and free disk, then resolves the student size, quantization, sequence window, and LoRA rank. The same install runs on a 4 GB laptop GPU, a 24 GB desktop GPU, or CPU-only (slow, but supported).

| Detected resources | Student | Quantization | Typical use |
|---|---|---|---|
| No CUDA GPU, 8 GB+ RAM | 0.5B | float32 | CPU fallback for tiny chores |
| 4 GB VRAM | 0.5B | 4-bit NF4 | safest laptop setting |
| 6-8 GB VRAM | 1.5B-3B | 4-bit NF4 | better quality |
| 12 GB+ VRAM | 7B | 4-bit NF4 | larger chores and more context |
| 20 GB+ VRAM | 14B-32B | 4-bit NF4 | workstation |

Free disk is part of the decision: Tutee will not suggest a model that does not fit. `tutee model list` shows the recommendation and `tutee doctor` shows the resolved plan.

## Models

| Key | Hugging Face model | Download | 4-bit QLoRA |
|---|---|---:|---:|
| `coder-0.5b` | `Qwen/Qwen2.5-Coder-0.5B-Instruct` | ~1.0 GB | ~3 GB |
| `coder-1.5b` | `Qwen/Qwen2.5-Coder-1.5B-Instruct` | ~3.1 GB | ~4.5 GB |
| `coder-3b` | `Qwen/Qwen2.5-Coder-3B-Instruct` | ~6.2 GB | ~7.5 GB |
| `coder-7b` | `Qwen/Qwen2.5-Coder-7B-Instruct` | ~15.2 GB | ~12 GB |
| `coder-14b` | `Qwen/Qwen2.5-Coder-14B-Instruct` | ~30 GB | ~20 GB |
| `coder-32b` | `Qwen/Qwen2.5-Coder-32B-Instruct` | ~65 GB | ~28 GB |

Use `tutee model use auto` for hardware-aware selection, `tutee model use coder-3b` for a catalog choice, or `tutee model custom org/model` for any compatible causal LM.

## Requirements

| Item | Minimum | Notes |
|---|---|---|
| OS | Windows 10 22H2 or Windows 11, x64 | Windows-native; no WSL required |
| Python | 3.11+ | 3.13 is the tested target |
| RAM | 8 GB | 16 GB comfortable |
| GPU | optional | NVIDIA CUDA is faster; CPU works for the 0.5B model |
| Disk | model size + 5 GB | 20 GB+ recommended |
| Git | 2.40+ | only needed for the commit hook |
| Admin | not required | per-user install and HKCU autostart |

No CUDA Toolkit, Docker, Node, Rust, or WSL is required. PyTorch wheels carry the CUDA runtime; bitsandbytes ships Windows kernels. If `torch` fails to import with a DLL error, install the Microsoft Visual C++ 2015-2022 x64 redistributable.

## Install

The capture core has no third-party runtime dependencies.

```powershell
git clone <your-repo> tutee
cd tutee
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
tutee doctor
```

If PowerShell blocks activation, call the venv Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
```

Or run the bootstrap:

```powershell
.\bootstrap.ps1
```

To keep Tutee state and the model cache inside the project folder, use the included wrapper:

```powershell
.\tutee.ps1 setup --yes
.\tutee.ps1 doctor
```

It sets `TUTEE_HOME`, `HF_HOME`, and `TORCH_HOME` under the repository. The installed `tutee` command still works without it.

### Training stack

`.\bootstrap.ps1 -Ml` installs PyTorch and the ML extras. It uses the CUDA 12.8 build when `nvidia-smi` is on the PATH and the CPU build otherwise. `cu128` supports Turing and has Python 3.13 Windows wheels; a newer driver is backward-compatible. To install by hand:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128  # or .../cpu
pip install -e ".[ml,dev]"
tutee doctor
```

The CUDA build is roughly 2.5 GB; the CPU build is much smaller. `transformers`, `peft`, `accelerate`, `bitsandbytes`, `safetensors`, and `numpy` are small by comparison. `torch` is intentionally not in the `ml` extra so pip does not replace your CUDA build with a CPU wheel.

Tutee pins `transformers<5` on Windows. Transformers 5 enables hub kernels by default, which imports Triton; Triton has no Windows wheel. The 4.x line uses the standard PyTorch kernels.

The first training or inference run downloads the student from Hugging Face. After that it reads from the local cache.

## Quickstart

```powershell
tutee setup --yes
tutee capture start
tutee host link claude
```

Use Claude Code normally. When you have repeated the same chore enough times:

```powershell
tutee report
tutee train commit-message --grade
tutee adopt <run-id> --hook
```

The idle scheduler can do the middle step for you:

```powershell
tutee capture autostart on
tutee idle status
```

After adoption, an empty `git commit` message is filled locally. To stop:

```powershell
tutee release commit-message
```

The hook stays installed but becomes a no-op. Remove it with `tutee hook uninstall`.

## Clients

### Claude Code

```powershell
tutee host link claude
```

This sets `ANTHROPIC_BASE_URL` in `%USERPROFILE%\.claude\settings.json` and keeps a backup. Tutee refuses to overwrite a value it did not write unless you pass `--force`.

### Codex

```powershell
tutee host link codex
```

This sets the root `openai_base_url` in `%USERPROFILE%\.codex\config.toml` to `http://127.0.0.1:7788/openai/v1`. Codex must run natively on Windows and use API-key authentication.

### OpenCode

```powershell
tutee host link opencode-openai
# or, for an Anthropic-protocol provider:
tutee host link opencode-anthropic
```

This writes a `providers.<name>.settings.baseURL` override in `%USERPROFILE%\.config\opencode\opencode.json`. OpenCode keeps its own credentials; Tutee forwards the auth header and never stores it.

For a local or third-party provider, add a custom provider in OpenCode and point it at Tutee:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "tutee-local": {
      "name": "Tutee local capture",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:7788/openai/v1"
      },
      "models": {
        "qwen2.5-coder:7b": {
          "name": "Qwen via Tutee"
        }
      }
    }
  }
}
```

Set the model key to the exact ID your upstream expects. Then point Tutee at that upstream:

```powershell
tutee config set app.upstream_openai http://127.0.0.1:11434
```

Any OpenAI-compatible runtime works the same way: Ollama, LM Studio, llama.cpp, vLLM, or a hosted gateway. The base must not end in `/v1`; Tutee joins `/v1/...` itself. If you do include `/v1`, Tutee avoids duplicating it.

### Any other CLI

`tutee capture start` prints the two compatible URLs:

```text
openai-compatible base:    http://127.0.0.1:7788/openai/v1
anthropic-compatible base: http://127.0.0.1:7788/anthropic
```

Set the client's API base URL to the matching value. The client's API key is forwarded untouched.

## Idle training

The gateway daemon starts a background scheduler when `idle.enabled = true` (the default).

```toml
[idle]
enabled = true
min_idle_minutes = 10
max_cpu = 35
max_gpu = 20
poll_seconds = 60
cooldown_hours = 6
```

A topic is picked when it has enough unique examples for training plus the holdout, is not already deployed, and has no active run. The worker may teach, train, and grade. It never adopts. Results are written to `logs/idle.log` and the normal run directory.

`tutee idle status` shows whether the machine is quiet and which topics are ready. `tutee idle run` runs one check immediately.

### Local teacher

The built-in teacher is off by default. Enable it when you have a second model that fits your machine:

```powershell
tutee config set teacher.enabled true
tutee config set teacher.repo Qwen/Qwen2.5-Coder-7B-Instruct
tutee config set teacher.samples 3
tutee teach commit-message
```

`tutee teach` samples the local teacher several times per captured instruction and keeps the answer closest to the sample consensus. Rows are stored under the Tutee home and are merged into training only. They never enter the holdout, and they are ignored while `teacher.enabled = false`.

## Commands

| Command | Purpose |
|---|---|
| `tutee setup` | write config and create the ledger |
| `tutee doctor` | inspect hardware, packages, ports, client links |
| `tutee capture start\|stop\|status` | detached loopback gateway |
| `tutee capture autostart on\|off` | per-user HKCU login entry |
| `tutee report` | topics, recent captures, runs, deployments |
| `tutee topics list\|rename\|merge\|show` | curate groups |
| `tutee train <topic> [--grade]` | build curriculum and train QLoRA |
| `tutee grade <run>` | compare adapter and base on holdout |
| `tutee adopt <run> [--hook]` | deploy an adapter that passed |
| `tutee release <topic>` | return to cloud handling |
| `tutee ask <topic> "..."` | run one prompt locally |
| `tutee teach <topic>` | add local-teacher practice answers |
| `tutee idle status\|run` | inspect or trigger idle training |
| `tutee records prune\|purge` | retention controls |
| `tutee hook install\|uninstall\|status` | manage the commit hook |
| `tutee model list\|use\|custom` | choose the student |
| `tutee host link\|unlink\|status` | Claude/Codex/OpenCode integration |
| `tutee config show\|path\|set` | inspect or change settings |

## Curriculum and the research it uses

The data path is shaped by recent distillation work, adapted to text-only captures and a single local GPU:

- **Frontier filtering.** Before training, Tutee samples the current student several times per captured chore. Examples the student already reproduces consistently are dropped, so training stays near the student's capability frontier instead of replaying mastered chores.
- **Consensus filtering.** The local teacher samples several answers per instruction and keeps the answer closest to the group consensus. Unstable answers are skipped.
- **Replay.** A slice of an earlier run is added back to the next training set so a new adapter does not forget an old chore.
- **Captured teacher context.** The system prompt and the visible instruction/answer text are stored. Tool-only turns are ignored because they are not useful SFT targets.
- **Compute-aware sizing.** The student size, sequence window, rank, quantization, and idle thresholds follow detected hardware rather than a fixed assumption.
- **Format gate.** A run is adoptable only if it clears lexical match, a margin over the untrained base, format validity, and the teacher's own format rate on the holdout.

The shipped objective is supervised fine-tuning on captured answers. The token-level on-policy objective from the research needs teacher logits and a different compute budget; `fit.strategy = "opd"` is reserved for that path and rejected by this build. Iterative on-policy rounds, an EMA teacher, and skewed-JS token losses are not part of this version.

## How adoption works

A run is adoptable only when all of these hold on the held-out set:

- at least `fit.min_holdout` examples (default 15);
- lexical match at least `gate.min_match` (default 0.55);
- at least `gate.min_margin` better than the untrained base (default 0.03);
- format validity at least `gate.min_format` (default 0.95);
- format does not trail the teacher's own validity by more than 0.03.

The thresholds are visible in `config.toml` and in the run manifest. They are deliberately conservative. A small model will not match a cloud model on every task; the gate keeps the bad ones out, not to claim parity.

## Privacy and security

- The gateway binds `127.0.0.1` only and checks the `Host` header to reduce DNS-rebinding risk.
- API keys and authorization headers are forwarded but never stored. The ledger stores normalized instruction/answer text, not raw headers.
- A best-effort secret scrubber redacts common key formats, private-key blocks, bearer tokens, URL passwords, and sensitive assignments before a row is written. It is a safety net, not a guarantee.
- Capture bodies are capped (`app.capture_limit_kb`); oversized exchanges are forwarded but not stored.
- Retention defaults to 30 days and 20,000 unique captures; the gateway daemon enforces these limits hourly, even when idle training is off. `tutee records prune` applies them immediately. `tutee records purge` deletes captures, local-teacher examples, runs, adapters, and deployments.
- Tutee sends no captured text anywhere. Local inference downloads model weights from Hugging Face on first use, then reads from the cache.
- Generated code is never executed. The commit hook only writes a message into Git's message file.

## Development

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -t . -v
```

The core suite uses only the standard library. It covers config validation, hardware selection, scrubbing, SSE reassembly, topic grouping, ledger migrations, curriculum splits/frontier/replay/teacher merging, the adoption gate, idle selection and job startup, daemon health/stop handling, first-run checks, the gateway (including a fake upstream), client config edits, git hook installation, and the CLI with a fake trainer. One optional smoke test runs the real trainer loop on a tiny CPU model when the ML stack is installed.

## License

MIT. See [LICENSE](LICENSE).
