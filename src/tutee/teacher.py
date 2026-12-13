"""Optional local teacher that adds practice answers during idle time.

The cloud answers are the primary teacher. This module exists for machines with
enough resources to run a second, usually larger, local model: it samples a few
answers per captured chore, keeps only the answer closest to the sample
consensus, and stores it outside the ledger. Teacher rows are added to training
only, never to the holdout, so grading stays honest.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import hardware, judge, ledger, models, paths, runtime
from .settings import Config
from .util import digest, now, read_jsonl, write_jsonl


class TeacherError(ValueError):
    pass


def file_for(topic: str) -> Path:
    return paths.teacher_dir() / f"{topic}.jsonl"


def load(topic: str) -> list[dict[str, Any]]:
    return read_jsonl(file_for(topic))


def _settings(cfg: Config) -> tuple[str, str, str, int]:
    repo = models.teacher_repo(cfg)
    if not repo:
        raise TeacherError("teacher is enabled but teacher.repo is empty")
    profile = hardware.detect()
    if profile.has_cuda:
        return repo, cfg.model.quant, cfg.model.dtype, cfg.model.max_seq
    return repo, "none", "float32", min(cfg.model.max_seq, 512)


def _pick(samples: list[str]) -> str | None:
    if not samples:
        return None
    if len(samples) == 1:
        return samples[0]
    best, best_score = None, -1.0
    for candidate in samples:
        score = sum(judge.similarity(candidate, other) for other in samples) / len(samples)
        if score > best_score:
            best, best_score = candidate, score
    # Without agreement there is no consensus to learn from.
    return best if best_score >= 0.55 else None


def augment(
    conn,
    cfg: Config,
    topic: str,
    *,
    progress=None,
    limit: int = 200,
) -> dict[str, Any]:
    if not cfg.teacher.enabled:
        raise TeacherError("teacher is disabled; set teacher.enabled = true first")
    captures = ledger.captures(conn, topic)
    if not captures:
        raise TeacherError(f"no captures for topic '{topic}'")
    existing = load(topic)
    done = {row.get("instruction_key") for row in existing}
    pending = [
        row
        for row in captures
        if digest(topic + "\x00" + row["instruction"], 24) not in done
    ][:limit]
    if not pending:
        return {"added": 0, "skipped": 0, "file": str(file_for(topic))}

    repo, quant, dtype, max_seq = _settings(cfg)
    model = runtime.load(
        cfg,
        repo=repo,
        quant=quant,
        dtype_name=dtype,
        max_seq=min(max_seq, 1024),
    )
    added: list[dict[str, Any]] = []
    skipped = 0
    try:
        for index, row in enumerate(pending, start=1):
            samples = []
            for _ in range(cfg.teacher.samples):
                answer = model.generate(
                    row["instruction"],
                    row.get("system", ""),
                    max_new=cfg.teacher.max_new,
                    temperature=max(0.1, cfg.teacher.temperature),
                ).strip()
                if len(answer) >= 4:
                    samples.append(answer)
            answer = _pick(samples)
            if not answer:
                skipped += 1
            else:
                added.append(
                    {
                        "instruction": row["instruction"],
                        "answer": answer,
                        "system": row.get("system", ""),
                        "topic": topic,
                        "source": "local-teacher",
                        "model": repo,
                        "instruction_key": digest(topic + "\x00" + row["instruction"], 24),
                        "fingerprint": digest(
                            topic + "\x00" + row["instruction"] + "\x00" + answer, 32
                        ),
                        "created_at": now(),
                    }
                )
            if progress and (index % 5 == 0 or index == len(pending)):
                progress(f"teacher {index}/{len(pending)}")
    finally:
        model.close()

    merged = existing + added
    write_jsonl(file_for(topic), merged)
    return {
        "added": len(added),
        "skipped": skipped,
        "total": len(merged),
        "file": str(file_for(topic)),
    }
