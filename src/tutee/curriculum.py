"""Build a training curriculum from captured chores.

Three ideas are borrowed from recent distillation research, adapted to text-only
captures and a 4 GB GPU:

* keep examples near the student's frontier instead of only easy ones,
* re-check the frontier after each round,
* replay a slice of an earlier run so the adapter does not forget.

The full token-level on-policy objective in the paper needs teacher logits and
more VRAM; `fit.strategy = "opd"` is reserved for that path, while the default
curriculum-filtered SFT works with ordinary captured answers.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import judge, ledger, models, paths, teacher
from .settings import Config
from .util import digest, now, read_jsonl, write_json, write_jsonl

Sampler = Callable[[str, str, float, int], str]


class CurriculumError(ValueError):
    pass


@dataclass
class Plan:
    run_id: str
    topic: str
    directory: Path
    train: list[dict[str, Any]]
    holdout: list[dict[str, Any]]
    manifest: dict[str, Any] = field(default_factory=dict)

    def write(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "data").mkdir(exist_ok=True)
        write_jsonl(self.directory / "data" / "train.jsonl", self.train)
        write_jsonl(self.directory / "data" / "holdout.jsonl", self.holdout)
        self.manifest.update(
            {
                "run": self.run_id,
                "topic": self.topic,
                "train": len(self.train),
                "holdout": len(self.holdout),
                "written_at": now(),
            }
        )
        write_json(self.directory / "data" / "manifest.json", self.manifest)


def _clean(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    seen = set()
    for row in rows:
        instruction = (row.get("instruction") or "").strip()
        answer = (row.get("answer") or "").strip()
        fingerprint = row.get("fingerprint") or digest(instruction + answer, 32)
        if len(instruction) < 8 or len(answer) < 4 or fingerprint in seen:
            continue
        seen.add(fingerprint)
        result.append(
            {
                "id": row["id"],
                "fingerprint": fingerprint,
                "topic": row["topic"],
                "instruction": instruction,
                "answer": answer,
                "system": (row.get("system") or "").strip(),
            }
        )
    return result


def _prompt_key(row: dict[str, Any]) -> str:
    return digest((row.get("system") or "") + "\x00" + row.get("instruction", ""), 32)


def split(
    rows: list[dict[str, Any]], cfg: Config
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    minimum = cfg.fit.min_examples + cfg.fit.min_holdout
    if len(rows) < minimum:
        raise CurriculumError(
            f"topic has {len(rows)} usable examples; need at least {minimum} "
            f"({cfg.fit.min_examples} training + {cfg.fit.min_holdout} holdout)"
        )
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(_prompt_key(row), []).append(row)
    # Order by each group's smallest fingerprint so corpora without duplicate
    # prompts keep the split they had before grouping existed.
    ordered = sorted(
        groups,
        key=lambda key: digest(
            f"{cfg.fit.seed}:{min(row['fingerprint'] for row in groups[key])}", 32
        ),
    )
    holdout_target = max(cfg.fit.min_holdout, round(len(rows) * cfg.fit.holdout))
    max_holdout = len(rows) - cfg.fit.min_examples
    train: list[dict[str, Any]] = []
    holdout: list[dict[str, Any]] = []
    for key in ordered:
        group = groups[key]
        if len(holdout) < holdout_target and len(holdout) + len(group) <= max_holdout:
            holdout.extend(group)
        else:
            train.extend(group)
    if len(holdout) < cfg.fit.min_holdout:
        raise CurriculumError(
            f"only {len(holdout)} holdout examples from distinct prompts; "
            f"need at least {cfg.fit.min_holdout}"
        )
    return train, holdout


def _replay(conn, cfg: Config, topic: str, run_id: str) -> list[dict[str, Any]]:
    if cfg.fit.replay <= 0:
        return []
    for prior in ledger.runs(conn, topic):
        if prior["id"] == run_id:
            continue
        path = Path(prior["data_dir"]) / "train.jsonl"
        rows = read_jsonl(path)
        if not rows:
            continue
        keep = max(1, round(len(rows) * cfg.fit.replay))
        ordered = sorted(rows, key=lambda row: digest(f"replay:{row.get('fingerprint','')}", 32))
        return ordered[:keep]
    return []


def _frontier(
    rows: list[dict[str, Any]],
    cfg: Config,
    sampler: Sampler,
    progress: Callable[[str], None] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    total = len(rows)
    for index, row in enumerate(rows, start=1):
        attempts = [
            sampler(
                row["instruction"],
                row["system"],
                max(0.7, cfg.fit.temperature),
                min(cfg.fit.max_new, 256),
            )
            for _ in range(cfg.fit.samples)
        ]
        scores = [judge.similarity(attempt, row["answer"]) for attempt in attempts]
        item = dict(row)
        item["frontier"] = {
            "attempts": len(attempts),
            "best": round(max(scores), 4),
            "mean": round(sum(scores) / len(scores), 4),
        }
        if scores and min(scores) >= 0.82:
            dropped.append(item)
        else:
            kept.append(item)
        if progress and (index % 5 == 0 or index == total):
            progress(f"frontier {index}/{total}")
    kept.sort(key=lambda row: row["frontier"]["best"])
    return kept, dropped


def prepare(
    conn,
    cfg: Config,
    topic: str,
    run_id: str,
    *,
    sampler: Sampler | None = None,
    progress: Callable[[str], None] | None = None,
) -> Plan:
    rows = _clean(ledger.captures(conn, topic))
    if not rows:
        raise CurriculumError(f"no captures for topic '{topic}'; run 'tutee report' first")
    train, holdout = split(rows, cfg)
    dropped: list[dict[str, Any]] = []
    if sampler and cfg.fit.frontier:
        train, dropped = _frontier(train, cfg, sampler, progress)
        if len(train) < 10:
            raise CurriculumError(
                "frontier filtering left fewer than 10 training examples; "
                "capture more chores or disable frontier filtering"
            )
    replay = _replay(conn, cfg, topic, run_id)
    known = {row["fingerprint"] for row in train}
    known.update(row["fingerprint"] for row in holdout)
    holdout_prompts = {_prompt_key(row) for row in holdout}
    holdout_instructions = {row["instruction"] for row in holdout}
    added = 0
    for row in replay:
        fingerprint = row.get("fingerprint") or digest(
            row.get("instruction", "") + row.get("answer", ""), 32
        )
        if fingerprint in known or _prompt_key(row) in holdout_prompts:
            continue
        item = dict(row)
        item.setdefault("fingerprint", fingerprint)
        train.append(item)
        known.add(fingerprint)
        added += 1

    teacher_added = 0
    for row in teacher.load(topic) if cfg.teacher.enabled else []:
        instruction = (row.get("instruction") or "").strip()
        answer = (row.get("answer") or "").strip()
        fingerprint = row.get("fingerprint") or digest(
            instruction + answer, 32
        )
        if (
            not instruction
            or not answer
            or instruction in holdout_instructions
            or fingerprint in known
        ):
            continue
        train.append(
            {
                "id": f"teacher-{fingerprint[:8]}",
                "fingerprint": fingerprint,
                "topic": topic,
                "instruction": instruction,
                "answer": answer,
                "system": (row.get("system") or "").strip(),
                "source": "local-teacher",
            }
        )
        known.add(fingerprint)
        teacher_added += 1

    base = models.effective(cfg).repo
    resolved = models.effective(cfg)
    manifest = {
        "topic": topic,
        "base": base,
        "strategy": cfg.fit.strategy,
        "seed": cfg.fit.seed,
        "holdout_ratio": cfg.fit.holdout,
        "min_examples": cfg.fit.min_examples,
        "min_holdout": cfg.fit.min_holdout,
        "source_captures": len(rows),
        "frontier": bool(sampler and cfg.fit.frontier),
        "dropped_mastered": len(dropped),
        "replay_added": added,
        "teacher_added": teacher_added,
        "gate": {
            "min_match": cfg.gate.min_match,
            "min_format": cfg.gate.min_format,
            "min_margin": cfg.gate.min_margin,
        },
        "fit": {
            "epochs": cfg.fit.epochs,
            "lr": cfg.fit.lr,
            "rank": resolved.rank,
            "alpha": cfg.fit.alpha,
            "dropout": cfg.fit.dropout,
            "batch": resolved.batch,
            "accum": cfg.fit.accum,
            "max_seq": resolved.max_seq,
            "max_new": cfg.fit.max_new,
        },
        "dropped": dropped[:20],
    }
    directory = paths.runs_dir() / run_id
    plan = Plan(run_id, topic, directory, train, holdout, manifest)
    plan.write()
    return plan


def load_plan(run_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    directory = Path(run_dir) / "data"
    train = read_jsonl(directory / "train.jsonl")
    holdout = read_jsonl(directory / "holdout.jsonl")
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        manifest = {}
    return train, holdout, manifest
