"""Evaluate an adapter on held-out teacher answers and decide whether it ships."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import curriculum, judge, ledger, runtime
from .settings import Config
from .util import now, write_json


class ReviewError(ValueError):
    pass


def _generate(run: runtime.Runtime, row: dict[str, Any], cfg: Config) -> str:
    return run.generate(
        row["instruction"],
        row.get("system", ""),
        max_new=cfg.fit.max_new,
        temperature=0.0,
    )


def grade(
    conn,
    cfg: Config,
    run: dict[str, Any],
    *,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    data_dir = Path(run.get("data_dir") or "")
    _train, holdout, _manifest = curriculum.load_plan(data_dir.parent)
    if not holdout:
        raise ReviewError("run has no holdout examples")
    adapter = (
        Path(run["adapter_dir"])
        if run.get("adapter_dir")
        else data_dir.parent / "adapter"
    )
    if not adapter.exists():
        raise ReviewError(f"adapter not found at {adapter}")
    base = run.get("base") or cfg.model.base
    if not base:
        from . import models

        base = models.effective(cfg).repo

    if progress:
        progress(f"grading base model on {len(holdout)} examples")
    base_rt = runtime.load(cfg, base=base)
    try:
        base_scores, _ = judge.score(
            holdout,
            run["topic"],
            lambda instruction, system: _generate(
                base_rt, {"instruction": instruction, "system": system}, cfg
            ),
            base=True,
        )
    finally:
        base_rt.close()

    if progress:
        progress(f"grading adapter on {len(holdout)} examples")
    student_rt = runtime.load(cfg, adapter_dir=adapter, base=base)
    try:
        student_scores, samples = judge.score(
            holdout,
            run["topic"],
            lambda instruction, system: _generate(
                student_rt, {"instruction": instruction, "system": system}, cfg
            ),
        )
    finally:
        student_rt.close()

    student_scores.base = base_scores.match
    student_scores.base_fmt = base_scores.fmt
    student_scores.teacher_fmt = round(
        sum(judge.format_ok(run["topic"], row["answer"]) for row in holdout) / len(holdout),
        4,
    )
    reasons = judge.gate(student_scores, cfg.fit.min_holdout, cfg.gate)
    status = "ready" if not reasons else "rejected"
    result = {
        "scores": student_scores.as_dict(),
        "base_scores": base_scores.as_dict(),
        "reasons": reasons,
        "status": status,
        "graded_at": now(),
        "samples": sorted(samples, key=lambda item: item["match"])[:8],
    }
    ledger.update_run(
        conn,
        run["id"],
        status=status,
        metrics=result,
        adapter_dir=str(adapter),
    )
    write_json(Path(run["data_dir"]) / "grade.json", result)
    return result
