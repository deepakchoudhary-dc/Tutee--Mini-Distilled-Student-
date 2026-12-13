"""Text comparison, output shape checks, and the adoption gate."""

from __future__ import annotations

import ast
import difflib
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from . import wire
from .settings import Gate

TOKEN = re.compile(r"[a-z0-9_+#/.-]+")


def similarity(left: str, right: str) -> float:
    a, b = wire.normalize(left), wire.normalize(right)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    sequence = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
    left_tokens, right_tokens = Counter(TOKEN.findall(a)), Counter(TOKEN.findall(b))
    overlap = sum((left_tokens & right_tokens).values())
    precision = overlap / max(1, sum(left_tokens.values()))
    recall = overlap / max(1, sum(right_tokens.values()))
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return round(0.5 * sequence + 0.5 * f1, 4)


def _fences_ok(text: str) -> bool:
    return text.count("```") % 2 == 0


def _python_blocks_ok(text: str) -> bool:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    for block in blocks:
        try:
            ast.parse(block)
        except SyntaxError:
            return False
    return True


def format_ok(topic: str, text: str) -> bool:
    value = text.strip()
    if not value or "[truncated]" in value:
        return False
    if not _fences_ok(value):
        return False
    if topic == "commit-message":
        lines = value.splitlines()
        if not lines or not 5 <= len(lines[0].strip()) <= 72:
            return False
        if len(lines) > 8:
            return False
        if lines[0].lstrip().startswith(("#", "-", "*")):
            return False
        return True
    if topic in {"bug-fix", "refactor", "test-writing"} and "```" in value:
        return _python_blocks_ok(value)
    return True


@dataclass
class Scores:
    n: int = 0
    match: float = 0.0
    base: float = 0.0
    fmt: float = 0.0
    base_fmt: float = 0.0
    teacher_fmt: float = 1.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def gate(scores: Scores, minimum_holdout: int, limits: Gate) -> list[str]:
    reasons: list[str] = []
    if scores.n < minimum_holdout:
        reasons.append(f"holdout has {scores.n} examples; need {minimum_holdout}")
    if scores.match < limits.min_match:
        reasons.append(f"match {scores.match:.3f} is below {limits.min_match:.3f}")
    if scores.match - scores.base < limits.min_margin:
        reasons.append(
            f"only {scores.match - scores.base:+.3f} better than the untrained base; "
            f"need {limits.min_margin:.3f}"
        )
    if scores.fmt < limits.min_format:
        reasons.append(f"format {scores.fmt:.3f} is below {limits.min_format:.3f}")
    if scores.teacher_fmt >= limits.min_format and scores.fmt < scores.teacher_fmt - 0.03:
        reasons.append(
            f"format {scores.fmt:.3f} trails the teacher's {scores.teacher_fmt:.3f}"
        )
    return reasons


def score(
    rows: list[dict[str, Any]],
    topic: str,
    generate,
    *,
    base: bool = False,
) -> tuple[Scores, list[dict[str, Any]]]:
    matches: list[float] = []
    formats: list[int] = []
    samples: list[dict[str, Any]] = []
    for row in rows:
        answer = generate(row["instruction"], row.get("system", ""))
        value = similarity(answer, row["answer"])
        good = format_ok(topic, answer)
        matches.append(value)
        formats.append(1 if good else 0)
        samples.append(
            {
                "instruction": row["instruction"][:500],
                "expected": row["answer"][:1200],
                "got": answer[:1200],
                "match": value,
                "format": good,
            }
        )
    if not matches:
        return Scores(), samples
    result = Scores(
        n=len(matches),
        match=round(sum(matches) / len(matches), 4),
        base=round(sum(matches) / len(matches), 4) if base else 0.0,
        fmt=round(sum(formats) / len(formats), 4),
        base_fmt=round(sum(formats) / len(formats), 4) if base else 0.0,
        teacher_fmt=1.0,
    )
    return result, samples
