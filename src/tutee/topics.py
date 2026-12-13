"""Intent rules plus a small lexical grouper for everything else.

The rules are intentionally boring and readable. Unknown traffic is grouped by
shared words, not embeddings, so it works offline and needs no extra model.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from .util import digest

RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "commit-message",
        re.compile(
            r"\b(commit message|commit msg|git commit|write a commit|"
            r"prepare-commit-msg|changelog entry)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "code-review",
        re.compile(
            r"\b(code review|review (this|the|my) (diff|patch|change|code)|"
            r"audit (this|the|my))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "test-writing",
        re.compile(
            r"\b(write|add|generate|fix|improve).{0,24}\b(tests?|unit tests?|pytest|coverage)\b"
            r"|\bpytest\b",
            re.IGNORECASE,
        ),
    ),
    (
        "code-explain",
        re.compile(
            r"\b(explain|walk me through|what does|how does|why does|what is)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "refactor",
        re.compile(
            r"\b(refactor|simplify|clean up|restructure|rename|extract (a )?function)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "docs",
        re.compile(
            r"\b(document|docstring|readme|documentation|comment (this|the) code)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "bug-fix",
        re.compile(
            r"\b(fix|bug|error|traceback|exception|stack trace|failing|failure|crash)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "sql",
        re.compile(
            r"\b(sql|query|postgres|sqlite|mysql|select\s+.+\s+from)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "shell",
        re.compile(
            r"\b(powershell|bash|shell script|batch file|cmd\.exe|command line)\b",
            re.IGNORECASE,
        ),
    ),
)

STOP = frozenset(
    """
    a about above after again against all am an and any are as at be because been
    before being below between both but by can cannot could did do does doing down
    during each few for from further had has have having he her here hers herself
    him himself his how i if in into is it its itself just me more most my myself
    no nor not now of off on once only or other our ours ourselves out over own
    same she should so some such than that the their theirs them themselves then
    there these they this those through to too under until up very was we were
    what when where which while who whom why will with would you your yours
    yourself yourselves please help need want make made using use used write
    written given give show tell return returns file files code line lines
    """.split()
)

TOKEN = re.compile(r"[a-z][a-z0-9_]{2,}")


def signature(text: str) -> frozenset[str]:
    cleaned = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    cleaned = re.sub(r"`[^`]*`", " ", cleaned)
    cleaned = re.sub(r"https?://\S+", " ", cleaned)
    cleaned = re.sub(r"[A-Za-z]:\\[^\s]+", " ", cleaned)
    words = [word for word in TOKEN.findall(cleaned.lower()) if word not in STOP]
    return frozenset(words[:24])


def jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    a, b = set(left), set(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def classify(text: str) -> str | None:
    for slug, pattern in RULES:
        if pattern.search(text):
            return slug
    return None


def pick(
    sig: frozenset[str],
    known: dict[str, frozenset[str]],
    threshold: float = 0.32,
) -> str | None:
    best_slug: str | None = None
    best_score = threshold
    for slug in sorted(known):
        if not slug.startswith("misc-"):
            continue
        score = jaccard(sig, known[slug])
        if score >= best_score:
            best_slug, best_score = slug, score
    return best_slug


def label_for(slug: str, text: str) -> str:
    if slug != "other" and not slug.startswith("misc-"):
        return slug.replace("-", " ").title()
    words = [word for word in signature(text) if word not in STOP]
    if not words:
        return "Other"
    return "Misc: " + " ".join(words[:4])


def new_slug(text: str) -> str:
    sig = signature(text)
    if not sig:
        return "other"
    return "misc-" + digest(" ".join(sorted(sig)), 8)


def route(text: str, known: dict[str, frozenset[str]]) -> tuple[str, str]:
    """Return (slug, label) for a new capture."""
    intent = classify(text)
    if intent:
        return intent, label_for(intent, text)
    sig = signature(text)
    match = pick(sig, known)
    if match:
        return match, label_for(match, text)
    slug = new_slug(text)
    return slug, label_for(slug, text)
