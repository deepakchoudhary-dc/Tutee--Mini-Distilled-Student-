"""Turn a completed gateway exchange into a normalized ledger row."""

from __future__ import annotations

import sqlite3
from typing import Any

from . import ledger, topics, vault, wire

MAX_TEXT = 100_000


def client_name(user_agent: str) -> str:
    value = (user_agent or "").lower()
    if "claude" in value:
        return "claude-code"
    if "codex" in value:
        return "codex"
    if "openai" in value:
        return "openai"
    head = (user_agent or "").split("/")[0].strip()
    return head[:40] or "api"


def ingest(
    conn: sqlite3.Connection,
    *,
    source: str,
    request: wire.RequestView,
    answer: wire.AnswerView,
    client: str = "",
    endpoint: str = "",
) -> int | None:
    instruction = vault.scrub(request.instruction).strip()[:MAX_TEXT]
    text = vault.scrub(answer.text).strip()[:MAX_TEXT]
    if not instruction or not text:
        return None
    system = vault.scrub(request.system).strip()[:MAX_TEXT]

    known = ledger.topic_signatures(conn)
    slug, label = topics.route(instruction, known)
    if slug not in known:
        ledger.upsert_topic(
            conn,
            slug,
            label,
            exemplar=instruction[:300],
            signature=sorted(topics.signature(instruction)),
        )
    elif not known[slug]:
        ledger.upsert_topic(
            conn,
            slug,
            label,
            signature=sorted(topics.signature(instruction)),
        )

    meta: dict[str, Any] = dict(request.meta)
    meta.update(answer.meta)
    if answer.tools:
        meta["tools"] = answer.tools
    if endpoint:
        meta["endpoint"] = endpoint

    return ledger.add_capture(
        conn,
        source=source,
        instruction=instruction,
        answer=text,
        topic=slug,
        client=client,
        model=answer.model or request.model,
        system=system,
        meta=meta,
        tokens_in=answer.tokens_in,
        tokens_out=answer.tokens_out,
    )
