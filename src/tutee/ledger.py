"""SQLite ledger: captures, topics, training runs, deployments."""

from __future__ import annotations

import json
import secrets
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import paths
from .util import digest, now

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS topics (
    slug TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    exemplar TEXT NOT NULL DEFAULT '',
    signature TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS captures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    seen INTEGER NOT NULL DEFAULT 1,
    source TEXT NOT NULL,
    client TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    topic TEXT NOT NULL,
    instruction TEXT NOT NULL,
    answer TEXT NOT NULL,
    system TEXT NOT NULL DEFAULT '',
    meta TEXT NOT NULL DEFAULT '{}',
    fingerprint TEXT NOT NULL UNIQUE,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS captures_topic ON captures(topic);
CREATE INDEX IF NOT EXISTS captures_created ON captures(created_at);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    topic TEXT NOT NULL,
    status TEXT NOT NULL,
    base TEXT NOT NULL DEFAULT '',
    strategy TEXT NOT NULL DEFAULT 'sft',
    data_dir TEXT NOT NULL DEFAULT '',
    adapter_dir TEXT NOT NULL DEFAULT '',
    metrics TEXT NOT NULL DEFAULT '{}',
    manifest TEXT NOT NULL DEFAULT '{}',
    note TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS deployments (
    topic TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    adapter_dir TEXT NOT NULL,
    adopted_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

RUN_FIELDS = {
    "status",
    "base",
    "strategy",
    "data_dir",
    "adapter_dir",
    "metrics",
    "manifest",
    "note",
}


def connect(path: Path | None = None) -> sqlite3.Connection:
    target = path or paths.ledger_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=15000")
    migrate(conn)
    return conn


def migrate(conn: sqlite3.Connection) -> None:
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version > SCHEMA_VERSION:
        raise RuntimeError(f"ledger was written by a newer Tutee (schema {version})")
    if version < SCHEMA_VERSION:
        conn.executescript(SCHEMA)
        conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        conn.commit()


@contextmanager
def session(path: Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = connect(path)
    try:
        yield conn
    finally:
        conn.close()


def _normal(text: str) -> str:
    return " ".join(text.lower().split())


def add_capture(
    conn: sqlite3.Connection,
    *,
    source: str,
    instruction: str,
    answer: str,
    topic: str,
    client: str = "",
    model: str = "",
    system: str = "",
    meta: dict[str, Any] | None = None,
    tokens_in: int = 0,
    tokens_out: int = 0,
    created_at: str | None = None,
) -> int:
    stamp = created_at or now()
    fingerprint = digest(
        topic + "\x00" + _normal(instruction) + "\x00" + _normal(answer), 32
    )
    payload = json.dumps(meta or {}, ensure_ascii=False)
    conn.execute(
        """
        INSERT INTO captures (
            created_at, last_seen, seen, source, client, model, topic,
            instruction, answer, system, meta, fingerprint, tokens_in, tokens_out
        ) VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(fingerprint) DO UPDATE SET
            last_seen = excluded.last_seen,
            seen = seen + 1
        """,
        (
            stamp,
            stamp,
            source,
            client,
            model,
            topic,
            instruction,
            answer,
            system,
            payload,
            fingerprint,
            tokens_in,
            tokens_out,
        ),
    )
    conn.commit()
    row = conn.execute("SELECT id FROM captures WHERE fingerprint = ?", (fingerprint,)).fetchone()
    return int(row["id"])


def upsert_topic(
    conn: sqlite3.Connection,
    slug: str,
    label: str,
    *,
    exemplar: str = "",
    signature: list[str] | None = None,
) -> None:
    stamp = now()
    conn.execute(
        """
        INSERT INTO topics (slug, label, exemplar, signature, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(slug) DO UPDATE SET
            label = excluded.label,
            exemplar = CASE WHEN excluded.exemplar != '' THEN excluded.exemplar
                            ELSE topics.exemplar END,
            signature = CASE WHEN excluded.signature != '[]' THEN excluded.signature
                             ELSE topics.signature END,
            updated_at = excluded.updated_at
        """,
        (slug, label, exemplar, json.dumps(signature or []), stamp, stamp),
    )
    conn.commit()


def topics(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT t.slug, t.label, t.signature, t.exemplar, t.created_at,
               COUNT(c.id) AS captures,
               COALESCE(SUM(c.seen), 0) AS requests,
               MAX(c.last_seen) AS last_seen
        FROM topics t
        LEFT JOIN captures c ON c.topic = t.slug
        GROUP BY t.slug
        ORDER BY requests DESC, t.slug
        """
    ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["signature"] = frozenset(json.loads(item["signature"] or "[]"))
        result.append(item)
    return result


def topic_signatures(conn: sqlite3.Connection) -> dict[str, frozenset[str]]:
    rows = conn.execute("SELECT slug, signature FROM topics").fetchall()
    return {row["slug"]: frozenset(json.loads(row["signature"] or "[]")) for row in rows}


def ensure_topic(conn: sqlite3.Connection, slug: str, label: str) -> None:
    exists = conn.execute("SELECT 1 FROM topics WHERE slug = ?", (slug,)).fetchone()
    if not exists:
        upsert_topic(conn, slug, label)


def rename_topic(conn: sqlite3.Connection, slug: str, label: str) -> bool:
    cur = conn.execute(
        "UPDATE topics SET label = ?, updated_at = ? WHERE slug = ?",
        (label, now(), slug),
    )
    conn.commit()
    return cur.rowcount > 0


def merge_topics(conn: sqlite3.Connection, source: str, target: str) -> int:
    if source == target:
        return 0
    conn.execute("UPDATE captures SET topic = ? WHERE topic = ?", (target, source))
    conn.execute("DELETE FROM topics WHERE slug = ?", (source,))
    conn.commit()
    return conn.total_changes


def captures(
    conn: sqlite3.Connection,
    topic: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    sql = "SELECT * FROM captures"
    params: list[Any] = []
    if topic:
        sql += " WHERE topic = ?"
        params.append(topic)
    sql += " ORDER BY id"
    if limit:
        sql += " LIMIT ?"
        params.append(limit)
    return [dict(row) for row in conn.execute(sql, params).fetchall()]


def recent(conn: sqlite3.Connection, limit: int = 15) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT id, created_at, last_seen, seen, source, client, model, topic,
               substr(instruction, 1, 90) AS preview
        FROM captures ORDER BY id DESC LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [dict(row) for row in rows]


def stats(conn: sqlite3.Connection, topic: str | None = None) -> dict[str, Any]:
    where = " WHERE topic = ?" if topic else ""
    params: tuple[Any, ...] = (topic,) if topic else ()
    row = conn.execute(
        f"SELECT COUNT(*) AS rows, COALESCE(SUM(seen),0) AS requests FROM captures{where}",
        params,
    ).fetchone()
    total = conn.execute("SELECT COUNT(*) AS n FROM captures").fetchone()["n"]
    return {"unique": row["rows"], "requests": row["requests"], "total": total}


def prune(conn: sqlite3.Connection, days: int, max_records: int) -> tuple[int, int]:
    old = 0
    if days > 0:
        cur = conn.execute(
            "DELETE FROM captures WHERE julianday(last_seen) < julianday('now', ?)",
            (f"-{int(days)} days",),
        )
        old = cur.rowcount
    overflow = 0
    if max_records > 0:
        cur = conn.execute(
            """
            DELETE FROM captures WHERE id NOT IN (
                SELECT id FROM captures ORDER BY id DESC LIMIT ?
            )
            """,
            (int(max_records),),
        )
        overflow = cur.rowcount
    conn.commit()
    if old or overflow:
        conn.execute("VACUUM")
    return old, overflow


def purge(conn: sqlite3.Connection) -> dict[str, int]:
    counts: dict[str, int] = {}
    for table in ("deployments", "runs", "captures", "topics"):
        counts[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        conn.execute(f"DELETE FROM {table}")
    conn.commit()
    conn.execute("VACUUM")
    return counts


def make_run_id(topic: str) -> str:
    stamp = now().split("+")[0].replace("-", "").replace(":", "")
    return f"run-{stamp}-{secrets.token_hex(3)}"


def new_run(
    conn: sqlite3.Connection,
    *,
    topic: str,
    base: str,
    strategy: str,
    data_dir: Path,
    manifest: dict[str, Any] | None = None,
    run_id: str | None = None,
) -> str:
    stamp = now()
    run_id = run_id or make_run_id(topic)
    conn.execute(
        """
        INSERT INTO runs (id, created_at, topic, status, base, strategy, data_dir, manifest)
        VALUES (?, ?, ?, 'planned', ?, ?, ?, ?)
        """,
        (
            run_id,
            stamp,
            topic,
            base,
            strategy,
            str(data_dir),
            json.dumps(manifest or {}, ensure_ascii=False),
        ),
    )
    conn.commit()
    return run_id


def update_run(conn: sqlite3.Connection, run_id: str, **fields: Any) -> None:
    clean = {key: value for key, value in fields.items() if key in RUN_FIELDS}
    if not clean:
        return
    for key in ("metrics", "manifest"):
        if key in clean and not isinstance(clean[key], str):
            clean[key] = json.dumps(clean[key], ensure_ascii=False)
    assignments = ", ".join(f"{key} = ?" for key in clean)
    conn.execute(
        f"UPDATE runs SET {assignments} WHERE id = ?",
        (*clean.values(), run_id),
    )
    conn.commit()


def get_run(conn: sqlite3.Connection, run_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    if not row:
        return None
    item = dict(row)
    for key in ("metrics", "manifest"):
        try:
            item[key] = json.loads(item[key] or "{}")
        except json.JSONDecodeError:
            item[key] = {}
    return item


def runs(conn: sqlite3.Connection, topic: str | None = None) -> list[dict[str, Any]]:
    sql = "SELECT * FROM runs"
    params: tuple[Any, ...] = ()
    if topic:
        sql += " WHERE topic = ?"
        params = (topic,)
    sql += " ORDER BY created_at DESC"
    result = []
    for row in conn.execute(sql, params).fetchall():
        item = dict(row)
        for key in ("metrics", "manifest"):
            try:
                item[key] = json.loads(item[key] or "{}")
            except json.JSONDecodeError:
                item[key] = {}
        result.append(item)
    return result


def deploy(conn: sqlite3.Connection, topic: str, run_id: str, adapter_dir: str) -> None:
    conn.execute(
        """
        INSERT INTO deployments (topic, run_id, adapter_dir, adopted_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(topic) DO UPDATE SET
            run_id = excluded.run_id,
            adapter_dir = excluded.adapter_dir,
            adopted_at = excluded.adopted_at
        """,
        (topic, run_id, adapter_dir, now()),
    )
    conn.commit()


def deployment(conn: sqlite3.Connection, topic: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM deployments WHERE topic = ?", (topic,)).fetchone()
    return dict(row) if row else None


def deployments(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT d.*, r.base, r.strategy, r.metrics
        FROM deployments d LEFT JOIN runs r ON r.id = d.run_id
        ORDER BY d.adopted_at DESC
        """
    ).fetchall()
    return [dict(row) for row in rows]


def release(conn: sqlite3.Connection, topic: str) -> bool:
    cur = conn.execute("DELETE FROM deployments WHERE topic = ?", (topic,))
    conn.commit()
    return cur.rowcount > 0


def get_meta(conn: sqlite3.Connection, key: str, default: str = "") -> str:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )
    conn.commit()
