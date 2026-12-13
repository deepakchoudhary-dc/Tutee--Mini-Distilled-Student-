"""Adopt a passing adapter, perform local chores, and step back to the cloud."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from . import host, ledger, runtime
from .settings import Config


class HandoffError(ValueError):
    pass


def adopt(
    conn,
    cfg: Config,
    run_id: str,
    *,
    install_hook: bool = False,
    repo: str | Path | None = None,
) -> dict[str, Any]:
    run = ledger.get_run(conn, run_id)
    if not run:
        raise HandoffError(f"unknown run '{run_id}'")
    if run["status"] != "ready":
        reasons = (run.get("metrics") or {}).get("reasons") or []
        detail = "; ".join(reasons) if reasons else f"status is {run['status']}"
        raise HandoffError(f"run '{run_id}' is not adoptable: {detail}")
    adapter = Path(run.get("adapter_dir") or Path(run["data_dir"]).parent / "adapter")
    if not adapter.exists():
        raise HandoffError(f"adapter directory is missing: {adapter}")
    ledger.deploy(conn, run["topic"], run_id, str(adapter))
    result: dict[str, Any] = {"topic": run["topic"], "run": run_id, "adapter": str(adapter)}
    if install_hook:
        result["hook"] = host.install_hook(repo or Path.cwd())
    return result


def release(conn, topic: str) -> bool:
    return ledger.release(conn, topic)


def _run_for(conn, deployment: dict[str, Any]) -> dict[str, Any]:
    run = ledger.get_run(conn, deployment["run_id"])
    if not run:
        raise HandoffError("the deployed run is missing from the ledger")
    return run


def ask(
    cfg: Config,
    conn,
    topic: str,
    text: str,
    *,
    max_new: int | None = None,
) -> str:
    deployment = ledger.deployment(conn, topic)
    if not deployment:
        raise HandoffError(f"no adapter is adopted for '{topic}'")
    run = _run_for(conn, deployment)
    adapter = deployment["adapter_dir"]
    model = runtime.load(cfg, adapter_dir=adapter, base=run.get("base") or None)
    try:
        return model.generate(
            text,
            max_new=max_new or cfg.fit.max_new,
            temperature=0.0,
        )
    finally:
        model.close()


def clean_commit(message: str) -> str:
    value = message.strip()
    if value.startswith("```") and value.endswith("```"):
        value = re.sub(r"^```[^\n]*\n?", "", value)
        value = re.sub(r"\n?```$", "", value).strip()
    value = re.sub(r"^(commit message|message)\s*:\s*", "", value, flags=re.IGNORECASE)
    lines = [line.rstrip() for line in value.splitlines()]
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines:
        return ""
    if len(lines[0]) > 72:
        cut = lines[0][:72].rsplit(" ", 1)[0].rstrip(" ,.;:")
        lines[0] = cut or lines[0][:72]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text + "\n"


def commit_message(cfg: Config, conn, diff: str) -> str | None:
    if not diff.strip():
        return None
    deployment = ledger.deployment(conn, "commit-message")
    if not deployment:
        return None
    run = _run_for(conn, deployment)
    model = runtime.load(
        cfg, adapter_dir=deployment["adapter_dir"], base=run.get("base") or None
    )
    instruction = (
        "Write one git commit message for the staged changes below. "
        "Use an imperative subject under 72 characters, then a blank line and a "
        "short body only if it adds useful detail. Output only the message.\n\n"
        + diff
    )
    try:
        raw = model.generate(
            instruction,
            system="You write precise, conventional git commit messages.",
            max_new=256,
            temperature=0.0,
        )
    finally:
        model.close()
    return clean_commit(raw)
