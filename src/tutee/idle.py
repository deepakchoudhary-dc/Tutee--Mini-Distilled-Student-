"""Quiet-time training. The daemon watches the machine and trains one topic.

The worker never adopts an adapter. It may teach, train, and grade, but the
user still runs `tutee adopt` after reading the holdout result.
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import hardware, ledger, runtime, settings
from .util import now, read_json, write_json

log = logging.getLogger("tutee.idle")

LOCK = "idle.json"
ACTIVE = {"planned", "training"}


def lock_file() -> Path:
    from . import paths

    return paths.state_dir() / LOCK


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == 259  # STILL_ACTIVE
    finally:
        ctypes.windll.kernel32.CloseHandle(handle)


def running() -> dict[str, Any] | None:
    value = read_json(lock_file())
    if not isinstance(value, dict):
        return None
    pid = int(value.get("pid") or 0)
    if _alive(pid):
        return value
    try:
        lock_file().unlink(missing_ok=True)
    except OSError:
        pass
    return None


def prune_records(cfg: settings.Config) -> tuple[int, int]:
    conn = ledger.connect()
    try:
        return ledger.prune(conn, cfg.app.retention_days, cfg.app.max_records)
    finally:
        conn.close()


def _age_hours(stamp: str) -> float:
    try:
        then = datetime.fromisoformat(stamp)
    except (TypeError, ValueError):
        return 1e9
    if then.tzinfo is None:
        then = then.replace(tzinfo=UTC)
    return (datetime.now(UTC) - then).total_seconds() / 3600


def _latest(conn, topic: str) -> dict[str, Any] | None:
    rows = ledger.runs(conn, topic)
    return rows[0] if rows else None


def candidates(conn, cfg: settings.Config) -> list[dict[str, Any]]:
    """Topics that can be trained or graded without duplicating work."""
    result = []
    needed = cfg.fit.min_examples + cfg.fit.min_holdout
    for topic in ledger.topics(conn):
        if topic["captures"] < needed or topic["slug"] in {
            row["topic"] for row in ledger.deployments(conn)
        }:
            continue
        previous = _latest(conn, topic["slug"])
        action = "train"
        if previous:
            if previous["status"] in ACTIVE:
                continue
            if previous["status"] == "trained":
                action = "grade"
            elif previous["status"] in {"ready", "rejected", "failed"}:
                source = int((previous.get("manifest") or {}).get("source_captures") or 0)
                if topic["captures"] <= source:
                    continue
                if _age_hours(previous["created_at"]) < cfg.idle.cooldown_hours:
                    continue
        result.append(
            {
                "topic": topic["slug"],
                "captures": topic["captures"],
                "action": action,
                "run": previous["id"] if previous else "",
            }
        )
    return result


def quiet(cfg: settings.Config) -> tuple[bool, str]:
    idle_for = hardware.user_idle_seconds()
    if idle_for is None:
        return False, "user idle time is unavailable on this platform"
    if idle_for < cfg.idle.min_idle_minutes * 60:
        return False, f"user active {idle_for:.0f}s ago"
    cpu = hardware.cpu_percent()
    if cpu is not None and cpu > cfg.idle.max_cpu:
        return False, f"CPU {cpu:.0f}%"
    gpu = hardware.gpu_percent()
    if gpu is not None and gpu > cfg.idle.max_gpu:
        return False, f"GPU {gpu:.0f}%"
    return True, "machine is quiet"


def status(cfg: settings.Config | None = None) -> dict[str, Any]:
    cfg = cfg or settings.load()
    conn = ledger.connect()
    try:
        return {
            "enabled": cfg.idle.enabled,
            "running": running(),
            "quiet": quiet(cfg),
            "candidates": candidates(conn, cfg),
            "student": cfg.model.key,
            "teacher": cfg.teacher.enabled,
        }
    finally:
        conn.close()


def _python() -> Path:
    executable = Path(sys.executable)
    console = executable.with_name("python.exe")
    return console if console.exists() else executable


def _env() -> dict[str, str]:
    env = dict(os.environ)
    source = Path(__file__).resolve().parents[1]
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(source) + (os.pathsep + existing if existing else "")
    return env


def _run(command: list[str], log_path: Path) -> int:
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n[{now()}] {' '.join(command)}\n")
        handle.flush()
        return subprocess.run(
            command,
            cwd=str(log_path.parent),
            env=_env(),
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
        ).returncode


def work(cfg: settings.Config, item: dict[str, Any], log_path: Path) -> int:
    command = [_python(), "-m", "tutee"]
    if item["action"] == "grade":
        command.extend(["grade", item["run"]])
    else:
        if cfg.teacher.enabled and not runtime.missing_packages():
            code = _run(
                [_python(), "-m", "tutee", "teach", item["topic"]],
                log_path,
            )
            if code != 0:
                log.warning("teacher pass failed with exit %s; training continues", code)
        command.extend(["train", item["topic"], "--grade"])
    return _run(command, log_path)


def tick(cfg: settings.Config | None = None) -> dict[str, Any] | None:
    """Start one job if the machine is quiet and a topic is ready."""
    cfg = cfg or settings.load()
    if not cfg.idle.enabled or running():
        return None
    is_quiet, _reason = quiet(cfg)
    if not is_quiet:
        return None
    if runtime.missing_packages():
        return None
    conn = ledger.connect()
    try:
        items = candidates(conn, cfg)
    finally:
        conn.close()
    if not items:
        return None
    item = items[0]
    from . import paths

    paths.ensure()
    log_path = paths.logs_dir() / "idle.log"
    payload = {
        **item,
        "pid": os.getpid(),
        "started_at": now(),
        "log": str(log_path),
    }
    write_json(lock_file(), payload)
    log.info("idle job started: %s", item)
    try:
        code = work(cfg, item, log_path)
        log.info("idle job finished with exit %s", code)
    finally:
        try:
            current = read_json(lock_file())
            if isinstance(current, dict) and current.get("started_at") == payload["started_at"]:
                lock_file().unlink(missing_ok=True)
        except OSError:
            pass
    return payload


class Worker(threading.Thread):
    def __init__(self, cfg: settings.Config, stop: threading.Event) -> None:
        super().__init__(name="tutee-idle", daemon=True)
        self.cfg = cfg
        self.stop = stop

    def run(self) -> None:
        # Prune once at startup, then hourly. A literal 0.0 would delay the
        # first pass until the machine had been up for an hour.
        last_prune = time.monotonic() - 3600
        while not self.stop.is_set():
            if time.monotonic() - last_prune >= 3600:
                try:
                    prune_records(self.cfg)
                except Exception:
                    log.exception("retention cleanup failed")
                last_prune = time.monotonic()
            if self.stop.wait(max(10, self.cfg.idle.poll_seconds)):
                break
            if self.cfg.idle.enabled:
                try:
                    tick()
                except Exception:  # a background worker must not kill the gateway
                    log.exception("idle check failed")


def render(value: dict[str, Any]) -> str:
    quiet_ok, reason = value["quiet"]
    lines = [
        f"idle training: {'on' if value['enabled'] else 'off'}",
        f"machine:       {'quiet' if quiet_ok else 'busy'} ({reason})",
    ]
    job = value.get("running")
    if job:
        lines.append(
            f"running:       {job.get('action')} {job.get('topic')} "
            f"(pid {job.get('pid')}, log {job.get('log')})"
        )
    rows = [
        [item["topic"], str(item["captures"]), item["action"], item["run"][:24] or "-"]
        for item in value["candidates"]
    ]
    if rows:
        from .util import table

        lines.append("")
        lines.append(table(["topic", "captures", "action", "run"], rows))
    return "\n".join(lines)
