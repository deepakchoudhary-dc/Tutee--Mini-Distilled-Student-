"""Per-user gateway daemon and its tiny control client."""

from __future__ import annotations

import json
import logging
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import __version__, idle, paths, settings
from .gateway import Gateway
from .util import atomic_write, read_json

log = logging.getLogger("tutee.daemon")


def state_file() -> Path:
    return paths.state_dir() / "daemon.json"


def read_state() -> dict[str, Any] | None:
    value = read_json(state_file())
    if not isinstance(value, dict):
        return None
    return value


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def probe(info: dict[str, Any] | None = None, timeout: float = 2.0) -> dict[str, Any] | None:
    info = info or read_state()
    if not info:
        return None
    port = info.get("port")
    if not port:
        return None
    try:
        with _opener().open(f"http://127.0.0.1:{port}/__tutee/health", timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, json.JSONDecodeError):
        return None
    if isinstance(payload, dict) and payload.get("status") == "ok":
        return payload
    return None


def stop(timeout: float = 8.0) -> tuple[bool, str]:
    info = read_state()
    if not info:
        return False, "no daemon state found"
    port = info.get("port")
    token = info.get("token", "")
    if not probe(info):
        try:
            state_file().unlink(missing_ok=True)
        except OSError:
            pass
        return False, "daemon is not responding; removed stale state file"
    url = f"http://127.0.0.1:{port}/__tutee/stop"
    request = urllib.request.Request(url, method="POST")
    request.add_header("X-Tutee-Token", token)
    try:
        with _opener().open(request, timeout=timeout) as resp:
            resp.read()
    except (OSError, urllib.error.URLError) as exc:
        return False, f"stop request failed: {exc}"
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not probe(info, timeout=0.6):
            return True, "stopped"
        time.sleep(0.2)
    return False, "stop accepted but the daemon is still running"


def _python_launcher() -> Path:
    executable = Path(sys.executable)
    if os.name == "nt":
        windowless = executable.with_name("pythonw.exe")
        if windowless.exists():
            return windowless
    return executable


def _env() -> dict[str, str]:
    env = dict(os.environ)
    source_root = Path(__file__).resolve().parents[1]
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(source_root) + (os.pathsep + existing if existing else "")
    return env


def start(port: int | None = None) -> tuple[bool, str]:
    existing = probe()
    if existing:
        return True, f"already running on port {existing.get('port')}"
    paths.ensure()
    log_path = paths.logs_dir() / "daemon.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("ab")
    command = [_python_launcher(), "-m", "tutee", "daemon"]
    if port:
        command.extend(["--port", str(port)])
    flags = 0
    if os.name == "nt":
        flags = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    try:
        process = subprocess.Popen(
            command,
            cwd=str(paths.home()),
            env=_env(),
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=handle,
            close_fds=True,
            creationflags=flags if os.name == "nt" else 0,
            start_new_session=os.name != "nt",
        )
    except OSError as exc:
        handle.close()
        return False, f"could not launch daemon: {exc}"
    finally:
        handle.close()
    deadline = time.time() + 12
    while time.time() < deadline:
        if process.poll() is not None:
            return False, f"daemon exited early; see {log_path}"
        health = probe(timeout=0.7)
        if health:
            return True, f"started on {health.get('port')}"
        time.sleep(0.25)
    return False, f"daemon did not answer in time; see {log_path}"


def run(port: int | None = None) -> int:
    paths.ensure()
    settings.initialize_logging()
    config = settings.load()
    token = secrets.token_hex(24)
    try:
        gateway = Gateway(config, port=port, token=token)
    except OSError as exc:
        log.error("cannot bind %s:%s: %s", config.app.host, port or config.app.port, exc)
        return 1
    info = {
        "app": "tutee",
        "version": __version__,
        "pid": os.getpid(),
        "port": gateway.port,
        "token": token,
        "started_at": time.time(),
    }
    atomic_write(state_file(), json.dumps(info, indent=2) + "\n")
    pid_file = paths.state_dir() / "daemon.pid"
    atomic_write(pid_file, str(os.getpid()))
    log.info("gateway listening on %s", gateway.url)

    def shutdown(signum: int, _frame: Any) -> None:
        log.info("signal %s received, stopping", signum)
        threading.Thread(target=gateway.shutdown, daemon=True).start()

    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(signum, shutdown)
        except (ValueError, OSError):  # pragma: no cover - non-main thread
            pass
    stop = threading.Event()
    worker = idle.Worker(config, stop)
    if config.idle.enabled:
        worker.start()
        log.info("idle training is enabled")
    try:
        gateway.serve()
    finally:
        stop.set()
        gateway.close()
        try:
            current = read_state()
            if current and current.get("pid") == os.getpid():
                state_file().unlink(missing_ok=True)
        except OSError:
            pass
        pid_file.unlink(missing_ok=True)
        log.info("gateway stopped")
    return 0
