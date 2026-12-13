"""Where Tutee keeps its state. One override, no hidden magic."""

from __future__ import annotations

import os
from pathlib import Path

APP = "Tutee"


def home() -> Path:
    override = os.environ.get("TUTEE_HOME")
    if override:
        return Path(override).expanduser().resolve()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Local"
        return root / APP
    base = os.environ.get("XDG_DATA_HOME")
    root = Path(base) if base else Path.home() / ".local" / "share"
    return root / "tutee"


def config_file() -> Path:
    return home() / "config.toml"


def ledger_file() -> Path:
    return home() / "ledger.db"


def runs_dir() -> Path:
    return home() / "runs"


def models_dir() -> Path:
    return home() / "models"


def teacher_dir() -> Path:
    return home() / "teacher"


def logs_dir() -> Path:
    return home() / "logs"


def state_dir() -> Path:
    return home() / "state"


def ensure() -> None:
    for path in (home(), runs_dir(), models_dir(), teacher_dir(), logs_dir(), state_dir()):
        path.mkdir(parents=True, exist_ok=True)
