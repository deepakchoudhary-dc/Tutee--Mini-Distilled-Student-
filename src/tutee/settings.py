"""Typed configuration with a tiny TOML reader/writer.

The schema is deliberately flat and explicit. Unknown keys are errors instead of
silently ignored, because a typo in a training setting is expensive.
"""

from __future__ import annotations

import json
import logging
import sys
import tomllib
from dataclasses import dataclass, fields, is_dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from . import models, paths


class ConfigError(ValueError):
    pass


@dataclass
class App:
    port: int = 7788
    host: str = "127.0.0.1"
    upstream_anthropic: str = "https://api.anthropic.com"
    upstream_openai: str = "https://api.openai.com"
    retention_days: int = 30
    max_records: int = 20000
    capture_limit_kb: int = 8192
    verbose: bool = False


@dataclass
class Model:
    key: str = "auto"
    base: str = ""
    max_seq: int = 768
    quant: str = "nf4"
    dtype: str = "float16"


@dataclass
class Teacher:
    enabled: bool = False
    key: str = ""
    repo: str = ""
    samples: int = 2
    max_new: int = 512
    temperature: float = 0.3


@dataclass
class Idle:
    enabled: bool = True
    min_idle_minutes: int = 10
    max_cpu: int = 35
    max_gpu: int = 20
    poll_seconds: int = 60
    cooldown_hours: int = 6


@dataclass
class Fit:
    min_examples: int = 40
    min_holdout: int = 15
    holdout: float = 0.2
    epochs: int = 2
    lr: float = 0.0002
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    batch: int = 1
    accum: int = 8
    strategy: str = "sft"
    frontier: bool = True
    samples: int = 3
    replay: float = 0.25
    max_new: int = 384
    temperature: float = 0.2
    seed: int = 17


@dataclass
class Gate:
    min_match: float = 0.55
    min_format: float = 0.95
    min_margin: float = 0.03


@dataclass
class Host:
    autostart: bool = False


@dataclass
class Config:
    app: App
    model: Model
    teacher: Teacher
    idle: Idle
    fit: Fit
    gate: Gate
    host: Host

    @classmethod
    def defaults(cls) -> Config:
        return cls(App(), Model(), Teacher(), Idle(), Fit(), Gate(), Host())


SECTION_TYPES: dict[str, type] = {
    "app": App,
    "model": Model,
    "teacher": Teacher,
    "idle": Idle,
    "fit": Fit,
    "gate": Gate,
    "host": Host,
}


def _merge(target: Any, data: dict[str, Any], prefix: str) -> None:
    known = {field.name: field for field in fields(target)}
    for key, value in data.items():
        if key not in known:
            raise ConfigError(f"unknown config key: {prefix}{key}")
        current = getattr(target, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise ConfigError(f"{prefix}{key} must be a table")
            _merge(current, value, f"{prefix}{key}.")
        else:
            setattr(target, key, value)


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def validate(cfg: Config) -> Config:
    _check(1024 <= cfg.app.port <= 65535, "app.port must be between 1024 and 65535")
    _check(
        cfg.app.host in {"127.0.0.1", "localhost"},
        "app.host must be 127.0.0.1 or localhost",
    )
    for name, url in (
        ("app.upstream_anthropic", cfg.app.upstream_anthropic),
        ("app.upstream_openai", cfg.app.upstream_openai),
    ):
        _check(url.startswith(("http://", "https://")), f"{name} must be an http(s) URL")
    _check(cfg.app.retention_days >= 0, "app.retention_days must be >= 0")
    _check(cfg.app.max_records >= 0, "app.max_records must be >= 0")
    _check(cfg.app.capture_limit_kb >= 64, "app.capture_limit_kb must be >= 64")

    if not cfg.model.base:
        if cfg.model.key != "auto":
            try:
                models.get(cfg.model.key)
            except ValueError as exc:
                raise ConfigError(str(exc)) from exc
    _check(128 <= cfg.model.max_seq <= 8192, "model.max_seq must be between 128 and 8192")
    _check(cfg.model.quant in {"nf4", "none"}, "model.quant must be 'nf4' or 'none'")
    _check(
        cfg.model.dtype in {"float16", "bfloat16", "float32"},
        "model.dtype must be float16, bfloat16 or float32",
    )

    if cfg.teacher.enabled and not (cfg.teacher.repo or cfg.teacher.key):
        raise ConfigError("teacher.enabled needs teacher.repo or teacher.key")
    if cfg.teacher.key and cfg.teacher.key != "auto":
        try:
            models.get(cfg.teacher.key)
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
    _check(1 <= cfg.teacher.samples <= 5, "teacher.samples must be between 1 and 5")
    _check(cfg.teacher.max_new >= 32, "teacher.max_new must be >= 32")
    _check(0 <= cfg.teacher.temperature <= 2, "teacher.temperature must be in [0, 2]")

    _check(cfg.idle.min_idle_minutes >= 1, "idle.min_idle_minutes must be >= 1")
    _check(0 <= cfg.idle.max_cpu <= 100, "idle.max_cpu must be between 0 and 100")
    _check(0 <= cfg.idle.max_gpu <= 100, "idle.max_gpu must be between 0 and 100")
    _check(cfg.idle.poll_seconds >= 10, "idle.poll_seconds must be >= 10")
    _check(cfg.idle.cooldown_hours >= 0, "idle.cooldown_hours must be >= 0")

    _check(cfg.fit.min_examples >= 10, "fit.min_examples must be >= 10")
    _check(cfg.fit.min_holdout >= 3, "fit.min_holdout must be >= 3")
    _check(0.05 <= cfg.fit.holdout <= 0.5, "fit.holdout must be between 0.05 and 0.5")
    _check(cfg.fit.epochs >= 1, "fit.epochs must be >= 1")
    _check(cfg.fit.lr > 0, "fit.lr must be positive")
    _check(4 <= cfg.fit.rank <= 128, "fit.rank must be between 4 and 128")
    _check(cfg.fit.alpha >= 4, "fit.alpha must be >= 4")
    _check(0 <= cfg.fit.dropout < 1, "fit.dropout must be in [0, 1)")
    _check(cfg.fit.batch >= 1, "fit.batch must be >= 1")
    _check(cfg.fit.accum >= 1, "fit.accum must be >= 1")
    _check(cfg.fit.strategy in {"sft", "opd"}, "fit.strategy must be 'sft' or 'opd'")
    _check(cfg.fit.samples >= 2, "fit.samples must be >= 2")
    _check(0 <= cfg.fit.replay <= 1, "fit.replay must be in [0, 1]")
    _check(cfg.fit.max_new >= 32, "fit.max_new must be >= 32")
    _check(0 <= cfg.fit.temperature <= 2, "fit.temperature must be in [0, 2]")

    for key in ("min_match", "min_format", "min_margin"):
        value = getattr(cfg.gate, key)
        _check(0 <= value <= 1, f"gate.{key} must be in [0, 1]")
    return cfg


def load(path: Path | None = None, *, required: bool = False) -> Config:
    target = path or paths.config_file()
    if not target.exists():
        if required:
            raise ConfigError(f"no config at {target}; run 'tutee setup' first")
        return Config.defaults()
    try:
        body = tomllib.loads(target.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {target}: {exc}") from exc
    cfg = Config.defaults()
    _merge(cfg, body, "")
    return validate(cfg)


def _value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(_value(item) for item in value) + "]"
    raise ConfigError(f"cannot write config value of type {type(value).__name__}")


COMMENTS = {
    "app": "local capture gateway and retention",
    "model": "student model; 'auto' follows the detected hardware",
    "teacher": "optional local teacher that adds practice answers while idle",
    "idle": "background training only when the machine is quiet",
    "fit": "training recipe; auto mode sizes these for the detected GPU",
    "gate": "a run is adoptable only when it clears all of these",
    "host": "per-user Windows integration",
}


def dumps(cfg: Config) -> str:
    lines = [
        "# Tutee configuration",
        "# Edit by hand or use 'tutee setup' / 'tutee model use'.",
        "",
    ]
    for section in SECTION_TYPES:
        value = getattr(cfg, section)
        lines.append(f"# {COMMENTS[section]}")
        lines.append(f"[{section}]")
        for field in fields(value):
            item = getattr(value, field.name)
            if is_dataclass(item):  # pragma: no cover - schema is one level deep
                raise ConfigError("nested tables are not supported")
            lines.append(f"{field.name} = {_value(item)}")
        lines.append("")
    return "\n".join(lines)


def save(cfg: Config, path: Path | None = None) -> Path:
    validate(cfg)
    target = path or paths.config_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dumps(cfg), encoding="utf-8")
    return target


def initialize_logging(verbose: bool = False) -> None:
    root = logging.getLogger("tutee")
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    if root.handlers:
        for handler in root.handlers:
            handler.setLevel(root.level)
        return
    paths.ensure()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    file_handler = RotatingFileHandler(
        paths.logs_dir() / "tutee.log",
        maxBytes=2 * 1024 * 1024,
        backupCount=2,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)
    if sys.stderr is not None:
        stream = logging.StreamHandler()
        stream.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        root.addHandler(stream)
    root.propagate = False
