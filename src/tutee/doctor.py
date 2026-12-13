"""Environment checks. Read-only except for creating the ledger if missing."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import socket
import sys
from dataclasses import asdict, dataclass

from . import __version__, daemon, hardware, host, ledger, models, paths, settings
from .util import human_bytes, table


@dataclass
class Check:
    name: str
    status: str
    detail: str


def _port_free(host_name: str, port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((host_name, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _gpu() -> tuple[str, str]:
    profile = hardware.detect()
    if profile.gpu.name:
        return "ok", (
            f"{profile.gpu.name} ({profile.gpu.vram_gb:.1f} GB VRAM, "
            f"driver {profile.gpu.driver or 'unknown'})"
        )
    return "warn", "no CUDA GPU detected; CPU training is slow but supported"


def _torch() -> tuple[str, str]:
    if importlib.util.find_spec("torch") is None:
        return "warn", "torch not installed (install the ML extra before training)"
    try:
        import torch

        cuda = torch.cuda.is_available()
        if cuda:
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            return "ok", f"torch {torch.__version__}; CUDA on {name} ({vram:.1f} GB)"
        return "warn", f"torch {torch.__version__}; CUDA is not available"
    except Exception as exc:  # pragma: no cover - depends on local DLLs
        return "fail", f"torch is installed but failed to import: {exc}"


def _ml() -> Check:
    missing = [
        name
        for name in ("transformers", "peft", "bitsandbytes", "accelerate", "safetensors")
        if importlib.util.find_spec(name) is None
    ]
    if not missing:
        return Check("ML packages", "ok", "transformers, peft, bitsandbytes, accelerate")
    return Check("ML packages", "warn", "missing: " + ", ".join(missing))


def run(cfg: settings.Config | None = None) -> list[Check]:
    checks: list[Check] = []
    checks.append(
        Check(
            "Tutee",
            "ok",
            f"version {__version__} on Python {platform.python_version()}",
        )
    )
    checks.append(
        Check(
            "Platform",
            "ok" if os.name == "nt" else "warn",
            f"{platform.system()} {platform.release()} ({platform.machine()})",
        )
    )
    venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    checks.append(
        Check(
            "Virtual env",
            "ok" if venv else "warn",
            sys.prefix if venv else "not in a venv; create one (see README)",
        )
    )
    checks.append(Check("Home", "ok", str(paths.home())))
    checks.append(Check("Config", "ok", str(paths.config_file())))
    profile = hardware.detect()
    checks.append(Check("Machine", "ok", profile.summary()))
    resolved = models.recommend(profile)
    try:
        cfg = cfg or settings.load()
        checks.append(
            Check(
                "Settings",
                "ok",
                f"port {cfg.app.port}, student {cfg.model.key}, strategy {cfg.fit.strategy}",
            )
        )
        if cfg.model.key == "auto":
            checks.append(
                Check(
                    "Model plan",
                    "ok",
                    f"{resolved.key}; {resolved.quant}, max_seq {resolved.max_seq}, "
                    f"rank {resolved.rank}",
                )
            )
        else:
            chosen = models.effective(cfg)
            fits = chosen.spec.vram_gb <= profile.gpu.vram_gb or not profile.has_cuda
            checks.append(
                Check(
                    "Model plan",
                    "ok" if fits else "warn",
                    f"{chosen.key}: {chosen.quant}, max_seq {chosen.max_seq}, "
                    f"needs about {chosen.spec.vram_gb:.1f} GB VRAM",
                )
            )
    except settings.ConfigError as exc:
        checks.append(Check("Settings", "fail", str(exc)))
        cfg = settings.Config.defaults()
    try:
        conn = ledger.connect()
        try:
            stats = ledger.stats(conn)
        finally:
            conn.close()
        checks.append(
            Check(
                "Ledger",
                "ok",
                f"{stats['unique']} unique captures, {stats['requests']} requests",
            )
        )
    except Exception as exc:
        checks.append(Check("Ledger", "fail", str(exc)))

    health = daemon.probe()
    if health:
        checks.append(Check("Gateway", "ok", f"running on port {health.get('port')}"))
    elif _port_free(cfg.app.host, cfg.app.port):
        checks.append(Check("Gateway", "ok", f"port {cfg.app.port} is free"))
    else:
        checks.append(
            Check("Gateway", "warn", f"port {cfg.app.port} is busy and no Tutee daemon answers")
        )

    gpu_status, gpu_detail = _gpu()
    checks.append(Check("GPU", gpu_status, gpu_detail))
    checks.append(Check("Torch", *_torch()))
    checks.append(_ml())
    git = shutil.which("git")
    checks.append(Check("Git", "ok" if git else "warn", git or "not found"))
    free = shutil.disk_usage(paths.home()).free
    checks.append(
        Check(
            "Disk",
            "ok" if free > 10 * 1024**3 else "warn",
            f"{human_bytes(free)} free at {paths.home().anchor}",
        )
    )
    try:
        claude = host.claude_path()
        if claude.exists():
            data = json.loads(claude.read_text(encoding="utf-8"))
            value = (data.get("env") or {}).get("ANTHROPIC_BASE_URL", "")
            status = "ok" if value == host.local_url(cfg) else "warn"
            checks.append(Check("Claude Code", status, value or "not linked"))
        else:
            checks.append(Check("Claude Code", "warn", "settings.json not found"))
    except (OSError, json.JSONDecodeError):
        checks.append(Check("Claude Code", "warn", "could not read settings.json"))
    try:
        codex = host.codex_path()
        if codex.exists():
            match = host._root_key(codex.read_text(encoding="utf-8"))
            value = match.group(1).strip().strip('"') if match else ""
            status = "ok" if value == host.local_url(cfg, "/openai/v1") else "warn"
            checks.append(Check("Codex", status, value or "not linked"))
        else:
            checks.append(Check("Codex", "warn", "config.toml not found"))
    except OSError:
        checks.append(Check("Codex", "warn", "could not read config.toml"))
    try:
        path = host.opencode_path()
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            providers = data.get("providers") if isinstance(data, dict) else {}
            linked = []
            for name, prefix in (("openai", "/openai/v1"), ("anthropic", "/anthropic")):
                entry = (providers or {}).get(name) or {}
                value = (entry.get("settings") or {}).get("baseURL", "")
                if value == host.local_url(cfg, prefix):
                    linked.append(name)
            checks.append(
                Check(
                    "OpenCode",
                    "ok" if linked else "warn",
                    "linked: " + ", ".join(linked) if linked else "not linked",
                )
            )
        else:
            checks.append(Check("OpenCode", "warn", "opencode.json not found"))
    except (OSError, json.JSONDecodeError, AttributeError):
        checks.append(Check("OpenCode", "warn", "could not read opencode.json"))
    auto = host.autostart_status()
    checks.append(Check("Autostart", "ok" if auto else "warn", auto or "off"))
    checks.append(
        Check(
            "Idle training",
            "ok" if cfg.idle.enabled else "warn",
            (
                f"after {cfg.idle.min_idle_minutes} min idle, "
                f"CPU <= {cfg.idle.max_cpu}%, GPU <= {cfg.idle.max_gpu}%"
            )
            if cfg.idle.enabled
            else "off",
        )
    )
    if cfg.teacher.enabled:
        repo = models.teacher_repo(cfg)
        checks.append(Check("Local teacher", "ok", repo or "enabled but no repo set"))
    else:
        checks.append(Check("Local teacher", "warn", "off; captured cloud answers are the teacher"))
    return checks


def render(checks: list[Check]) -> str:
    marks = {"ok": "[ok]", "warn": "[warn]", "fail": "[fail]"}
    rows = [[marks.get(item.status, item.status), item.name, item.detail] for item in checks]
    return table(["", "check", "detail"], rows)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="tutee doctor")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    checks = run()
    if args.json:
        print(json.dumps([asdict(item) for item in checks], indent=2))
    else:
        print(render(checks))
    return 1 if any(item.status == "fail" for item in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
