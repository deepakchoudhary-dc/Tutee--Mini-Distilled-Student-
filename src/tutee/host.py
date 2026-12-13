"""Windows-native host integration: client config, autostart, git hook."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import paths, settings
from .settings import Config
from .util import atomic_write

MARKER = "# tutee:commit-message-hook"


class HostError(ValueError):
    pass


def user_home() -> Path:
    return Path.home()


def claude_path(home: Path | None = None) -> Path:
    return (home or user_home()) / ".claude" / "settings.json"


def codex_path(home: Path | None = None) -> Path:
    return (home or user_home()) / ".codex" / "config.toml"


def opencode_path(home: Path | None = None) -> Path:
    return (home or user_home()) / ".config" / "opencode" / "opencode.json"


def local_url(cfg: Config, prefix: str = "") -> str:
    return f"http://127.0.0.1:{cfg.app.port}{prefix}"


def _backup(path: Path) -> Path | None:
    if not path.exists():
        return None
    backup = path.with_name(path.name + ".tutee.bak")
    if not backup.exists():
        backup.write_bytes(path.read_bytes())
    return backup


def link_claude(cfg: Config, *, force: bool = False, home: Path | None = None) -> Path:
    path = claude_path(home)
    data: dict[str, Any] = {}
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise HostError(f"{path} is not valid JSON: {exc}") from exc
        if isinstance(loaded, dict):
            data = loaded
        else:
            raise HostError(f"{path} must contain a JSON object")
    env = data.setdefault("env", {})
    if not isinstance(env, dict):
        raise HostError(f"{path}: 'env' must be an object")
    current = env.get("ANTHROPIC_BASE_URL")
    wanted = local_url(cfg)
    if current and current != wanted and not force:
        raise HostError(
            f"ANTHROPIC_BASE_URL is already set to {current}; use --force to replace it"
        )
    if current == wanted:
        return path
    _backup(path)
    env["ANTHROPIC_BASE_URL"] = wanted
    atomic_write(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return path


def unlink_claude(cfg: Config, *, home: Path | None = None) -> bool:
    path = claude_path(home)
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    env = data.get("env") if isinstance(data, dict) else None
    if not isinstance(env, dict):
        return False
    if env.get("ANTHROPIC_BASE_URL") != local_url(cfg):
        return False
    env.pop("ANTHROPIC_BASE_URL", None)
    if not env:
        data.pop("env", None)
    _backup(path)
    atomic_write(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return True


ROOT_KEY = re.compile(r"(?m)^[ \t]*openai_base_url[ \t]*=[ \t]*(.+?)[ \t]*$")


def _root_key(text: str) -> re.Match[str] | None:
    first_table = re.search(r"(?m)^[ \t]*\[", text)
    boundary = first_table.start() if first_table else len(text)
    return ROOT_KEY.search(text[:boundary])


def link_codex(cfg: Config, *, force: bool = False, home: Path | None = None) -> Path:
    path = codex_path(home)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    wanted = local_url(cfg, "/openai/v1")
    match = _root_key(text)
    if match:
        current = match.group(1).strip().strip('"').strip("'")
        if current == wanted:
            return path
        if not force:
            raise HostError(
                f"openai_base_url is already set to {current}; use --force to replace it"
            )
        text = text[: match.start()] + text[match.end() :]
    _backup(path)
    text = f'openai_base_url = "{wanted}"\n' + text.lstrip("\n")
    atomic_write(path, text.rstrip() + "\n")
    return path


def unlink_codex(cfg: Config, *, home: Path | None = None) -> bool:
    path = codex_path(home)
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    match = _root_key(text)
    if not match:
        return False
    current = match.group(1).strip().strip('"').strip("'")
    if current != local_url(cfg, "/openai/v1"):
        return False
    _backup(path)
    text = text[: match.start()] + text[match.end() :]
    atomic_write(path, text.lstrip("\n").rstrip() + "\n")
    return True


def _opencode_url(cfg: Config, provider: str) -> str:
    return local_url(cfg, "/anthropic" if provider == "anthropic" else "/openai/v1")


def _read_opencode(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HostError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise HostError(f"{path} must contain a JSON object")
    return data


def link_opencode(
    cfg: Config, *, provider: str = "openai", force: bool = False, home: Path | None = None
) -> Path:
    if provider not in {"openai", "anthropic"}:
        raise HostError("OpenCode provider must be 'openai' or 'anthropic'")
    path = opencode_path(home)
    data = _read_opencode(path)
    providers = data.setdefault("providers", {})
    if not isinstance(providers, dict):
        raise HostError(f"{path}: 'providers' must be an object")
    entry = providers.setdefault(provider, {})
    if not isinstance(entry, dict):
        raise HostError(f"{path}: providers.{provider} must be an object")
    settings_obj = entry.setdefault("settings", {})
    if not isinstance(settings_obj, dict):
        raise HostError(f"{path}: providers.{provider}.settings must be an object")
    current = settings_obj.get("baseURL")
    wanted = _opencode_url(cfg, provider)
    if current and current != wanted and not force:
        raise HostError(
            f"OpenCode {provider} baseURL is already set to {current}; "
            "use --force to replace it"
        )
    if current == wanted:
        return path
    _backup(path)
    settings_obj["baseURL"] = wanted
    atomic_write(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return path


def unlink_opencode(
    cfg: Config, *, provider: str = "openai", home: Path | None = None
) -> bool:
    path = opencode_path(home)
    data = _read_opencode(path)
    providers = data.get("providers")
    entry = providers.get(provider) if isinstance(providers, dict) else None
    settings_obj = entry.get("settings") if isinstance(entry, dict) else None
    if not isinstance(settings_obj, dict):
        return False
    if settings_obj.get("baseURL") != _opencode_url(cfg, provider):
        return False
    _backup(path)
    settings_obj.pop("baseURL", None)
    if not settings_obj:
        entry.pop("settings", None)
    if not entry:
        providers.pop(provider, None)
    if not providers:
        data.pop("providers", None)
    atomic_write(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return True


def link(which: str, cfg: Config, *, force: bool = False, home: Path | None = None) -> Path:
    if which == "claude":
        return link_claude(cfg, force=force, home=home)
    if which == "codex":
        return link_codex(cfg, force=force, home=home)
    if which.startswith("opencode"):
        provider = "anthropic" if which.endswith("anthropic") else "openai"
        return link_opencode(cfg, provider=provider, force=force, home=home)
    raise HostError("choose 'claude', 'codex', 'opencode-openai' or 'opencode-anthropic'")


def unlink(which: str, cfg: Config, *, home: Path | None = None) -> bool:
    if which == "claude":
        return unlink_claude(cfg, home=home)
    if which == "codex":
        return unlink_codex(cfg, home=home)
    if which.startswith("opencode"):
        provider = "anthropic" if which.endswith("anthropic") else "openai"
        return unlink_opencode(cfg, provider=provider, home=home)
    raise HostError("choose 'claude', 'codex', 'opencode-openai' or 'opencode-anthropic'")


def autostart_command() -> str:
    executable = Path(sys.executable)
    pythonw = executable.with_name("pythonw.exe") if os.name == "nt" else executable
    source = Path(__file__).resolve().parents[1]
    launcher = paths.state_dir() / "autostart.cmd"
    body = (
        "@echo off\r\n"
        f'set "PYTHONPATH={source};%PYTHONPATH%"\r\n'
        f'start "" "{pythonw}" -m tutee daemon\r\n'
    )
    atomic_write(launcher, body, newline="\r\n")
    return f'"{launcher}"'


def autostart_on(cfg: Config) -> str:
    if os.name != "nt":
        raise HostError("autostart is Windows-only")
    import winreg

    command = autostart_command()
    key = winreg.OpenKey(
        winreg.HKEY_CURRENT_USER,
        r"Software\Microsoft\Windows\CurrentVersion\Run",
        0,
        winreg.KEY_SET_VALUE,
    )
    try:
        winreg.SetValueEx(key, "Tutee", 0, winreg.REG_SZ, command)
    finally:
        winreg.CloseKey(key)
    cfg.host.autostart = True
    settings.save(cfg)
    return command


def autostart_off(cfg: Config) -> None:
    if os.name != "nt":
        raise HostError("autostart is Windows-only")
    import winreg

    key = winreg.OpenKey(
        winreg.HKEY_CURRENT_USER,
        r"Software\Microsoft\Windows\CurrentVersion\Run",
        0,
        winreg.KEY_SET_VALUE,
    )
    try:
        try:
            winreg.DeleteValue(key, "Tutee")
        except FileNotFoundError:
            pass
    finally:
        winreg.CloseKey(key)
    cfg.host.autostart = False
    settings.save(cfg)


def autostart_status() -> str | None:
    if os.name != "nt":
        return None
    import winreg

    try:
        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Run",
            0,
            winreg.KEY_QUERY_VALUE,
        )
    except FileNotFoundError:
        return None
    try:
        value, _kind = winreg.QueryValueEx(key, "Tutee")
        return str(value)
    except FileNotFoundError:
        return None
    finally:
        winreg.CloseKey(key)


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    if result.returncode != 0:
        raise HostError(result.stderr.strip() or "git command failed")
    return result.stdout


def repo_root(repo: str | Path | None = None) -> Path:
    path = Path(repo or Path.cwd()).resolve()
    try:
        root = _git(path, "rev-parse", "--show-toplevel").strip()
    except (OSError, subprocess.SubprocessError, HostError) as exc:
        raise HostError(f"{path} is not a git repository") from exc
    return Path(root)


def hook_path(repo: str | Path | None = None) -> Path:
    root = repo_root(repo)
    relative = _git(root, "rev-parse", "--git-path", "hooks/prepare-commit-msg").strip()
    return (root / relative).resolve()


def hook_script() -> str:
    executable = Path(sys.executable).as_posix()
    source = Path(__file__).resolve().parents[1].as_posix()
    return (
        "#!/bin/sh\n"
        f"{MARKER}\n"
        "# Fills an empty commit message, then never blocks the commit.\n"
        f'PYTHONPATH="{source}${{PYTHONPATH:+:$PYTHONPATH}}"; export PYTHONPATH\n'
        f'exec "{executable}" -m tutee.hook --file "$1" --repo "$PWD"\n'
    )


def install_hook(repo: str | Path | None = None) -> dict[str, str]:
    path = hook_path(repo)
    if path.exists():
        existing = path.read_text(encoding="utf-8", errors="replace")
        if MARKER not in existing:
            raise HostError(
                f"another prepare-commit-msg hook exists at {path}; "
                "move it aside before installing Tutee's hook"
            )
    atomic_write(path, hook_script(), newline="\n")
    try:
        os.chmod(path, 0o755)
    except OSError:
        pass
    return {"hook": str(path)}


def uninstall_hook(repo: str | Path | None = None) -> bool:
    path = hook_path(repo)
    if not path.exists():
        return False
    if MARKER not in path.read_text(encoding="utf-8", errors="replace"):
        return False
    path.unlink()
    return True


def hook_installed(repo: str | Path | None = None) -> bool:
    try:
        path = hook_path(repo)
    except HostError:
        return False
    return path.exists() and MARKER in path.read_text(encoding="utf-8", errors="replace")


def is_empty_message(text: str) -> bool:
    for line in text.splitlines():
        value = line.strip()
        if value and not value.startswith("#"):
            return False
    return True


def run_hook(file: str, repo: str) -> int:
    settings.initialize_logging()
    target = Path(file)
    if not target.is_absolute():
        target = Path(repo) / target
    try:
        existing = target.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0
    if not is_empty_message(existing):
        return 0
    try:
        cfg = settings.load()
    except settings.ConfigError:
        return 0
    root = Path(repo).resolve()
    try:
        diff = _git(root, "diff", "--cached", "--no-color", "--unified=3", "--", ".")
    except HostError:
        return 0
    if not diff.strip():
        return 0
    diff = diff[:16000]
    from . import handoff, ledger

    conn = ledger.connect()
    try:
        message = handoff.commit_message(cfg, conn, diff)
    except Exception as exc:  # a hook must never block the commit
        import logging

        logging.getLogger("tutee.hook").warning("commit message hook failed: %s", exc)
        return 0
    finally:
        conn.close()
    if not message:
        return 0
    try:
        target.write_text(message, encoding="utf-8", newline="\n")
    except OSError:
        return 0
    return 0
