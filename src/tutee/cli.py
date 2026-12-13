"""Command line surface. Plain argparse, no hidden framework."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import textwrap
import traceback
from pathlib import Path

from . import (
    __version__,
    curriculum,
    daemon,
    doctor,
    handoff,
    hardware,
    host,
    idle,
    ledger,
    models,
    paths,
    review,
    runtime,
    settings,
    teacher,
)
from .util import table, write_json


class CliError(ValueError):
    pass


def _cfg() -> settings.Config:
    return settings.load()


def _conn():
    return ledger.connect()


def _source_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _trainer_env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(_source_root()) + (os.pathsep + existing if existing else "")
    return env


def _split_command(value: str) -> list[str]:
    raw = shlex.split(value, posix=False)
    return [
        token[1:-1]
        if len(token) >= 2 and token[0] == token[-1] and token[0] in {"'", '"'}
        else token
        for token in raw
    ]


def _run_trainer(job: Path, cwd: Path) -> int:
    override = os.environ.get("TUTEE_TRAINER")
    if override:
        command = _split_command(override)
        if command and os.sep in command[0] and not os.path.isabs(command[0]):
            command[0] = str(Path(command[0]).resolve())
    else:
        command = [sys.executable, "-m", "tutee.trainer"]
    command.append(str(job))
    print(f"training: {' '.join(command)}")
    try:
        return subprocess.run(command, cwd=str(cwd), env=_trainer_env()).returncode
    except OSError as exc:
        raise CliError(f"could not start the trainer: {exc}") from exc


def _fmt(value: float | int | None, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def cmd_setup(args: argparse.Namespace) -> int:
    cfg = settings.load()
    if args.port:
        cfg.app.port = args.port
    if args.model:
        if args.model == "auto":
            cfg.model.key = "auto"
            cfg.model.base = ""
        else:
            models.get(args.model)
            cfg.model.key = args.model
            cfg.model.base = ""
    settings.validate(cfg)
    resolved = models.effective(cfg)
    paths.ensure()
    if not args.yes:
        print("Tutee will write:")
        print(f"  config   {paths.config_file()}")
        print(f"  ledger   {paths.ledger_file()}")
        print(f"  data     {paths.home()}")
        print(f"  gateway  http://{cfg.app.host}:{cfg.app.port}")
        print(f"  model    {resolved.key}: {resolved.repo}")
        print(f"  sizing   {resolved.reason}")
        answer = input("Continue? [Y/n] ").strip().lower()
        if answer not in {"", "y", "yes"}:
            print("aborted")
            return 0
    settings.save(cfg)
    conn = ledger.connect()
    conn.close()
    print(f"config written to {paths.config_file()}")
    print(f"ledger ready at {paths.ledger_file()}")
    print(f"student: {resolved.key} ({resolved.repo})")
    print(f"sizing:  {resolved.reason}")
    if args.link:
        for which in args.link:
            try:
                target = host.link(which, cfg, force=args.force)
                print(f"linked {which}: {target}")
            except host.HostError as exc:
                print(f"warning: {which} not linked: {exc}", file=sys.stderr)
    print()
    print("Next:")
    print("  1. tutee doctor")
    print("  2. tutee capture start")
    print("  3. tutee host link claude")
    if runtime.missing_packages():
        print("  4. install the ML stack (README) before the first training run")
    else:
        print("  4. training stack ready")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    checks = doctor.run()
    if args.json:
        print(json.dumps([check.__dict__ for check in checks], indent=2))
    else:
        print(doctor.render(checks))
    return 1 if any(check.status == "fail" for check in checks) else 0


def cmd_capture_start(args: argparse.Namespace) -> int:
    cfg = _cfg()
    port = args.port or cfg.app.port
    if not 1024 <= port <= 65535:
        raise CliError("port must be between 1024 and 65535")
    existing = daemon.probe()
    if existing:
        running = int(existing.get("port") or port)
        if args.port and args.port != running:
            raise CliError(
                f"the gateway is already running on port {running}; "
                "stop it before choosing another port"
            )
        port = running
        print(f"already running on port {port}")
    else:
        if args.port and args.port != cfg.app.port:
            cfg.app.port = args.port
            settings.save(cfg)
        ok, message = daemon.start(port)
        print(message)
        if not ok:
            return 1
    print(f"proxy: http://127.0.0.1:{port}")
    print(f"openai-compatible base:  http://127.0.0.1:{port}/openai/v1")
    print(f"anthropic-compatible base: http://127.0.0.1:{port}/anthropic")
    print(f"claude env: ANTHROPIC_BASE_URL=http://127.0.0.1:{port}")
    print(f'codex key: openai_base_url = "http://127.0.0.1:{port}/openai/v1"')
    print("other CLIs: point their OpenAI or Anthropic base URL at the matching proxy URL")
    return 0


def cmd_capture_stop(_args: argparse.Namespace) -> int:
    ok, message = daemon.stop()
    print(message)
    return 0 if ok else 1


def cmd_capture_status(_args: argparse.Namespace) -> int:
    health = daemon.probe()
    if not health:
        print("gateway: stopped")
        return 0
    stats = health.get("stats") or {}
    print(f"gateway: running on http://127.0.0.1:{health.get('port')} (pid {health.get('pid')})")
    print(f"uptime:  {health.get('uptime_s')}s")
    print(f"captures: {stats.get('unique', 0)} unique / {stats.get('requests', 0)} requests")
    return 0


def cmd_capture_autostart(args: argparse.Namespace) -> int:
    cfg = _cfg()
    if args.action == "on":
        command = host.autostart_on(cfg)
        print(f"autostart enabled: {command}")
    elif args.action == "off":
        host.autostart_off(cfg)
        print("autostart disabled")
    else:
        value = host.autostart_status()
        print(value or "autostart: off")
    return 0


def cmd_capture_logs(args: argparse.Namespace) -> int:
    path = paths.logs_dir() / "daemon.log"
    if not path.exists():
        print("no daemon log yet")
        return 0
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    print("\n".join(lines[-args.lines :]))
    return 0


def _topic_rows(conn, topic: str | None = None) -> list[list[str]]:
    rows = []
    for item in ledger.topics(conn):
        if topic and item["slug"] != topic:
            continue
        rows.append(
            [
                item["slug"],
                item["label"][:32],
                str(item["captures"]),
                str(item["requests"]),
                (item["last_seen"] or "-")[:19],
            ]
        )
    return rows


def cmd_report(args: argparse.Namespace) -> int:
    conn = _conn()
    try:
        stats = ledger.stats(conn, args.topic)
        print(f"Tutee report  {paths.home()}")
        scope = f" / {args.topic}" if args.topic else ""
        print(f"captures: {stats['unique']} unique, {stats['requests']} requests{scope}")
        deployments = ledger.deployments(conn)
        if deployments:
            print("adopted:  " + ", ".join(f"{d['topic']} ({d['run_id']})" for d in deployments))
        print()
        print("topics")
        print(
            table(
                ["slug", "label", "unique", "requests", "last seen"],
                _topic_rows(conn, args.topic),
            )
        )
        recent = ledger.recent(conn, args.limit)
        if args.topic:
            recent = [row for row in recent if row["topic"] == args.topic]
        if recent:
            print()
            print("recent")
            print(
                table(
                    ["id", "when", "source", "client", "topic", "preview"],
                    [
                        [
                            str(row["id"]),
                            row["created_at"][:19],
                            row["source"],
                            row["client"][:12],
                            row["topic"][:18],
                            " ".join(row["preview"].split())[:55],
                        ]
                        for row in recent
                    ],
                )
            )
        runs = ledger.runs(conn, args.topic)
        if runs:
            print()
            print("runs")
            rows = []
            for run in runs:
                scores = (run.get("metrics") or {}).get("scores") or {}
                rows.append(
                    [
                        run["id"],
                        run["topic"][:18],
                        run["status"],
                        _fmt(scores.get("match")),
                        _fmt(scores.get("fmt")),
                        run["created_at"][:19],
                    ]
                )
            print(table(["run", "topic", "status", "match", "format", "when"], rows))
        if not runs and not stats["unique"]:
            print()
            print("No captures yet. Start the gateway, then use Claude Code or Codex normally:")
            print("  tutee capture start")
            print("  tutee host link claude")
    finally:
        conn.close()
    return 0


def cmd_topics_list(args: argparse.Namespace) -> int:
    conn = _conn()
    try:
        print(table(["slug", "label", "unique", "requests", "last seen"], _topic_rows(conn)))
    finally:
        conn.close()
    return 0


def cmd_topics_rename(args: argparse.Namespace) -> int:
    conn = _conn()
    try:
        if not ledger.rename_topic(conn, args.slug, args.label):
            raise CliError(f"unknown topic '{args.slug}'")
        print(f"renamed {args.slug} -> {args.label}")
    finally:
        conn.close()
    return 0


def cmd_topics_merge(args: argparse.Namespace) -> int:
    conn = _conn()
    try:
        if not any(item["slug"] == args.target for item in ledger.topics(conn)):
            raise CliError(f"unknown target topic '{args.target}'")
        ledger.merge_topics(conn, args.source, args.target)
        print(f"merged {args.source} into {args.target}")
    finally:
        conn.close()
    return 0


def cmd_topics_show(args: argparse.Namespace) -> int:
    conn = _conn()
    try:
        rows = ledger.captures(conn, args.slug, limit=args.limit)
        if not rows:
            raise CliError(f"no captures for '{args.slug}'")
        for row in rows:
            print(f"[{row['id']}] {row['created_at'][:19]}  {row['source']}  {row['client']}")
            print(textwrap.indent(" ".join(row["instruction"].split())[:500], "  ask:  "))
            print(textwrap.indent(" ".join(row["answer"].split())[:500], "  answer: "))
            print()
    finally:
        conn.close()
    return 0


def _job(cfg: settings.Config, plan: curriculum.Plan) -> dict:
    resolved = models.effective(cfg)
    return {
        "run_id": plan.run_id,
        "topic": plan.topic,
        "base": plan.manifest["base"],
        "data_dir": str(plan.directory / "data"),
        "adapter_dir": str(plan.directory / "adapter"),
        "strategy": cfg.fit.strategy,
        "seed": cfg.fit.seed,
        "epochs": cfg.fit.epochs,
        "lr": cfg.fit.lr,
        "rank": resolved.rank,
        "alpha": cfg.fit.alpha,
        "dropout": cfg.fit.dropout,
        "batch": resolved.batch,
        "accum": cfg.fit.accum,
        "max_seq": resolved.max_seq,
        "quant": resolved.quant,
        "dtype": resolved.dtype,
    }


def cmd_train(args: argparse.Namespace) -> int:
    cfg = _cfg()
    if args.strategy:
        cfg.fit.strategy = args.strategy
    if args.no_frontier:
        cfg.fit.frontier = False
    if cfg.fit.strategy != "sft":
        raise CliError(
            "strategy 'opd' is reserved for the token-level on-policy path and is not "
            "enabled in this build; use the default 'sft' with frontier filtering"
        )
    run_id = ledger.make_run_id(args.topic)
    sampler = None
    if cfg.fit.frontier and not args.dry_run:
        if runtime.missing_packages():
            print("warning: ML stack is not installed; skipping the frontier check")
        else:
            sampler = runtime.Sampler(cfg)
            print("checking the student frontier (this loads the base model once)")
    conn = _conn()
    try:
        try:
            plan = curriculum.prepare(
                conn,
                cfg,
                args.topic,
                run_id,
                sampler=sampler,
                progress=print,
            )
        finally:
            if sampler:
                sampler.close()
        ledger.new_run(
            conn,
            topic=args.topic,
            base=plan.manifest["base"],
            strategy=cfg.fit.strategy,
            data_dir=plan.directory / "data",
            manifest=plan.manifest,
            run_id=run_id,
        )
        print()
        print(f"run:      {run_id}")
        print(f"topic:    {args.topic}")
        print(f"train:    {len(plan.train)} examples")
        print(f"holdout:  {len(plan.holdout)} examples")
        print(f"frontier: {plan.manifest['dropped_mastered']} mastered examples dropped")
        print(f"replay:   {plan.manifest['replay_added']} examples")
        print(f"teacher:  {plan.manifest['teacher_added']} examples")
        print(f"data:     {plan.directory}")
        if args.dry_run:
            ledger.update_run(conn, run_id, status="planned", note="dry run")
            print("dry run: no training started")
            return 0
        job_path = plan.directory / "job.json"
        write_json(job_path, _job(cfg, plan))
        ledger.update_run(
            conn,
            run_id,
            status="training",
            data_dir=str(plan.directory / "data"),
            manifest=plan.manifest,
        )
    finally:
        conn.close()
    try:
        code = _run_trainer(job_path, plan.directory)
    except CliError:
        conn = _conn()
        try:
            ledger.update_run(conn, run_id, status="failed", note="trainer did not start")
        finally:
            conn.close()
        raise
    conn = _conn()
    try:
        if code != 0:
            ledger.update_run(conn, run_id, status="failed", note=f"trainer exit {code}")
            print(f"training failed with exit code {code}", file=sys.stderr)
            return code
        adapter = plan.directory / "adapter"
        ledger.update_run(
            conn,
            run_id,
            status="trained",
            adapter_dir=str(adapter),
            note="waiting for grade",
        )
    finally:
        conn.close()
    print()
    print(f"trained: {run_id}")
    if args.grade:
        return cmd_grade(argparse.Namespace(run=run_id, json=False))
    print(f"next:    tutee grade {run_id}")
    return 0


def cmd_grade(args: argparse.Namespace) -> int:
    cfg = _cfg()
    conn = _conn()
    try:
        run = ledger.get_run(conn, args.run)
        if not run:
            raise CliError(f"unknown run '{args.run}'")
        result = review.grade(
            conn,
            cfg,
            run,
            progress=None if args.json else print,
        )
    finally:
        conn.close()
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    scores = result["scores"]
    base = result["base_scores"]
    print()
    print(table(
        ["metric", "student", "base"],
        [
            ["match", _fmt(scores.get("match")), _fmt(base.get("match"))],
            ["format", _fmt(scores.get("fmt")), _fmt(base.get("fmt"))],
            ["holdout", str(scores.get("n", 0)), "-"],
        ],
    ))
    if result["reasons"]:
        print()
        print("not ready:")
        for reason in result["reasons"]:
            print(f"  - {reason}")
    else:
        print()
        print(f"ready: tutee adopt {args.run}")
    if result.get("samples"):
        print()
        print("worst samples")
        for sample in result["samples"][:3]:
            print(f"  match {sample['match']:.3f}")
            print(textwrap.indent(" ".join(sample["expected"].split())[:300], "    expected: "))
            print(textwrap.indent(" ".join(sample["got"].split())[:300], "    got:      "))
    return 0


def cmd_adopt(args: argparse.Namespace) -> int:
    cfg = _cfg()
    conn = _conn()
    try:
        run = ledger.get_run(conn, args.run)
        if not run:
            raise CliError(f"unknown run '{args.run}'")
        if args.hook and run["topic"] != "commit-message":
            raise CliError("--hook only makes sense for a commit-message run")
        result = handoff.adopt(
            conn,
            cfg,
            args.run,
            install_hook=args.hook,
            repo=args.repo or Path.cwd(),
        )
    finally:
        conn.close()
    print(f"adopted {result['topic']} from {result['run']}")
    print(f"adapter: {result['adapter']}")
    if "hook" in result:
        print(f"hook:    {result['hook']}")
    print(f"try:     tutee ask {result['topic']}")
    return 0


def cmd_release(args: argparse.Namespace) -> int:
    conn = _conn()
    try:
        removed = handoff.release(conn, args.topic)
    finally:
        conn.close()
    if removed:
        print(f"released {args.topic}; cloud handling is back")
    else:
        print(f"no adapter was adopted for {args.topic}")
    if args.hook:
        try:
            if host.uninstall_hook(args.repo or Path.cwd()):
                print("removed the Tutee prepare-commit-msg hook")
        except host.HostError as exc:
            print(f"hook: {exc}", file=sys.stderr)
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    text = args.text
    if not text:
        if sys.stdin.isatty():
            raise CliError("provide text as an argument or pipe it on stdin")
        text = sys.stdin.read()
    if not text.strip():
        raise CliError("empty prompt")
    cfg = _cfg()
    conn = _conn()
    try:
        answer = handoff.ask(cfg, conn, args.topic, text, max_new=args.max_new)
    finally:
        conn.close()
    print(answer)
    return 0


def cmd_teach(args: argparse.Namespace) -> int:
    cfg = _cfg()
    conn = _conn()
    try:
        result = teacher.augment(
            conn,
            cfg,
            args.topic,
            progress=None if args.json else print,
            limit=args.limit,
        )
    finally:
        conn.close()
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"teacher added {result['added']} examples, skipped {result['skipped']}")
        print(f"file: {result['file']}")
        print("the next training run uses them; they never enter the holdout")
    return 0


def cmd_idle_status(args: argparse.Namespace) -> int:
    value = idle.status(_cfg())
    if args.json:
        print(json.dumps(value, indent=2))
    else:
        print(idle.render(value))
    return 0


def cmd_idle_run(_args: argparse.Namespace) -> int:
    cfg = _cfg()
    print("checking whether the machine is quiet...")
    item = idle.tick(cfg)
    if not item:
        print("nothing started; see 'tutee idle status'")
        return 0
    print(f"finished {item['action']} {item['topic']}; log: {item['log']}")
    return 0


def cmd_records_prune(args: argparse.Namespace) -> int:
    cfg = _cfg()
    days = args.days if args.days is not None else cfg.app.retention_days
    maximum = args.max if args.max is not None else cfg.app.max_records
    conn = _conn()
    try:
        old, overflow = ledger.prune(conn, days, maximum)
        stats = ledger.stats(conn)
    finally:
        conn.close()
    print(f"removed {old} aged and {overflow} overflow captures")
    print(f"remaining: {stats['unique']} unique / {stats['requests']} requests")
    return 0


def cmd_records_purge(args: argparse.Namespace) -> int:
    if daemon.probe():
        raise CliError("stop the gateway first: tutee capture stop")
    if not args.yes:
        print("This deletes every capture, teacher example, run, adapter, and deployment.")
        if input("Type 'purge' to continue: ").strip() != "purge":
            print("aborted")
            return 0
    conn = _conn()
    try:
        counts = ledger.purge(conn)
    finally:
        conn.close()
    runs = paths.runs_dir()
    teacher_data = paths.teacher_dir()
    for directory in (runs, teacher_data):
        if directory.exists():
            shutil.rmtree(directory, ignore_errors=True)
    paths.ensure()
    print(
        "purged: "
        + ", ".join(f"{key} {value}" for key, value in counts.items())
    )
    print(f"run files removed from {runs}")
    print(f"teacher examples removed from {teacher_data}")
    return 0


def cmd_hook_install(args: argparse.Namespace) -> int:
    result = host.install_hook(args.repo or Path.cwd())
    print(f"installed hook at {result['hook']}")
    print("it only fills an empty commit message; after 'tutee release' it does nothing")
    return 0


def cmd_hook_uninstall(args: argparse.Namespace) -> int:
    if host.uninstall_hook(args.repo or Path.cwd()):
        print("removed the Tutee hook")
    else:
        print("no Tutee hook found")
    return 0


def cmd_hook_status(args: argparse.Namespace) -> int:
    print("installed" if host.hook_installed(args.repo or Path.cwd()) else "not installed")
    return 0


def cmd_model_list(_args: argparse.Namespace) -> int:
    cfg = _cfg()
    profile = hardware.detect()
    print(profile.summary())
    resolved = models.recommend(profile)
    print(f"auto: {resolved.key} ({resolved.repo}); {resolved.reason}")
    print()
    rows = []
    for key, spec in models.CATALOG.items():
        marker = "*" if key == cfg.model.key else ""
        if cfg.model.key == "auto" and key == resolved.key:
            marker = "*"
        rows.append(
            [
                marker,
                key,
                spec.params,
                f"{spec.download_gb:.1f} GB",
                f"{spec.vram_gb:.1f} GB",
                spec.note,
            ]
        )
    print(table(["", "key", "params", "download", "QLoRA VRAM", "note"], rows))
    return 0


def cmd_model_use(args: argparse.Namespace) -> int:
    cfg = _cfg()
    if args.key == "auto":
        cfg.model.key = "auto"
        cfg.model.base = ""
    else:
        spec = models.get(args.key)
        cfg.model.key = spec.key
        cfg.model.base = ""
    settings.save(cfg)
    resolved = models.effective(cfg)
    print(f"model set to {resolved.key}: {resolved.repo}")
    print(resolved.reason)
    return 0


def cmd_model_custom(args: argparse.Namespace) -> int:
    cfg = _cfg()
    cfg.model.key = "auto"
    cfg.model.base = args.repo.strip()
    settings.save(cfg)
    print(f"model set to custom repo: {cfg.model.base}")
    print("set model.max_seq and model.quant if the defaults do not fit")
    return 0


def cmd_host_link(args: argparse.Namespace) -> int:
    cfg = _cfg()
    target = host.link(args.which, cfg, force=args.force)
    print(f"linked {args.which}: {target}")
    return 0


def cmd_host_unlink(args: argparse.Namespace) -> int:
    cfg = _cfg()
    removed = host.unlink(args.which, cfg)
    print(f"{args.which}: {'unlinked' if removed else 'was not linked to Tutee'}")
    return 0


def cmd_host_status(_args: argparse.Namespace) -> int:
    cfg = _cfg()
    claude = host.claude_path()
    codex = host.codex_path()
    opencode = host.opencode_path()
    print(f"claude settings: {claude}")
    print(f"codex config:    {codex}")
    print(f"opencode config: {opencode}")
    print(f"gateway:         {host.local_url(cfg)}")
    print(f"openai proxy:    {host.local_url(cfg, '/openai/v1')}")
    print(f"anthropic proxy: {host.local_url(cfg, '/anthropic')}")
    print(f"autostart:       {host.autostart_status() or 'off'}")
    return 0


def cmd_config_show(_args: argparse.Namespace) -> int:
    print(settings.dumps(_cfg()))
    return 0


def cmd_config_path(_args: argparse.Namespace) -> int:
    print(paths.config_file())
    return 0


def _coerce(current: object, text: str) -> object:
    if isinstance(current, bool):
        value = text.strip().lower()
        if value not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
            raise CliError("expected true or false")
        return value in {"true", "1", "yes", "on"}
    if isinstance(current, int):
        return int(text)
    if isinstance(current, float):
        return float(text)
    return text


def cmd_config_set(args: argparse.Namespace) -> int:
    cfg = _cfg()
    parts = args.key.split(".")
    if len(parts) != 2:
        raise CliError("use section.key, for example app.upstream_openai")
    section = getattr(cfg, parts[0], None)
    if section is None or not hasattr(section, parts[1]):
        raise CliError(f"unknown config key '{args.key}'")
    current = getattr(section, parts[1])
    try:
        value = _coerce(current, args.value)
    except ValueError as exc:
        raise CliError(f"invalid value for {args.key}: {exc}") from exc
    setattr(section, parts[1], value)
    settings.save(cfg)
    print(f"{args.key} = {value}")
    return 0


def cmd_daemon(args: argparse.Namespace) -> int:
    return daemon.run(args.port)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tutee",
        description="A small local model that learns the chores your cloud model keeps doing.",
    )
    parser.add_argument("--version", action="version", version=f"tutee {__version__}")
    parser.add_argument("--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="group", required=True)

    setup = sub.add_parser("setup", help="write config and create the ledger")
    setup.add_argument("--yes", "-y", action="store_true", help="accept defaults")
    setup.add_argument("--port", type=int)
    setup.add_argument("--model", choices=["auto", *models.CATALOG])
    setup.add_argument(
        "--link",
        action="append",
        choices=["claude", "codex", "opencode-openai", "opencode-anthropic"],
    )
    setup.add_argument("--force", action="store_true", help="replace an existing client URL")
    setup.set_defaults(func=cmd_setup)

    doc = sub.add_parser("doctor", help="check the machine and install state")
    doc.add_argument("--json", action="store_true")
    doc.set_defaults(func=cmd_doctor)

    capture = sub.add_parser("capture", help="run the local capture gateway")
    capture_sub = capture.add_subparsers(dest="action")
    start = capture_sub.add_parser("start", help="start the detached gateway")
    start.add_argument("--port", type=int)
    start.set_defaults(func=cmd_capture_start)
    stop = capture_sub.add_parser("stop")
    stop.set_defaults(func=cmd_capture_stop)
    status = capture_sub.add_parser("status")
    status.set_defaults(func=cmd_capture_status)
    auto = capture_sub.add_parser("autostart", help="start the gateway at Windows login")
    auto.add_argument("action", choices=["on", "off", "status"])
    auto.set_defaults(func=cmd_capture_autostart)
    logs = capture_sub.add_parser("logs")
    logs.add_argument("--lines", type=int, default=40)
    logs.set_defaults(func=cmd_capture_logs)
    capture.set_defaults(func=cmd_capture_status)

    report = sub.add_parser("report", help="show topics, captures, runs, and deployments")
    report.add_argument("--topic")
    report.add_argument("--limit", type=int, default=12)
    report.set_defaults(func=cmd_report)

    topic = sub.add_parser("topics", help="inspect and edit topic groups")
    topic_sub = topic.add_subparsers(dest="action", required=True)
    topic_list = topic_sub.add_parser("list")
    topic_list.set_defaults(func=cmd_topics_list)
    rename = topic_sub.add_parser("rename")
    rename.add_argument("slug")
    rename.add_argument("label")
    rename.set_defaults(func=cmd_topics_rename)
    merge = topic_sub.add_parser("merge")
    merge.add_argument("source")
    merge.add_argument("target")
    merge.set_defaults(func=cmd_topics_merge)
    show = topic_sub.add_parser("show")
    show.add_argument("slug")
    show.add_argument("--limit", type=int, default=8)
    show.set_defaults(func=cmd_topics_show)

    train = sub.add_parser("train", help="build a curriculum and train a QLoRA adapter")
    train.add_argument("topic")
    train.add_argument("--dry-run", action="store_true")
    train.add_argument("--no-frontier", action="store_true", help="skip student sampling")
    train.add_argument("--strategy", choices=["sft", "opd"])
    train.add_argument("--grade", action="store_true", help="grade as soon as training ends")
    train.set_defaults(func=cmd_train)

    grade = sub.add_parser("grade", help="evaluate a trained adapter on the holdout")
    grade.add_argument("run")
    grade.add_argument("--json", action="store_true")
    grade.set_defaults(func=cmd_grade)

    adopt = sub.add_parser("adopt", help="use a passing adapter for local work")
    adopt.add_argument("run")
    adopt.add_argument("--hook", action="store_true", help="install the commit-message hook")
    adopt.add_argument("--repo", default="")
    adopt.set_defaults(func=cmd_adopt)

    release = sub.add_parser("release", help="return a topic to the cloud model")
    release.add_argument("topic")
    release.add_argument("--hook", action="store_true", help="remove the hook in this repo")
    release.add_argument("--repo", default="")
    release.set_defaults(func=cmd_release)

    ask = sub.add_parser("ask", help="run a prompt through an adopted adapter")
    ask.add_argument("topic")
    ask.add_argument("text", nargs="?")
    ask.add_argument("--max-new", type=int)
    ask.set_defaults(func=cmd_ask)

    teach = sub.add_parser("teach", help="add practice answers from the local teacher")
    teach.add_argument("topic")
    teach.add_argument("--limit", type=int, default=200)
    teach.add_argument("--json", action="store_true")
    teach.set_defaults(func=cmd_teach)

    idle_parser = sub.add_parser("idle", help="inspect or run idle-time training")
    idle_sub = idle_parser.add_subparsers(dest="action", required=True)
    idle_status = idle_sub.add_parser("status")
    idle_status.add_argument("--json", action="store_true")
    idle_status.set_defaults(func=cmd_idle_status)
    idle_run = idle_sub.add_parser("run", help="run one idle job now")
    idle_run.set_defaults(func=cmd_idle_run)

    records = sub.add_parser("records", help="prune or purge captured data")
    records_sub = records.add_subparsers(dest="action", required=True)
    prune = records_sub.add_parser("prune")
    prune.add_argument("--days", type=int)
    prune.add_argument("--max", type=int)
    prune.set_defaults(func=cmd_records_prune)
    purge = records_sub.add_parser("purge")
    purge.add_argument("--yes", action="store_true")
    purge.set_defaults(func=cmd_records_purge)

    hook = sub.add_parser("hook", help="manage the commit-message hook")
    hook_sub = hook.add_subparsers(dest="action", required=True)
    hook_install = hook_sub.add_parser("install")
    hook_install.add_argument("--repo", default="")
    hook_install.set_defaults(func=cmd_hook_install)
    hook_uninstall = hook_sub.add_parser("uninstall")
    hook_uninstall.add_argument("--repo", default="")
    hook_uninstall.set_defaults(func=cmd_hook_uninstall)
    hook_status = hook_sub.add_parser("status")
    hook_status.add_argument("--repo", default="")
    hook_status.set_defaults(func=cmd_hook_status)

    model = sub.add_parser("model", help="list or choose the student model")
    model_sub = model.add_subparsers(dest="action", required=True)
    model_list = model_sub.add_parser("list")
    model_list.set_defaults(func=cmd_model_list)
    model_use = model_sub.add_parser("use")
    model_use.add_argument("key", choices=["auto", *models.CATALOG])
    model_use.set_defaults(func=cmd_model_use)
    model_custom = model_sub.add_parser("custom", help="use any Hugging Face causal LM")
    model_custom.add_argument("repo")
    model_custom.set_defaults(func=cmd_model_custom)

    host_parser = sub.add_parser("host", help="link Claude Code or Codex to the gateway")
    host_sub = host_parser.add_subparsers(dest="action", required=True)
    host_link = host_sub.add_parser("link")
    host_link.add_argument(
        "which", choices=["claude", "codex", "opencode-openai", "opencode-anthropic"]
    )
    host_link.add_argument("--force", action="store_true")
    host_link.set_defaults(func=cmd_host_link)
    host_unlink = host_sub.add_parser("unlink")
    host_unlink.add_argument(
        "which", choices=["claude", "codex", "opencode-openai", "opencode-anthropic"]
    )
    host_unlink.set_defaults(func=cmd_host_unlink)
    host_status = host_sub.add_parser("status")
    host_status.set_defaults(func=cmd_host_status)

    config = sub.add_parser("config", help="inspect configuration")
    config_sub = config.add_subparsers(dest="action", required=True)
    config_show = config_sub.add_parser("show")
    config_show.set_defaults(func=cmd_config_show)
    config_path = config_sub.add_parser("path")
    config_path.set_defaults(func=cmd_config_path)
    config_set = config_sub.add_parser("set", help="set a dotted section.key")
    config_set.add_argument("key")
    config_set.add_argument("value")
    config_set.set_defaults(func=cmd_config_set)

    internal = sub.add_parser("daemon", help=argparse.SUPPRESS)
    internal.add_argument("--port", type=int)
    internal.set_defaults(func=cmd_daemon)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings.initialize_logging(getattr(args, "verbose", False))
    try:
        return int(args.func(args) or 0)
    except (
        CliError,
        settings.ConfigError,
        curriculum.CurriculumError,
        review.ReviewError,
        handoff.HandoffError,
        host.HostError,
        runtime.RuntimeUnavailable,
        ValueError,
        OSError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        if getattr(args, "verbose", False):
            traceback.print_exc()
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
