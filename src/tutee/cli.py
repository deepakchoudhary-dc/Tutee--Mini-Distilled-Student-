"""Command line surface. Plain argparse, no hidden framework."""

from __future__ import annotations

import argparse
import sys
import traceback

from . import __version__, curriculum, handoff, host, models, review, runtime, settings
from .commands import (
    CliError,
    cmd_adopt,
    cmd_ask,
    cmd_capture_autostart,
    cmd_capture_logs,
    cmd_capture_start,
    cmd_capture_status,
    cmd_capture_stop,
    cmd_config_path,
    cmd_config_set,
    cmd_config_show,
    cmd_daemon,
    cmd_doctor,
    cmd_grade,
    cmd_hook_install,
    cmd_hook_status,
    cmd_hook_uninstall,
    cmd_host_link,
    cmd_host_status,
    cmd_host_unlink,
    cmd_idle_run,
    cmd_idle_status,
    cmd_model_custom,
    cmd_model_list,
    cmd_model_use,
    cmd_records_prune,
    cmd_records_purge,
    cmd_release,
    cmd_report,
    cmd_setup,
    cmd_teach,
    cmd_topics_list,
    cmd_topics_merge,
    cmd_topics_rename,
    cmd_topics_show,
    cmd_train,
)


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
