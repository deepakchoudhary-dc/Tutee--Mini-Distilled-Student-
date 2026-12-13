"""Internal entry point used by the git hook shim."""

from __future__ import annotations

import argparse
import sys

from .host import run_hook


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tutee.hook")
    parser.add_argument("--file", required=True)
    parser.add_argument("--repo", default=".")
    args = parser.parse_args(argv)
    return run_hook(args.file, args.repo)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
