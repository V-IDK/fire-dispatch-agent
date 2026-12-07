"""Unified CLI entrypoint for Fire Dispatch Agent."""

from __future__ import annotations

import argparse
import sys

from fire_dispatch_agent import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fda",
        description="Fire Dispatch Agent — evidence-grounded dispatch intake & command Q&A CLI.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
