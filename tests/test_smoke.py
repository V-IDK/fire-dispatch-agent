"""Smoke tests for package metadata and CLI entrypoint."""

from fire_dispatch_agent import __version__
from fire_dispatch_agent.cli import build_parser


def test_package_version() -> None:
    assert __version__ == "0.1.0"


def test_cli_parser_builds() -> None:
    parser = build_parser()
    assert parser.prog == "fda"
