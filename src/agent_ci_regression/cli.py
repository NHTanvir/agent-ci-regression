"""Command line: verify, import-otlp and check-cassettes."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .otlp import OtlpError, import_trace
from .scan import scan_cassettes
from .verify import VerifyError, mark_verified, verify


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-ci", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser(
        "verify", help="prove a case fails on the base commit and passes on HEAD"
    )
    check.add_argument(
        "tests",
        nargs="+",
        help="pytest selectors for the case, for example tests/test_refund.py::test_refund",
    )
    check.add_argument(
        "--base", required=True, help="the commit before the fix, for example origin/main"
    )
    check.add_argument("--repo", type=Path, default=Path("."))
    check.add_argument("--cases-dir", default="tests/agent_cases")
    check.add_argument(
        "--case",
        action="append",
        default=[],
        help="case folder to mark as verified in meta.json (with --write)",
    )
    check.add_argument(
        "--write", action="store_true", help="record the result in each --case's meta.json"
    )
    imp = sub.add_parser("import-otlp", help="turn OpenTelemetry GenAI spans into a case scaffold")
    imp.add_argument("file", type=Path)
    imp.add_argument("--trace-id", required=True)
    imp.add_argument("--name", required=True)
    imp.add_argument("--cases-dir", type=Path, default=Path("tests/agent_cases"))
    imp.add_argument("--stub-dir", type=Path, default=None, help="also write a test stub here")
    scan = sub.add_parser(
        "check-cassettes", help="fail if any recorded case still holds a key or personal data"
    )
    scan.add_argument("directory", nargs="?", type=Path, default=Path("tests/agent_cases"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "check-cassettes":
        if not args.directory.is_dir():
            print(
                f"error: {args.directory} is not a folder, so nothing was checked", file=sys.stderr
            )
            return 2
        leaks = scan_cassettes(args.directory)
        for leak in leaks:
            print(f"{leak.case}/{leak.file}: looks like a {leak.kind}")
        print(f"{len(leaks)} problem(s) in {args.directory}")
        return 1 if leaks else 0
    if args.command == "import-otlp":
        try:
            case, stub = import_trace(
                args.file, args.trace_id, args.name, args.cases_dir, args.stub_dir
            )
        except OtlpError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"wrote {case}" + (f" and {stub}" if stub else ""))
        return 0
    try:
        result = verify(args.repo.resolve(), args.base, args.tests, args.cases_dir)
        if args.write and result.ok:
            for name in args.case:
                mark_verified(args.repo.resolve(), args.cases_dir, name, result.base_sha)
    except VerifyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(result.message)
    return 0 if result.ok else 1
