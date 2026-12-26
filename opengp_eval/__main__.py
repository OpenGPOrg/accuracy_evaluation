import argparse
from contextlib import closing
import http.client
from pathlib import Path
import sqlite3
import sys

import yaml

from .config import load, prepare, require
from .runner import collect, connect


def main(argv=None):
    parser = argparse.ArgumentParser(prog="opengp-eval")
    sub = parser.add_subparsers(dest="command", required=True)
    wire = sub.add_parser("audit-wire", help="compare captured pre-codec and restored wire bytes")
    wire.add_argument("packets", type=Path)
    prep = sub.add_parser("prepare", help="freeze a YAML experiment and its cases")
    prep.add_argument("config", type=Path)
    prep.add_argument("--suite")
    for command in ("run", "resume", "status", "report"):
        p = sub.add_parser(command)
        p.add_argument("experiment", type=Path, help="run directory or name under ./runs")
        p.add_argument("--suite")
        if command in ("run", "resume"):
            p.add_argument("--backend", required=True)
            p.add_argument("--limit", type=int)
            p.add_argument("--retry-failed", action="store_true")
            p.add_argument("--traces", type=Path, help="import NPZ files instead of calling HTTP")
        if command == "report":
            p.add_argument("--partial", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "audit-wire":
            from .wire import audit
            audit(args.packets)
            return 0
        if args.command == "prepare":
            print(prepare(args.config, args.suite))
            return 0
        root = args.experiment
        if not (root / "manifest.json").is_file():
            root = Path("runs") / root
        cfg, cases = load(root)
        if args.suite:
            cases = [c for c in cases if c["suite"] == args.suite]
            require(cases, "Unknown suite")
        with closing(connect(root)) as db:
            if args.command in ("run", "resume"):
                require(args.limit is None or args.limit > 0, "Limit must be positive")
                collect(db, cfg, cases, args)
            else:
                from .report import report
                report(root, db, cfg, cases, args)
        return 0
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError,
            http.client.HTTPException, sqlite3.Error, yaml.YAMLError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
