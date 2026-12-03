"""The exohunter command."""

import argparse
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path

from exohunter.config import load_settings
from exohunter.data import MISSIONS, available_sectors
from exohunter.pipeline import analyse
from exohunter.report import summary, write_report


def parse_sectors(text: str) -> list[int] | None:
    """'all' -> None (every sector there is); '1,2,5-7' -> [1, 2, 5, 6, 7]."""
    if text == "all":
        return None
    sectors = []
    try:
        for part in text.split(","):
            first, _, last = part.partition("-")
            sectors += range(int(first), int(last or first) + 1)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not 'all' or a list like 1,2,5-7")
    return sorted(set(sectors))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="exohunter", description="Find planets in TESS and Kepler light curves.")
    parser.add_argument("-v", "--verbose", action="store_true", help="say what's happening")
    commands = parser.add_subparsers(dest="command", required=True)

    search = commands.add_parser("search", help="search one star for transiting planets")
    search.add_argument("target", help='a name the archive knows, like "TIC 22529346" or "Kepler-10"')
    search.add_argument("--sectors", type=parse_sectors, default=None, metavar="LIST",
                        help="'all' (the default) or a list like 1,2,5-7 (quarters, for Kepler)")
    search.add_argument("--mission", choices=sorted(MISSIONS), help="default: tess")
    search.add_argument("--report", type=Path, metavar="FOLDER", help="write a report into this folder")
    search.add_argument("--config", type=Path, metavar="FILE", help="settings file (default: exohunter.toml)")
    search.add_argument("--max-planets", type=int, metavar="N")
    search.add_argument("--min-snr", type=float, metavar="SNR")
    search.add_argument("--max-period", type=float, metavar="DAYS")

    sectors = commands.add_parser("sectors", help="list the sectors (or quarters) a star has")
    sectors.add_argument("target")
    sectors.add_argument("--mission", choices=sorted(MISSIONS), default="tess")
    return parser


def run_search(args: argparse.Namespace) -> None:
    settings = load_settings(args.config)
    # The command line wins over the file, which wins over the defaults.
    overrides = {"mission": args.mission, "max_planets": args.max_planets,
                 "min_snr": args.min_snr, "max_period": args.max_period}
    settings = replace(settings, **{k: v for k, v in overrides.items() if v is not None})

    start = time.perf_counter()
    result = analyse(args.target, args.sectors, settings)
    print("\n".join(summary(result)))
    if args.report is not None:
        folder = write_report(result, args.report)
        print(f"Report: {folder / 'report.md'}")
    print(f"({time.perf_counter() - start:.0f} s)")


def run_sectors(args: argparse.Namespace) -> None:
    mission = MISSIONS[args.mission]
    found = available_sectors(args.target, mission)
    print(f"{args.target}: {mission.unit}s {', '.join(map(str, found)) or 'none'}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Our messages only: lightkurve and astropy print their own.
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S"))
    log = logging.getLogger("exohunter")
    log.addHandler(handler)
    log.setLevel(logging.INFO if args.verbose else logging.WARNING)
    try:
        if args.command == "search":
            run_search(args)
        else:
            run_sectors(args)
    except (LookupError, ValueError) as error:
        print(f"exohunter: {error}", file=sys.stderr)
        return 1
    return 0