"""The exohunter command."""

import argparse
import logging
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

from exohunter.candidates import write_candidates
from exohunter.config import load_settings
from exohunter.data import MISSIONS, available_sectors, load_lightcurve
from exohunter.glitches import check_events
from exohunter.hunt import hunt
from exohunter.pairs import pair_hunt
from exohunter.pipeline import analyse
from exohunter.report import summary, write_report
from exohunter.survey import read_table, survey
from exohunter.toi import (
    load_tois,
    match_tois,
    new_candidates,
    tois_by_star,
    why_missed,
)
from exohunter.toi import summary as comparison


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
        raise argparse.ArgumentTypeError(f"{text!r} is not 'all' or a list like 1,2,5-7") from None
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

    single = commands.add_parser("events", help="list the single dips in one star's light curve")
    single.add_argument("target")
    single.add_argument("--sectors", type=parse_sectors, default=None, metavar="LIST",
                        help="'all' (the default) or a list like 1,2,5-7")
    single.add_argument("--mission", choices=sorted(MISSIONS), default="tess")

    many = commands.add_parser("survey", help="search many stars in one TESS sector")
    many.add_argument("sector", type=int)
    many.add_argument("--stars", type=int, default=100, help="how many, picked at random (default: 100)")
    many.add_argument("--seed", type=int, default=0, help="which random pick (default: 0)")
    many.add_argument("--workers", type=int, default=os.cpu_count(), help="searches at once (default: one per CPU)")
    many.add_argument("--table", type=Path, metavar="CSV", help="default: results/sector-NN.csv")
    many.add_argument("--config", type=Path, metavar="FILE", help="settings file (default: exohunter.toml)")

    many.add_argument("--with-tois", action="store_true", help="add every star with a TOI in the sector")

    hunting = commands.add_parser("hunt", help="single events in stars TESS saw in two different years")
    hunting.add_argument("--first", type=parse_sectors, required=True, metavar="LIST",
                         help="the first visit's sectors, like 14")
    hunting.add_argument("--second", type=parse_sectors, required=True, metavar="LIST",
                         help="the second visit's sectors, like 40-41")
    hunting.add_argument("--stars", type=int, default=1000, help="how many, picked at random (default: 1000)")
    hunting.add_argument("--seed", type=int, default=0, help="which random pick (default: 0)")
    hunting.add_argument("--workers", type=int, default=os.cpu_count(), help="searches at once (default: one per CPU)")
    hunting.add_argument("--table", type=Path, metavar="CSV", help="default: results/hunt-FIRST-SECOND.csv")

    pairing = commands.add_parser("pairs", help="pair a hunt's events: the same planet, seen twice?")
    pairing.add_argument("hunt_table", type=Path, metavar="HUNT_CSV", help="the table the hunt wrote")
    pairing.add_argument("--workers", type=int, default=os.cpu_count(), help="stars at once (default: one per CPU)")
    pairing.add_argument("--table", type=Path, metavar="CSV", help="default: results/pairs-... after the hunt's name")

    choosing = commands.add_parser("candidates", help="follow up a pairs table's shortlist, and write candidate files")
    choosing.add_argument("pairs_table", type=Path, metavar="PAIRS_CSV", help="the table `pairs` wrote")
    choosing.add_argument("--out", type=Path, default=Path("candidates"),
                          help="where the folders go (default: candidates)")
    choosing.add_argument("--workers", type=int, default=8, help="stars at once (default: 8)")

    compare = commands.add_parser("compare", help="compare a survey's table with the TOI catalogue")
    compare.add_argument("table", type=Path)
    compare.add_argument("--show", type=int, default=10, help="how many new candidates to list")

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


def run_events(args: argparse.Namespace) -> None:
    mission = MISSIONS[args.mission]
    sectors = args.sectors or available_sectors(args.target, mission)
    if not sectors:
        raise LookupError(f"no {mission.name} light curves of {args.target!r}")
    # One sector at a time: each is flattened on its own anyway, and the events of one busy
    # sector can't crowd out another's.
    found = []
    for sector in sectors:
        lc = load_lightcurve(args.target, sector, mission=mission).remove_nans().normalize()
        raw = load_lightcurve(args.target, sector, mission=mission, quality_bitmask="none")
        found += [(sector, checked) for checked in check_events(lc, raw)]
    passing = sum(c.passes for _, c in found)
    print(f"{args.target}: {len(found)} event{'s' * (len(found) != 1)} in {len(sectors)} "
          f"{mission.unit}{'s' * (len(sectors) != 1)}, {passing} passing")
    if found:
        print(f"  {mission.unit}  time (BTJD)  duration     depth    SNR")
    for sector, c in found:
        e = c.event
        verdict = "; ".join(c.problems) or "looks like a transit"
        print(f"  {sector:5d}  {e.time:11.2f}  {e.duration * 24:5.1f} h  {e.depth * 1e6:6.0f} ppm  "
              f"{e.snr:5.1f}  {verdict}")
        for note in c.notes:
            print(f"{'':43}note: {note}")


def run_survey(args: argparse.Namespace) -> None:
    settings = load_settings(args.config)
    table = args.table or Path(f"results/sector-{args.sector:02d}.csv")
    start = time.perf_counter()
    extra = set(tois_by_star(load_tois(), args.sector)) if args.with_tois else set()
    searched = survey(args.sector, args.stars, settings, table, args.workers, args.seed, extra)
    minutes = (time.perf_counter() - start) / 60
    rows = read_table(table)
    print(f"Searched {searched} stars in {minutes:.1f} minutes ({searched / minutes:.0f} a minute), "
          f"{args.workers} at a time")
    print(f"{table}: {len({r['tic'] for r in rows})} stars, "
          f"{sum(r['number'] != '0' for r in rows)} candidates, "
          f"{sum(r['passes'] == 'True' for r in rows)} passing vetting, "
          f"{sum(bool(r['error']) for r in rows)} errors")


def run_hunt(args: argparse.Namespace) -> None:
    first, second = tuple(args.first), tuple(args.second)
    table = args.table or Path(f"results/hunt-{first[0]}-{second[0]}.csv")
    start = time.perf_counter()
    hunted = hunt(first, second, args.stars, table, args.workers, args.seed)
    minutes = (time.perf_counter() - start) / 60
    rows = read_table(table)
    events = [r for r in rows if r["number"] not in ("", "0")]
    print(f"Hunted {hunted} stars in {minutes:.1f} minutes")
    print(f"{table}: {len({r['tic'] for r in rows})} stars, {len(events)} events, "
          f"{sum(r['passes'] == 'True' for r in events)} passing, "
          f"{sum(bool(r['error']) for r in rows)} errors")


def run_pairs(args: argparse.Namespace) -> None:
    table = args.table or args.hunt_table.with_name(args.hunt_table.name.replace("hunt", "pairs", 1))
    start = time.perf_counter()
    done = pair_hunt(args.hunt_table, table, args.workers)
    minutes = (time.perf_counter() - start) / 60
    rows = read_table(table)
    pairs = [r for r in rows if r["number"] not in ("", "0")]
    print(f"Paired {done} stars in {minutes:.1f} minutes")
    print(f"{table}: {len({r['tic'] for r in rows})} stars, {len(pairs)} pairs on "
          f"{len({r['tic'] for r in pairs})} stars, {sum(bool(r['error']) for r in rows)} errors")


def run_candidates(args: argparse.Namespace) -> None:
    results = write_candidates(args.pairs_table, args.out, args.workers)
    for tic, label, folder in results:
        print(f"TIC {tic:>10d}  {label:8s}  {folder or ''}")
    written = [folder for _, _, folder in results if folder]
    passing = [folder for _, label, folder in results if label == "new"]
    print(f"{len(results)} stars on the shortlist, {len(written)} folders in {args.out}/, "
          f"{len(passing)} of them candidates")


def run_compare(args: argparse.Namespace) -> None:
    rows = read_table(args.table)
    sector = int(rows[0]["sector"])
    stars = tois_by_star(load_tois(), sector)
    matches = match_tois(rows, stars)
    new = new_candidates(rows, stars)
    print("\n".join(comparison(rows, matches, new)))

    print("\nConfirmed and known planets not found:")
    for m in matches:
        if not m.found and m.toi["TFOPWG Disposition"] in ("CP", "KP"):
            t = m.toi
            print(f"  TOI-{t['TOI']:<8} TIC {t['TIC ID']:<10} {float(t['Period (days)'] or 0):8.3f} d "
                  f"{float(t['Depth (ppm)'] or 0):7.0f} ppm  {why_missed(m, rows)}")

    print(f"\nThe {min(args.show, len(new))} strongest new candidates:")
    for r in new[: args.show]:
        size = f"{float(r['planet_radius']):5.1f} Earth radii" if r["planet_radius"] else "size unknown"
        print(f"  TIC {r['tic']:<10} {float(r['period']):8.4f} d {float(r['depth_ppm']):7.0f} ppm  "
              f"red-noise SNR {float(r['red_noise_snr']):6.1f}  star {r['star_radius'] or '?':.5} Suns, {size}")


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
        elif args.command == "survey":
            run_survey(args)
        elif args.command == "hunt":
            run_hunt(args)
        elif args.command == "pairs":
            run_pairs(args)
        elif args.command == "candidates":
            run_candidates(args)
        elif args.command == "compare":
            run_compare(args)
        elif args.command == "events":
            run_events(args)
        else:
            run_sectors(args)
    except (LookupError, ValueError) as error:
        print(f"exohunter: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("exohunter: stopped. Run the same command again to carry on.", file=sys.stderr)
        return 130  # the usual exit code for a program stopped with Ctrl-C
    return 0


if __name__ == "__main__":
    sys.exit(main())
