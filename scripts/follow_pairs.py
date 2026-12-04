"""Lesson 23: the short list. Is each pair new? Is there a period that explains the star's events
in every sector? Does it pass lesson 11's vetting? And does the light go missing from the star?"""

import logging
import sys
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import lightkurve as lk

from exohunter.events import Event
from exohunter.follow import follow_star
from exohunter.novelty import index_known, load_catalogue, verdict
from exohunter.pixels import event_shift
from exohunter.survey import read_table
from exohunter.vet import EARTH_RADII_PER_SUN

MAX_PER_SECTOR = 3  # a planet with a period over 9 days transits at most 3 times in a sector
MAX_DEPTH_PPM = 30_000  # 3%: deeper than a Jupiter in front of a small star
WORKERS = 8


def shortlist(rows: list[dict]) -> list[dict]:
    """The pairs on stars that don't dip all the time (at most `MAX_PER_SECTOR` paired events in
    any one sector), both events shallow enough for a planet."""
    pairs = [r for r in rows if r["number"] not in ("", "0")]
    events = defaultdict(set)
    for r in pairs:
        for n in (1, 2):
            events[r["tic"]].add((r[f"sector{n}"], r[f"time{n}"]))
    busiest = {tic: max(Counter(sector for sector, _ in found).values()) for tic, found in events.items()}
    return [r for r in pairs if busiest[r["tic"]] <= MAX_PER_SECTOR
            and max(float(r["depth1_ppm"]), float(r["depth2_ppm"])) < MAX_DEPTH_PPM]


def event(row: dict, n: int) -> Event:
    return Event(float(row[f"time{n}"]), float(row["duration_hours"]) / 24,
                 float(row[f"depth{n}_ppm"]) / 1e6, float(row[f"snr{n}"]), 0)


def strongest(rows: list[dict]) -> list[dict]:
    """Each star's strongest pair: the one whose weaker event has the highest SNR."""
    best: dict[str, dict] = {}
    for r in rows:
        if r["tic"] not in best or min(float(r["snr1"]), float(r["snr2"])) > \
                min(float(best[r["tic"]]["snr1"]), float(best[r["tic"]]["snr2"])):
            best[r["tic"]] = r
    return list(best.values())


def follow_up(row: dict, known: list) -> str:
    """Everything about one star, as text. Runs in a worker process, one star each."""
    warnings.filterwarnings("ignore")
    logging.getLogger("lightkurve").setLevel(logging.ERROR)
    tic = int(row["tic"])
    pair = [event(row, 1), event(row, 2)]
    periods = [float(p) for p in row["periods"].split()]
    label, warns = verdict(known, pair, periods)
    lines = [(f"TIC {tic} (Tmag {float(row['tmag']):.1f}): sectors {row['sector1']} and {row['sector2']}, "
              f"{pair[0].time:.3f} and {pair[1].time:.3f}, {pair[0].depth * 1e6:.0f} and "
              f"{pair[1].depth * 1e6:.0f} ppm, {float(row['duration_hours']):.0f} h; {len(periods)} periods"),
             f"  catalogues: {label}" + "".join(f"; {w}" for w in warns)]
    if label != "new":
        return "\n".join(lines)

    try:
        followed = follow_star(tic)
    except Exception as error:  # MAST didn't answer, say: report it, and let the other stars finish
        lines.append(f"  every sector: {type(error).__name__}: {error}")
        return "\n".join(lines)
    lines.append(f"  every sector: {len(followed.sectors)} ({', '.join(map(str, sorted(followed.sectors)))}); "
                 f"{len(followed.events)} passing events: "
                 + ", ".join(f"{e.time:.2f} ({s})" for s, e in followed.events))
    orbit = followed.orbit
    if orbit is None:
        lines.append("  no period explains three events or more")
    else:
        radius = followed.sectors[min(followed.sectors)][0].meta.get("RADIUS")
        depth = orbit.depth if orbit.depth is not None else sum(e.depth for _, e in orbit.events) / len(orbit.events)
        size = depth ** 0.5 * radius * EARTH_RADII_PER_SUN if radius else None
        lines.append(f"  period {orbit.period:.4f} d, first transit {orbit.epoch:.4f} BTJD: explains "
                     f"{len(orbit.events)} events" + (f" (as do {', '.join(f'{p:.2f}' for p in orbit.ties)})"
                                                      if orbit.ties else ""))
        lines.append(f"  depth {depth * 1e6:.0f} ppm, every transit" + (f", {size:.1f} Earth radii" if size else ""))
        lines.append("  vetting: " + ("; ".join(followed.problems) or "passes every check"))

    for n, sector in ((0, int(row["sector1"])), (1, int(row["sector2"]))):
        try:
            tpf = lk.search_tesscut(f"TIC {tic}", sector=sector).download(
                cutout_size=11, download_dir="data/tesscut")
            shift = event_shift(tpf, pair[n])
        except Exception as error:  # a cutout that won't download, or too little data
            lines.append(f"  pixels, sector {sector}: {type(error).__name__}: {error}")
            continue
        if shift.depth <= 0:
            lines.append(f"  pixels, sector {sector}: no dip in the pixels ({shift.depth * 1e6:.0f} ppm)")
            continue
        offset, error = shift.offset_arcsec
        lines.append(f"  pixels, sector {sector}: depth {shift.depth * 1e6:.0f} ppm, shift "
                     f"{shift.sigma:.1f} sigma, source {offset:.0f} ± {error:.0f}″ from the centre")
    return "\n".join(lines)


def main() -> None:
    table = sys.argv[1] if len(sys.argv) > 1 else "results/pairs-14-40.csv"
    chosen = shortlist(read_table(table))
    known = index_known(load_catalogue("tois"), load_catalogue("ctoi"), load_catalogue("ebs"), load_catalogue("planets"))
    print(f"{len(chosen)} pairs on {len({r['tic'] for r in chosen})} stars with at most {MAX_PER_SECTOR} "
          f"events in a sector, both events under {MAX_DEPTH_PPM} ppm")
    rows = sorted(strongest(chosen), key=lambda r: int(r["tic"]))
    # One star per worker: each takes minutes. 8 at once: more, and MAST's searches time out.
    with ProcessPoolExecutor(WORKERS) as pool:
        for text in pool.map(follow_up, rows, [known.get(int(r["tic"]), []) for r in rows]):
            print("\n" + text, flush=True)


if __name__ == "__main__":
    main()
