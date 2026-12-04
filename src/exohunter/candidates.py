"""From the pairs to the candidate files: the shortlist, each star followed up, and its folder."""

import logging
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightkurve as lk

from exohunter.dossier import Dossier, write_dossier
from exohunter.events import Event, masked_flatten
from exohunter.follow import follow_star, orbit_candidate, orbit_flat
from exohunter.novelty import Known, index_known, load_catalogue, verdict
from exohunter.pairs import star_density
from exohunter.pixels import difference_image, event_shift
from exohunter.search import Candidate
from exohunter.survey import read_table

log = logging.getLogger(__name__)

MAX_PER_SECTOR = 3  # a planet with a period over 9 days transits at most 3 times in a sector
MAX_DEPTH_PPM = 30_000  # 3%: deeper than a Jupiter in front of a small star
CUTOUT_DIR = Path("data/tesscut")
WORKERS = 8  # stars at once: more, and MAST's searches time out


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


def pair_of(row: dict) -> list[tuple[int, Event]]:
    """The two events of a row of the pairs table, with their sectors."""
    return [(int(row[f"sector{n}"]), Event(float(row[f"time{n}"]), float(row["duration_hours"]) / 24,
                                           float(row[f"depth{n}_ppm"]) / 1e6, float(row[f"snr{n}"]), 0))
            for n in (1, 2)]


def star_facts(lc: lk.LightCurve) -> dict:
    """What the TIC says about the star, from a light curve's header: None when unknown."""
    meta = lc.meta
    return {"tmag": meta.get("TESSMAG"), "radius": meta.get("RADIUS"), "teff": meta.get("TEFF"),
            "density": star_density(str(meta.get("LOGG") or ""), str(meta.get("RADIUS") or ""))}


def make_dossier(row: dict, known: dict[int, list[Known]]) -> Dossier:
    """Everything about one pair: the verdict, every sector (lesson 23), and the pixels of both
    events from TESScut cutouts. A cutout that fails leaves that event's pixels unmeasured."""
    tic = int(row["tic"])
    pair = pair_of(row)
    periods = [float(p) for p in row["periods"].split()]
    label, warnings = verdict(known.get(tic, []), [e for _, e in pair], periods)
    followed = follow_star(tic)
    light = {}
    for sector, _ in pair:
        lc = followed.sectors[sector][0]
        light[sector] = (lc, masked_flatten(lc, [e for s, e in followed.events if s == sector]))
    shifts, differences = [], {}
    for sector, event in pair:
        try:
            tpf = lk.search_tesscut(f"TIC {tic}", sector=sector).download(
                cutout_size=11, download_dir=str(CUTOUT_DIR))
            shifts.append(event_shift(tpf, event))
            once = Candidate(1e6, event.time, event.duration, event.depth, event.snr)  # one transit
            differences[sector] = difference_image(tpf, once)[1]
        except Exception as error:  # no cutout, or too little data around the event
            log.warning("TIC %d sector %d: no pixels: %s", tic, sector, error)
            shifts.append(None)
    orbit = followed.orbit
    flat = None
    if orbit is not None:
        flat = orbit_flat([lc for lc, _ in followed.sectors.values()], orbit_candidate(orbit))
    return Dossier(tic, pair, periods, int(row["ruled_out"]), star_facts(light[pair[0][0]][0]), label,
                   warnings, shifts, light, differences, orbit, followed.problems, flat)


def candidate_folder(row: dict, known: list[Known], out: Path) -> tuple[int, str, Path | None]:
    """One star: its verdict, and its folder if it's new: "new", or "fails" if its orbit fails
    the vetting. Runs in a worker process; one star that fails (MAST not answering, say) gets an
    error, and the rest carry on."""
    tic = int(row["tic"])
    label, _ = verdict(known, [e for _, e in pair_of(row)], [float(p) for p in row["periods"].split()])
    if label != "new":
        return tic, label, None
    try:
        dossier = make_dossier(row, {tic: known})
        return tic, "fails" if dossier.problems else label, write_dossier(dossier, out)
    except Exception as error:  # anything at all: record it and go on
        log.warning("TIC %d: %s: %s", tic, type(error).__name__, error)
        return tic, f"error: {type(error).__name__}", None


def write_candidates(pairs_table: Path, out: Path, workers: int = WORKERS) -> list[tuple[int, str, Path | None]]:
    """Follow up every shortlisted star of a pairs table (its strongest pair: the one whose
    weaker event has the highest SNR), `workers` stars at a time, and write a candidate folder
    for each new one. Returns (TIC, verdict, folder or None) for each star."""
    known = index_known(load_catalogue("tois"), load_catalogue("ctoi"), load_catalogue("ebs"), load_catalogue("planets"))
    best: dict[str, dict] = {}
    for row in shortlist(read_table(pairs_table)):
        strength = min(float(row["snr1"]), float(row["snr2"]))
        if row["tic"] not in best or strength > min(float(best[row["tic"]]["snr1"]), float(best[row["tic"]]["snr2"])):
            best[row["tic"]] = row
    rows = sorted(best.values(), key=lambda r: int(r["tic"]))
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(candidate_folder, rows, [known.get(int(r["tic"]), []) for r in rows],
                             [out] * len(rows)))
