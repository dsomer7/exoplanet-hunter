"""The hunt: single events in the full-frame-image light curves of stars TESS saw in two different
years."""

import logging
import re
import time
from pathlib import Path

import lightkurve as lk
import numpy as np

from exohunter.clean import noise
from exohunter.data import CACHE_DIR, TESS_FFI
from exohunter.events import EVENT_WINDOW_DAYS
from exohunter.glitches import check_events
from exohunter.survey import choose, download, download_all, run_all, sector_files

log = logging.getLogger(__name__)

# MAST's download commands for every TESS-SPOC light curve of a sector.
FFI_BULK_URL = ("https://archive.stsci.edu/hlsps/tess-spoc/download_scripts/"
                "hlsp_tess-spoc_tess_phot_s{:04d}_tess_v1_dl-lc.sh")
FFI_DIR = CACHE_DIR / "ffi"
DOWNLOAD_THREADS = 32  # measured: 29 files a second from MAST, against 8 with 8 threads
EVENT_COLUMNS = ["tic", "sector", "tmag", "star_radius", "star_logg", "teff", "cadence_minutes",
                 "noise_ppm", "number", "time", "duration_hours", "depth_ppm", "snr", "passes",
                 "problems", "notes", "error", "seconds"]


def ffi_files(sector: int, cache_dir: Path = FFI_DIR) -> dict[int, str]:
    """The download address of every full-frame-image light curve of `sector`, by TIC number."""
    path = cache_dir / f"hlsp_tess-spoc_tess_phot_s{sector:04d}_tess_v1_dl-lc.sh"
    download(FFI_BULK_URL.format(sector), path)  # complete, or not there at all
    # Each line ends with an address like ...phot_0000000950761231-s0014_tess_v1_lc.fits'
    pattern = re.compile(r"'(https://\S+phot_(\d{16})-s\d{4}_tess_v1_lc\.fits)'")
    return {int(m.group(2)): m.group(1) for m in pattern.finditer(path.read_text())}


def target_list(files: dict[int, dict[int, str]], first: tuple[int, ...], second: tuple[int, ...],
                two_minute: set[int]) -> dict[int, dict[int, str]]:
    """The stars with a light curve in at least one sector of `first` and one of `second`, and
    no 2-minute light curve (`two_minute`: NASA's own pipeline searched those). For each, the
    address of each of its light curves among those sectors."""
    seen_first = set().union(*(files[s].keys() for s in first))
    seen_second = set().union(*(files[s].keys() for s in second))
    stars = {}
    for tic in sorted((seen_first & seen_second) - two_minute):
        stars[tic] = {s: files[s][tic] for s in first + second if tic in files[s]}
    return stars


def event_rows(tic: int, sector: int, lc: lk.LightCurve, raw: lk.LightCurve) -> list[dict]:
    """One row per event in one sector of one star, or a single row with number 0 if none."""
    star = {"tic": tic, "sector": sector, "tmag": lc.meta.get("TESSMAG"),
            "star_radius": lc.meta.get("RADIUS"), "star_logg": lc.meta.get("LOGG"),
            "teff": lc.meta.get("TEFF"),
            "cadence_minutes": round(float(np.median(np.diff(lc.time.value))) * 1440, 1),
            "noise_ppm": round(noise(lc, EVENT_WINDOW_DAYS) * 1e6, 1)}
    rows = []
    for number, checked in enumerate(check_events(lc, raw), start=1):
        e = checked.event
        rows.append(star | {
            "number": number, "time": round(e.time, 4), "duration_hours": round(e.duration * 24, 2),
            "depth_ppm": round(e.depth * 1e6, 1), "snr": round(e.snr, 2), "passes": checked.passes,
            "problems": "; ".join(checked.problems), "notes": "; ".join(checked.notes),
        })
    return rows or [star | {"number": 0}]


def hunt_star(tic: int, paths: dict[int, Path]) -> list[dict]:
    """Every sector of one star. Runs in a worker process; one bad star must not stop the rest."""
    start = time.perf_counter()
    try:
        rows = []
        for sector, path in sorted(paths.items()):
            lc = lk.read(path).remove_nans().normalize()
            raw = lk.read(path, quality_bitmask="none")
            rows += event_rows(tic, sector, lc, raw)
    except Exception as error:  # anything at all: record it and go on
        rows = [{"tic": tic, "number": 0, "error": f"{type(error).__name__}: {error}"}]
    for row in rows:
        row["seconds"] = round(time.perf_counter() - start, 2)
    return rows


def hunt_all(stars: dict[int, dict[int, Path]], table: Path, workers: int) -> int:
    """Hunt every star not yet in `table`. Returns how many stars were done."""
    jobs = {tic: (tic, paths) for tic, paths in stars.items()}
    return run_all(hunt_star, jobs, table, EVENT_COLUMNS, workers)


def hunt(first: tuple[int, ...], second: tuple[int, ...], stars: int, table: Path, workers: int,
         seed: int = 0) -> int:
    """Pick `stars` stars seen in both groups of sectors (the same ones for the same seed),
    download their light curves and hunt them."""
    sectors = first + second
    files = {s: ffi_files(s) for s in sectors}
    two_minute = set().union(*(sector_files(s).keys() for s in sectors))
    targets = target_list(files, first, second, two_minute)
    chosen = choose(list(targets), stars, seed)
    log.info("%d stars in sectors %s and %s without 2-minute data; hunting %d",
             len(targets), first, second, len(chosen))
    paths: dict[int, dict[int, Path]] = {tic: {} for tic in chosen}
    for sector in sectors:
        wanted = {tic: targets[tic][sector] for tic in chosen if sector in targets[tic]}
        got = download_all(wanted, sector, DOWNLOAD_THREADS, mission=TESS_FFI)
        for tic, path in got.items():
            paths[tic][sector] = path
        log.info("sector %d: %d of %d light curves", sector, len(got), len(wanted))
    # A star with a download missing waits: running the same command again fetches it, and
    # hunts the star then (a star already in the table is never hunted again).
    complete = {tic: p for tic, p in paths.items() if len(p) == len(targets[tic])}
    if len(complete) < len(chosen):
        log.warning("%d stars wait for a download: run the same command again",
                    len(chosen) - len(complete))
    return hunt_all(complete, table, workers)

