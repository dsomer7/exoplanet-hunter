"""Searching many stars: downloads in parallel threads, searches in parallel processes,
one row per candidate in a table that grows as stars finish."""

import csv
import http.client
import logging
import random
import re
import shutil
import signal
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import lightkurve as lk

from exohunter.clean import noise
from exohunter.config import Settings
from exohunter.data import CACHE_DIR, TESS, Mission, cache_path
from exohunter.pipeline import analyse_lightcurve

log = logging.getLogger(__name__)

# MAST's list of every 2-minute light curve in a sector, as a shell script of download commands.
BULK_URL = "https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{}_lc.sh"
COLUMNS = ["tic", "sector", "tmag", "star_radius", "teff", "points", "noise_ppm", "number",
           "period", "transit_time", "duration_hours", "depth_ppm", "snr", "red_noise_snr",
           "passes", "problems", "planet_radius", "error", "seconds"]


def sector_files(sector: int, cache_dir: Path = CACHE_DIR) -> dict[int, str]:
    """The download address of every 2-minute light curve in `sector`, by TIC number."""
    path = cache_dir / f"tesscurl_sector_{sector}_lc.sh"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BULK_URL.format(sector), path)
    # Each line ends with an address like .../tess2019085135100-s0010-0000000002454921-0140-s_lc.fits
    pattern = re.compile(r"(https://\S+-s\d{4}-(\d{16})-\S+_lc\.fits)")
    return {int(m.group(2)): m.group(1) for m in pattern.finditer(path.read_text())}


def choose(tics: list[int], n: int, seed: int = 0) -> list[int]:
    """`n` of the stars, picked at random but the same every time for the same seed."""
    return sorted(random.Random(seed).sample(sorted(tics), min(n, len(tics))))


DOWNLOAD_TIMEOUT = 60  # seconds of silence from the server before we give up on a file


def download(url: str, path: Path, timeout: float = DOWNLOAD_TIMEOUT) -> Path:
    """Fetch `url` into `path`, unless it's already there. The file appears under its own name
    only when it's complete, so an interrupted download is never mistaken for a finished one.
    A server that stops answering raises an error after `timeout` seconds, instead of keeping
    the download waiting for ever."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=timeout) as response, open(partial, "wb") as file:
            shutil.copyfileobj(response, file)
        partial.rename(path)
    return path


def download_all(files: dict[int, str], sector: int, workers: int = 8,
                 cache_dir: Path = CACHE_DIR, mission: Mission = TESS) -> dict[int, Path]:
    """Download many light curves at once. Waiting for a server takes no CPU, so threads
    are enough. Returns the files that arrived; failures are logged and left out."""
    paths = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download, url, cache_path(f"TIC {tic}", sector, cache_dir, mission)): tic
                   for tic, url in files.items()}
        for future in as_completed(futures):
            tic = futures[future]
            try:
                paths[tic] = future.result()
            except (OSError, http.client.HTTPException) as error:  # incl. a cut-off file
                log.warning("TIC %d: download failed: %s", tic, error)
    return paths


def search_star(tic: int, sector: int, path: Path, settings: Settings) -> list[dict]:
    """Search one star. Returns one row per candidate, or a single row with number 0 when there
    is none, or with the error when something went wrong: one bad star must not stop the rest.
    Runs in a worker process, so it gets a file name, not a light curve, and returns plain rows."""
    start = time.perf_counter()
    star = {"tic": tic, "sector": sector}
    try:
        lc = lk.read(path).remove_nans().normalize()  # as load_sectors gives them
        star |= {"tmag": lc.meta.get("TESSMAG"), "star_radius": lc.meta.get("RADIUS"),
                 "teff": lc.meta.get("TEFF"), "points": len(lc),
                 "noise_ppm": round(noise(lc, settings.window_days) * 1e6, 1)}
        result = analyse_lightcurve(lc, f"TIC {tic}", settings, [sector])
    except Exception as error:  # anything at all: record it and go on
        return [star | {"number": 0, "error": f"{type(error).__name__}: {error}",
                        "seconds": round(time.perf_counter() - start, 1)}]

    rows = []
    for f in result.findings:
        c = f.candidate
        rows.append(star | {
            "number": f.number, "period": c.period, "transit_time": c.transit_time,
            "duration_hours": c.duration * 24, "depth_ppm": c.depth * 1e6, "snr": c.snr,
            "red_noise_snr": f.red_noise_snr, "passes": f.passes, "problems": "; ".join(f.problems),
            "planet_radius": None if f.world is None else f.world.radius,
        })
    rows = rows or [star | {"number": 0}]
    for row in rows:
        row["seconds"] = round(time.perf_counter() - start, 1)
    return rows


def ignore_interrupts() -> None:
    """Run in each worker process as it starts: Ctrl-C is for the main process to handle."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def done_stars(table: Path) -> set[int]:
    """The stars already in the table, so a run that was stopped can carry on where it was."""
    if not table.exists():
        return set()
    with open(table, newline="") as file:
        return {int(row["tic"]) for row in csv.DictReader(file)}


def run_all(work: Callable[..., list[dict]], jobs: dict[int, tuple], table: Path,
            columns: list[str], workers: int) -> int:
    """Run `work(*jobs[tic])` for every star not yet in `table`, `workers` at a time, adding
    the rows it returns to the table as soon as each star is finished. The work needs the CPU,
    so each worker is a separate process (Python runs only one thread of Python code at a
    time). Returns how many stars were done.

    Ctrl-C stops the run politely: the stars already done stay in the table, and the same
    command carries on from there."""
    done_before = done_stars(table)  # read once: the table can be long
    todo = {tic: job for tic, job in jobs.items() if tic not in done_before}
    table.parent.mkdir(parents=True, exist_ok=True)
    new_table = not table.exists()
    stop = []  # becomes non-empty when Ctrl-C is pressed

    def ask_to_stop(signum, frame) -> None:
        log.warning("stopping: finishing the stars being searched now")
        stop.append(signum)

    done = 0
    start = time.perf_counter()
    previous_handler = signal.signal(signal.SIGINT, ask_to_stop)
    pool = ProcessPoolExecutor(max_workers=workers, initializer=ignore_interrupts)
    try:
        with open(table, "a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            if new_table:
                writer.writeheader()
            futures = [pool.submit(work, *job) for job in todo.values()]
            for future in as_completed(futures):
                rows = future.result()
                writer.writerows(rows)
                file.flush()  # on disk now, in case the run is stopped
                done += 1
                minutes = (time.perf_counter() - start) / 60
                log.info("%d/%d: TIC %d, %d row(s), %.1f stars a minute", done, len(todo),
                         rows[0]["tic"], len(rows), done / minutes)
                if stop:
                    break
    finally:
        # Drop the stars still waiting; wait only for the few being worked on right now.
        pool.shutdown(wait=True, cancel_futures=True)
        signal.signal(signal.SIGINT, previous_handler)
    if stop:
        log.warning("stopped after %d of %d stars: run the same command again to carry on",
                    done, len(todo))
    return done


def search_all(paths: dict[int, Path], sector: int, settings: Settings, table: Path,
               workers: int) -> int:
    """Search every star not yet in `table` with lesson 16's pipeline. Returns how many stars
    were searched."""
    jobs = {tic: (tic, sector, path, settings) for tic, path in paths.items()}
    return run_all(search_star, jobs, table, COLUMNS, workers)


def survey(sector: int, stars: int, settings: Settings, table: Path, workers: int,
           seed: int = 0, extra: set[int] = frozenset()) -> int:
    """Search `stars` stars from `sector`, picked at random (the same ones for the same seed),
    and the `extra` stars too, if they have 2-minute light curves in the sector."""
    files = sector_files(sector)
    chosen_tics = set(choose(list(files), stars, seed)) | (extra & files.keys())
    chosen = {tic: files[tic] for tic in sorted(chosen_tics)}
    log.info("sector %d: %d stars with 2-minute light curves; searching %d", sector, len(files), len(chosen))
    paths = download_all(chosen, sector, workers=8)
    return search_all(paths, sector, settings, table, workers)


def read_table(table: Path) -> list[dict]:
    with open(table, newline="") as file:
        return list(csv.DictReader(file))
