"""How many single transits does the event search find? Fake transits put into real quiet stars."""

import csv
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import lightkurve as lk
import numpy as np

from exohunter.clean import clean, flatten
from exohunter.events import find_events, red_noise, search_events
from exohunter.search import DURATIONS
from exohunter.synthetic import box_model
from exohunter.toi import load_tois, tois_by_star

HOURS = [2, 4, 8, 12, 16]  # transit durations to try
SNRS = [(4, 7), (7, 10), (10, 14), (14, 20)]  # ranges of the SNR a fake transit should have
TRIES = 8  # fake transits per star and duration
METHODS = {
    "1-day window, boxes up to 8 hours": lambda lc: find_events(clean(flatten(lc, 1.0)[0]), DURATIONS),
    "3-day window, boxes up to 16 hours": lambda lc: find_events(clean(flatten(lc, 3.0)[0])),
    "search_events: 2-day window, masked": search_events,
}


def far_from_edges(time: np.ndarray, rng: np.random.Generator) -> float:
    """A random time with data, at least a day from the start, the end and any gap."""
    gaps = np.where(np.diff(time) > 0.5)[0]
    edges = np.concatenate([[time[0], time[-1]], time[gaps], time[gaps + 1]])
    while True:
        when = rng.uniform(time[0], time[-1])
        if np.min(np.abs(edges - when)) > 1 and np.min(np.abs(time - when)) < 0.01:
            return when


def try_star(tic: int) -> list[tuple]:
    """Every method on one star: first as it is, then with each fake transit."""
    warnings.filterwarnings("ignore")
    lc = lk.read(f"data/tic-{tic}_s10.fits").remove_nans().normalize()
    time = lc.time.value
    rng = np.random.default_rng(tic)
    rows = [("as it is", name, len(method(lc))) for name, method in METHODS.items()]
    # The noise of averages as long as each transit, measured once, on the star as it is.
    flat = clean(flatten(lc, 3.0)[0])
    for hours in HOURS:
        noise = red_noise(flat.time.value, flat.flux.value, hours / 24)
        for _ in range(TRIES):
            snr = rng.uniform(4, 20)
            when = far_from_edges(time, rng)
            faked = lc.copy()
            faked.flux = lc.flux * box_model(time, 1000.0, when, snr * noise, hours / 24)
            for name, method in METHODS.items():
                found = any(abs(e.time - when) < max(hours / 48, 0.1) for e in method(faked))
                rows.append(("fake", name, hours, snr, found))
    return rows


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    table = list(csv.DictReader(open("results/blind-10.csv")))  # lesson 18's search
    tois = tois_by_star(load_tois(), 10)
    quiet = sorted({int(r["tic"]) for r in table
                    if r["number"] == "0" and not r["error"] and int(r["tic"]) not in tois})
    stars = sorted(np.random.default_rng(1).choice(quiet, 40, replace=False))
    start = time.perf_counter()
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        rows = [row for star_rows in pool.map(try_star, stars) for row in star_rows]
    print(f"{len(stars)} quiet stars of sector 10, {len(HOURS) * TRIES} fake transits each "
          f"({time.perf_counter() - start:.0f} s)")
    for name in METHODS:
        alone = sum(r[2] for r in rows if r[0] == "as it is" and r[1] == name)
        print(f"\n{name}\n  events in the stars as they are: {alone}")
        print("  SNR   " + "".join(f"{h:>5} h" for h in HOURS))
        for low, high in SNRS:
            found = [np.mean([r[4] for r in rows if r[0] == "fake" and r[1] == name and r[2] == h
                              and low <= r[3] < high]) for h in HOURS]
            print(f"{low:>3}-{high:<3} " + "".join(f"{f:>6.0%} " for f in found))
