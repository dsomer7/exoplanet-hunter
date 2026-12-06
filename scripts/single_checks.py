"""What do the checks for single events reject? Real events, and fake transits, in lesson 18's stars."""

import csv
import os
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import lightkurve as lk
import numpy as np

from exohunter.glitches import check_events
from exohunter.synthetic import box_model
from exohunter.toi import load_tois, tois_by_star

CHECKS = {"SNR": "weak once refined", "edge": "near an edge", "lopsided": "lopsided",
          "recover": "doesn't recover", "background": "background rises"}
FAKES = 10  # fake transits per star, one at a time
DEPTH = 0.002


def which(problems: tuple[str, ...]) -> list[str]:
    """The names of the checks that a list of problems comes from."""
    return [name for name in CHECKS if any(name in p for p in problems)]


def try_star(tic: int) -> tuple[list, list]:
    warnings.filterwarnings("ignore")
    path = f"data/tic-{tic}_s10.fits"
    lc = lk.read(path).remove_nans().normalize()
    raw = lk.read(path, quality_bitmask="none")
    real = [(tic, c) for c in check_events(lc, raw)]

    # Fake transits at any time with data, edges included: what a real planet would face.
    rng = np.random.default_rng(tic)
    time = lc.time.value
    fakes = []
    for _ in range(FAKES):
        when, hours = time[rng.integers(len(time))], rng.choice([2, 4, 8, 12])
        faked = lc.copy()
        faked.flux = lc.flux * box_model(time, 1000.0, when, DEPTH, hours / 24)
        hits = [c for c in check_events(faked, raw) if abs(c.event.time - when) < max(hours / 48, 0.1)]
        fakes.append(hits[0] if hits else None)
    return real, fakes


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    table = list(csv.DictReader(open("results/blind-10.csv")))
    tois = tois_by_star(load_tois(), 10)
    stars = sorted({int(r["tic"]) for r in table if not r["error"] and int(r["tic"]) not in tois})
    start = time.perf_counter()
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        results = list(pool.map(try_star, stars))
    real = [c for found, _ in results for _, c in found]
    fakes = [c for _, faked in results for c in faked]
    found = [c for c in fakes if c is not None]
    print(f"{len(stars)} stars of sector 10 without a TOI ({time.perf_counter() - start:.0f} s)")
    print(f"real events: {len(real)}, passing all checks: {sum(c.passes for c in real)}")
    print(f"fake transits ({DEPTH * 1e6:.0f} ppm, 2-12 hours): {len(fakes)}, found: {len(found)}, "
          f"passing all checks: {sum(c.passes for c in found)}")
    print(f"\n{'check':<20}{'real events':>12}{'only this':>11}{'fakes':>8}{'only this':>11}")
    for name, label in CHECKS.items():
        r = [which(c.problems) for c in real]
        f = [which(c.problems) for c in found]
        print(f"{label:<20}{sum(name in x for x in r):>12}{sum(x == [name] for x in r):>11}"
              f"{sum(name in x for x in f):>8}{sum(x == [name] for x in f):>11}")
    notes = Counter(bool(c.notes) for c in found)
    print(f"\nfakes with a desaturation note: {notes[True]} of {len(found)}")
    print("\nreal events that pass:")
    for found_on_star, _ in results:
        for tic, c in found_on_star:
            if c.passes:
                e = c.event
                print(f"  TIC {tic:<10} {e.time:9.2f} {e.duration * 24:5.1f} h {e.depth * 1e6:7.0f} ppm"
                      f"  SNR {e.snr:6.1f}")
