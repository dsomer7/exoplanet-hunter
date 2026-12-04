"""What the hunt found: events by sector, what each check rejected, and the spacecraft's busy times."""

import sys
from collections import Counter

import numpy as np

from exohunter.glitches import busy_times
from exohunter.survey import read_table

CHECKS = {"SNR": "SNR ", "edge": "edge", "lopsided": "lopsided", "recover": "recover",
          "background": "background"}


def time_ranges(times: list[float], gap: float = 0.3) -> str:
    """Times as ranges, like "1683.5-1684.2, 1687.5-1688.4"."""
    times = sorted(times)
    ranges = [[times[0], times[0]]]
    for t in times[1:]:
        if t - ranges[-1][1] > gap:
            ranges.append([t, t])
        ranges[-1][1] = t
    return ", ".join(f"{a:.1f}-{b:.1f}" for a, b in ranges)


table = sys.argv[1] if len(sys.argv) > 1 else "results/hunt-14-40.csv"
rows = read_table(table)
events = [r for r in rows if r["number"] not in ("", "0")]
passing = [r for r in events if r["passes"] == "True"]
print(f"{len({r['tic'] for r in rows})} stars, {len(events)} events, {len(passing)} passing, "
      f"{sum(bool(r['error']) for r in rows)} errors")
seconds = [float(r["seconds"]) for r in rows if r["seconds"]]
print(f"median {np.median(seconds):.1f} s per star (on one CPU)")

print("\nsector  stars  cadence  noise (ppm)  events  passing")
for sector in sorted({int(r["sector"]) for r in rows if r["sector"]}):
    here = [r for r in rows if r["sector"] == str(sector)]
    found = [r for r in here if r["number"] != "0"]
    cadence = Counter(r["cadence_minutes"] for r in here).most_common(1)[0][0]
    noise = np.median([float(r["noise_ppm"]) for r in here])
    print(f"{sector:6d} {len({r['tic'] for r in here}):6d} {cadence:>6s} min {noise:9.0f} "
          f"{len(found):9d} {sum(r['passes'] == 'True' for r in found):8d}")

per_star = Counter(Counter(r["tic"] for r in events).values())
print("\nevents per star (stars with any):", ", ".join(
    f"{n}: {per_star[n]}" for n in sorted(per_star) if n <= 5), f", more: "
    f"{sum(c for n, c in per_star.items() if n > 5)}")

print("\nwhat each check rejected (share of all events, and rejected by this check alone):")
failing = [r for r in events if r["passes"] != "True"]
for name, word in CHECKS.items():
    hit = [r for r in failing if word in r["problems"]]
    alone = [r for r in hit if sum(w in r["problems"] for w in CHECKS.values()) == 1]
    print(f"  {name:10s} {len(hit):5d} ({len(hit) / len(events):4.0%})   alone {len(alone):5d}")
print(f"desaturation notes on passing events: {sum('desaturation' in r['notes'] for r in passing)}")

print("\nbusy times: when far more stars dip at once than chance allows (all events, sector by sector)")
kept = []
for sector in sorted({int(r["sector"]) for r in events}):
    here = [r for r in events if r["sector"] == str(sector)]
    busy = busy_times([float(r["time"]) for r in here])
    print(f"  sector {sector}: {busy.sum()} of {len(here)} events, at "
          f"{time_ranges([float(r['time']) for r, b in zip(here, busy) if b])}")
    kept += [r for r, b in zip(here, busy) if not b and r["passes"] == "True"]
print(f"passing and not busy: {len(kept)} events on {len({r['tic'] for r in kept})} stars")
first = {r["tic"] for r in kept if r["sector"] == "14"}
second = {r["tic"] for r in kept if r["sector"] in ("40", "41")}
print(f"stars with such events in both years: {len(first & second)}")
depths = np.array([float(r["depth_ppm"]) for r in kept])
print("depths (ppm): 10%, 50%, 90%:", ", ".join(f"{d:.0f}" for d in np.percentile(depths, [10, 50, 90])))
