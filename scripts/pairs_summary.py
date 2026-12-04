"""What the pairing found: how many pairs, on which stars, and the stars with just one."""

import sys
from collections import Counter

from exohunter.survey import read_table

table = sys.argv[1] if len(sys.argv) > 1 else "results/pairs-14-40.csv"
rows = read_table(table)
pairs = [r for r in rows if r["number"] not in ("", "0")]
per_star = Counter(r["tic"] for r in pairs)
print(f"{len({r['tic'] for r in rows})} stars paired, {len(pairs)} pairs on {len(per_star)} stars, "
      f"{sum(bool(r['error']) for r in rows)} errors")
across = [r for r in pairs if r["sector1"] == "14"]
print(f"across the two years (sector 14 with 40 or 41): {len(across)} pairs on "
      f"{len({r['tic'] for r in across})} stars; within the second year (40 with 41): "
      f"{len(pairs) - len(across)}")
counts = Counter(per_star.values())
print("pairs per star:", ", ".join(f"{n}: {counts[n]}" for n in sorted(counts) if n <= 5),
      f", more: {sum(c for n, c in counts.items() if n > 5)}")
allowed = [len(r["periods"].split()) for r in pairs]
print(f"periods allowed per pair: median {sorted(allowed)[len(allowed) // 2]}, "
      f"none left in {allowed.count(0)} pairs")

alone = sorted((r for r in pairs if per_star[r["tic"]] == 1),
               key=lambda r: -min(float(r["snr1"]), float(r["snr2"])))
print(f"\n{len(alone)} stars with exactly one pair, the strongest first:")
print("      TIC  Tmag  sectors   times (BTJD)          depths (ppm)    hours  SNRs        "
      "periods  shortest  from duration")
for r in alone:
    periods = [float(p) for p in r["periods"].split()]
    shortest = f"{min(periods):8.2f}" if periods else "       -"
    estimate = r["period_from_duration"] or "-"
    print(f"{int(r['tic']):9d} {float(r['tmag']):5.1f}  {r['sector1']:>2s}->{r['sector2']:<3s} "
          f"{float(r['time1']):9.3f} {float(r['time2']):9.3f}  {float(r['depth1_ppm']):7.0f} "
          f"{float(r['depth2_ppm']):7.0f}  {float(r['duration_hours']):5.1f}  "
          f"{float(r['snr1']):5.1f} {float(r['snr2']):5.1f}  {len(periods):5d} {shortest}  {estimate:>8s}")
