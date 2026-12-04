"""Lesson 22: does pairing find TOI-199 b's period from its two transits?"""

import logging
import warnings

from exohunter.data import load_lightcurve
from exohunter.pairs import pair_star

warnings.filterwarnings("ignore")
logging.getLogger("lightkurve").setLevel(logging.ERROR)  # its notes about quality flags
TIC = 309792357  # TOI-199: sectors 1 to 13, 2-minute data

sectors = {}
for sector in range(1, 14):
    lc = load_lightcurve(f"TIC {TIC}", sector).remove_nans().normalize()
    raw = load_lightcurve(f"TIC {TIC}", sector, quality_bitmask="none")
    sectors[sector] = (lc, raw)

for pair in pair_star(TIC, sectors):
    a, b = pair.first, pair.second
    print(f"sectors {pair.sectors[0]} and {pair.sectors[1]}: {a.time:.2f} and {b.time:.2f}, "
          f"{b.time - a.time:.2f} days apart")
    print(f"  depths {a.depth * 1e6:.0f} and {b.depth * 1e6:.0f} ppm, "
          f"durations {a.duration * 24:.1f} and {b.duration * 24:.1f} hours")
    print(f"  {len(pair.periods) + len(pair.ruled)} possible periods, {len(pair.ruled)} ruled out")
    print(f"  allowed: {', '.join(f'{p:.2f}' for p in pair.periods)}")
    print(f"  ruled out (the longest five): {', '.join(f'{p:.2f}' for p in pair.ruled[:5])}")
