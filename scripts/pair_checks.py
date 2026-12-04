"""Lesson 22: fake planets, with transits in both years. How often is a pair found, and is the
true period among the periods allowed?"""

import os
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import lightkurve as lk
import numpy as np

from exohunter.data import TESS_FFI, cache_path
from exohunter.pairs import pair_star
from exohunter.survey import read_table
from exohunter.synthetic import box_model

STARS = 300
DEPTHS = [0.001, 0.002, 0.004]
HOURS = [4, 8, 12]


def fake_planet(tic: int, sectors: list[int]) -> tuple:
    """Give a quiet star a planet with a transit in sector 14 and one in the second year, and a
    period of 20 to 100 days: some have more transits in the data, some don't. Pair the star."""
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(tic)
    depth, hours = rng.choice(DEPTHS), rng.choice(HOURS)
    light = {}
    for s in sectors:
        path = cache_path(f"TIC {tic}", s, mission=TESS_FFI)
        light[s] = (lk.read(path).remove_nans().normalize(), lk.read(path, quality_bitmask="none"))
    t1 = rng.choice(light[sectors[0]][0].time.value)
    t2 = rng.choice(light[sectors[-1]][0].time.value)
    orbits = rng.integers(int(np.ceil((t2 - t1) / 100)), int((t2 - t1) // 20) + 1)
    period = (t2 - t1) / orbits  # a transit at t1 and at t2
    transits = 0
    for lc, raw in light.values():
        lc.flux = lc.flux * box_model(lc.time.value, period, t1, depth, hours / 24)
        raw.flux = raw.flux * box_model(raw.time.value, period, t1, depth, hours / 24)
        phase = (lc.time.value - t1 + period / 2) % period - period / 2
        transits += len(np.unique(np.round((lc.time.value[np.abs(phase) < hours / 48] - t1) / period)))

    def on_a_transit(t: float) -> bool:
        return abs((t - t1 + period / 2) % period - period / 2) < hours / 24

    pairs = [p for p in pair_star(tic, light) if on_a_transit(p.first.time) and on_a_transit(p.second.time)]
    allowed = any(abs(x - period) < 0.5 for p in pairs for x in p.periods)
    return depth, hours, transits, bool(pairs), allowed


def main() -> None:
    rows = read_table("results/hunt-14-40.csv")
    passing = {r["tic"] for r in rows if r["passes"] == "True"}
    sectors: dict[str, set[int]] = {}
    for r in rows:
        if not r["error"]:
            sectors.setdefault(r["tic"], set()).add(int(r["sector"]))
    quiet = sorted(int(t) for t, s in sectors.items() if t not in passing and 14 in s and len(s) >= 2)
    chosen = np.random.default_rng(0).choice(quiet, STARS, replace=False)
    jobs = [(int(t), sorted(sectors[str(t)])) for t in chosen]
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        results = list(pool.map(fake_planet, *zip(*jobs, strict=True)))

    print(f"{STARS} quiet stars, one fake planet each, period 20 to 100 days, transits in sector 14 "
          "and in 40 or 41")
    print(" depth  duration  fakes  pair found  true period allowed")
    table = Counter()
    for depth, hours, _, found, allowed in results:
        table[depth, hours] += np.array([1, found, allowed])
    for (depth, hours), (n, found, allowed) in sorted(table.items()):
        print(f"{depth * 1e6:5.0f} ppm  {hours:3d} h   {n:4d}   {found:4d} ({found / n:4.0%})   "
              f"{allowed:4d}")
    n, found, allowed = sum(table.values())
    print(f"all: {n} fakes, {found} with a pair found ({found / n:.0%}), true period allowed in "
          f"{allowed}")
    more = [r for r in results if r[2] > 2 and r[3]]
    print(f"with more than 2 transits in the data and a pair found: {len(more)}, true period "
          f"allowed in {sum(r[4] for r in more)}")


if __name__ == "__main__":
    main()
