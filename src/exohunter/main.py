from pathlib import Path

import matplotlib.pyplot as plt

from exohunter.clean import clean, flatten
from exohunter.data import load_sectors
from exohunter.plots import plot_odd_even, plot_secondary
from exohunter.search import find_planets, transit_mask
from exohunter.vet import max_secondary, odd_even, problems, secondary_eclipse, transit_depths

SYSTEMS = [
    ("TIC 260304296", [1, 2, 3]),  # TOI-187
    ("TIC 300871545", [1, 2]),  # TOI-184
    ("WASP-121", [7]),
]
WINDOW = 1.0  # days


def main() -> None:
    fig, axes = plt.subplots(len(SYSTEMS), 2, figsize=(14, 4.5 * len(SYSTEMS)))

    for row, (target, sectors) in zip(axes, SYSTEMS):
        print(f"{target}, sectors {sectors}:")
        lc = load_sectors(target, sectors)
        found, _ = find_planets(lc, WINDOW, max_planets=1)
        candidate = found[0]
        flat = clean(flatten(lc, WINDOW, mask=transit_mask(lc, found))[0])

        depths = transit_depths(flat, candidate)
        odd, even, apart = odd_even(flat, candidate)
        secondary, error = secondary_eclipse(flat, candidate)
        depth = sum(depths.values()) / len(depths)
        star = [flat.meta[key] for key in ("RADIUS", "LOGG", "TEFF")]
        limit = max_secondary(depth, candidate.period, *star)
        print(f"  period {candidate.period:.4f} d, {len(depths)} transits, depth {depth * 1e6:.0f} ppm")
        print(f"  odd {odd * 1e6:.0f} ppm, even {even * 1e6:.0f} ppm: {apart:.1f} sigma apart")
        print(f"  secondary {secondary * 1e6:.0f} +- {error * 1e6:.0f} ppm, "
              f"a planet could give at most {limit * 1e6:.0f} ppm")
        doubts = problems(flat, candidate)
        print("  PASSES" if not doubts else "  rejected:\n    " + "\n    ".join(doubts))

        name = f"{target}, P = {candidate.period:.4f} d"
        plot_odd_even(row[0], flat, candidate, f"{name}: odd and even transits")
        plot_secondary(row[1], flat, candidate, limit, f"{name}: half an orbit later")

    fig.suptitle("Eclipsing binaries")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/11-eclipsing-binaries.png", dpi=150)
    print("Saved plots/11-eclipsing-binaries.png")