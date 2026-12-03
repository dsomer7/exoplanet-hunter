from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from exohunter.clean import clean, flatten
from exohunter.data import load_sectors
from exohunter.measure import transit_depth
from exohunter.planets import L_98_59_B, L_98_59_C, L_98_59_D
from exohunter.plots import plot_folded, plot_periodogram
from exohunter.search import find_planets, transit_mask

KNOWN = [L_98_59_B, L_98_59_C, L_98_59_D]
WINDOW = 1.0  # days


def main() -> None:
    lc = load_sectors("L 98-59", [8, 9, 10])
    star_radius = lc.meta["RADIUS"] * u.R_sun
    print(f"L 98-59: {len(lc)} measurements, star radius {star_radius:.2f}")

    found, periodograms = find_planets(lc, WINDOW)

    # Flatten once more, with every candidate's transits masked, to measure them.
    flat = clean(flatten(lc, WINDOW, mask=transit_mask(lc, found))[0])

    n = len(found)
    fig, axes = plt.subplots(2, n, figsize=(5 * n, 8.5))
    for i, candidate in enumerate(found):
        others = [c for c in found if c is not candidate]
        alone = flat[~transit_mask(flat, others)]  # this candidate's transits only
        folded = alone.fold(period=candidate.period, epoch_time=candidate.transit_time)
        depth = transit_depth(folded, transit_time=0.0, duration=candidate.duration)
        radius = (np.sqrt(max(depth, 0)) * star_radius).to(u.R_earth)

        match = [p for p in KNOWN if abs(p.period - candidate.period) / p.period < 0.01]
        known = f"= {match[0].name} ({match[0].radius_earth} earthRad)" if match else "unknown"
        print(f"candidate {i + 1}: period {candidate.period:.4f} d, depth {depth * 1e6:.0f} ppm, "
              f"radius {radius:.2f}, SNR {candidate.snr:.1f}  {known}")

        plot_periodogram(axes[0, i], periodograms[i], candidate.period, f"Search {i + 1}")
        plot_folded(axes[1, i], folded, f"{candidate.period:.4f} d, {radius:.2f}", bin_minutes=10)
        axes[1, i].set_xlim(-4, 4)
        axes[1, i].set_ylim(0.997, 1.002)

    fig.suptitle("L 98-59, TESS sectors 8-10: search, mask, search again")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/09-l98-59-planets.png", dpi=150)
    print("Saved plots/09-l98-59-planets.png")