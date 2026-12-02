from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from exohunter.clean import clean, flatten
from exohunter.data import load_lightcurve
from exohunter.measure import transit_depth
from exohunter.planets import PI_MEN_C
from exohunter.plots import plot_folded, plot_periodogram
from exohunter.search import bls_search


def main() -> None:
    lc = load_lightcurve("Pi Mensae", sector=1).remove_nans().normalize()

    # A blind search: we don't know where the transits are, so nothing is masked.
    flat = clean(flatten(lc, window_days=0.5)[0])
    candidate, pg = bls_search(flat)
    shortest, longest = pg.period[0].value, pg.period[-1].value
    print(f"tried {len(pg.period)} periods from {shortest:.2f} to {longest:.2f} days")
    print(f"best: period {candidate.period:.5f} d, transit at {candidate.transit_time:.4f}")
    print(f"      duration {candidate.duration * 24:.1f} h, depth {candidate.depth * 1e6:.0f} ppm")
    print(f"      SNR {candidate.snr:.1f}")
    print(f"archive: period {PI_MEN_C.period:.5f} d, transit at {PI_MEN_C.transit_time:.4f}")

    # Now that we know where the transits are, flatten again with them masked.
    mask = lc.create_transit_mask(
        period=candidate.period,
        transit_time=candidate.transit_time,
        duration=1.5 * candidate.duration,
    )
    flat = clean(flatten(lc, window_days=0.5, mask=mask)[0])
    folded = flat.fold(period=candidate.period, epoch_time=candidate.transit_time)
    depth = transit_depth(folded, transit_time=0.0, duration=candidate.duration)
    radius = (np.sqrt(depth) * lc.meta["RADIUS"] * u.R_sun).to(u.R_earth)
    print(f"after re-flattening: depth {depth * 1e6:.0f} ppm, radius {radius:.2f}")

    fig, axes = plt.subplot_mosaic([["pg"], ["folded"]], figsize=(12, 9))
    plot_periodogram(axes["pg"], pg, candidate.period, "BLS periodogram, Pi Mensae, sector 1")
    title = f"Folded at the period BLS found: {candidate.period:.5f} days"
    plot_folded(axes["folded"], folded, title)
    axes["folded"].set_xlim(-8, 8)
    axes["folded"].set_ylim(0.9990, 1.0006)

    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/06-pimen-bls.png", dpi=150)
    print("Saved plots/06-pimen-bls.png")