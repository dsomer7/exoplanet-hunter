from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from exohunter.clean import clean, flatten, noise
from exohunter.data import load_lightcurve, load_sectors
from exohunter.measure import find_dips, fit_ephemeris, timing_residuals, transit_depth
from exohunter.planets import HD_21749_B, WASP_121_B
from exohunter.plots import plot_folded, plot_periodogram
from exohunter.search import bls_search

TARGET = "HD 21749"
SECTORS = [1, 2, 3, 4]
WINDOW = 1.0  # days, for flattening before a blind search (lesson 07)


def precise_period() -> None:
    """WASP-121 b's period from two sectors 700 days apart (lesson 03 used one)."""
    lc = clean(load_sectors("WASP-121", [7, 33]))
    dips = find_dips(lc, threshold=0.008)
    first = dips[dips < 1600]  # sector 7

    # The period from sector 7 alone, rejecting the half transit as in lesson 03.
    period, t0 = fit_ephemeris(first)
    good = np.abs(timing_residuals(first, period, t0)) < 5
    period_7, _ = fit_ephemeris(first[good])

    # Both sectors, counting the orbits across the gap with sector 7's period.
    period, t0 = fit_ephemeris(dips, rough_period=period_7)
    good = np.abs(timing_residuals(dips, period, t0)) < 5
    period, _ = fit_ephemeris(dips[good], rough_period=period_7)
    orbits = (dips[-1] - dips[0]) / period

    print(f"WASP-121 b: {len(dips)} transits over {orbits:.0f} orbits")
    for label, p in [("sector 7 alone", period_7), ("both sectors", period)]:
        print(f"  {label}: {p:.7f} d, off by {(p - WASP_121_B.period) * 86400:+.2f} s")


def main() -> None:
    precise_period()

    # Each sector on its own.
    noises = {}
    for sector in SECTORS:
        lc = load_lightcurve(TARGET, sector).remove_nans().normalize()
        candidate, _ = bls_search(clean(flatten(lc, WINDOW)[0]))
        noises[sector] = noise(lc, WINDOW)
        print(f"sector {sector}: noise {noises[sector] * 1e6:.0f} ppm, "
              f"best period {candidate.period:.2f} d, SNR {candidate.snr:.1f}")

    # Leave out sectors much noisier than the rest.
    typical = np.median(list(noises.values()))
    good = [sector for sector in SECTORS if noises[sector] < 2 * typical]
    print(f"using sectors {good}")

    lc = load_sectors(TARGET, good)
    flat = clean(flatten(lc, WINDOW)[0])
    candidate, pg = bls_search(flat)
    print(f"{len(pg.period)} periods tried, up to {pg.period[-1].value:.1f} days")
    print(f"best: period {candidate.period:.4f} d, transit at {candidate.transit_time:.3f}, "
          f"SNR {candidate.snr:.1f}")
    print(f"archive: period {HD_21749_B.period:.4f} d")

    mask = lc.create_transit_mask(
        period=candidate.period,
        transit_time=candidate.transit_time,
        duration=1.5 * candidate.duration,
    )
    flat = clean(flatten(lc, WINDOW, mask=mask)[0])
    folded = flat.fold(period=candidate.period, epoch_time=candidate.transit_time)
    depth = transit_depth(folded, transit_time=0.0, duration=HD_21749_B.duration)
    radius = (np.sqrt(depth) * lc.meta["RADIUS"] * u.R_sun).to(u.R_earth)
    print(f"depth {depth * 1e6:.0f} ppm, radius {radius:.2f} "
          f"(archive: {HD_21749_B.radius_earth} earthRad)")

    fig, axes = plt.subplot_mosaic([["lc", "lc"], ["pg", "folded"]], figsize=(14, 9))
    flat.scatter(ax=axes["lc"], label=None)
    axes["lc"].set_title(f"Sectors {', '.join(map(str, good))}, stitched and flattened")
    plot_periodogram(axes["pg"], pg, candidate.period, "BLS periodogram")
    plot_folded(axes["folded"], folded, f"Folded at {candidate.period:.4f} days", bin_minutes=30)
    axes["folded"].set_xlim(-10, 10)
    axes["folded"].set_ylim(0.9975, 1.0015)

    fig.suptitle(f"{HD_21749_B.name}: a 36-day orbit, longer than a TESS sector")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/08-hd21749-sectors.png", dpi=150)
    print("Saved plots/08-hd21749-sectors.png")