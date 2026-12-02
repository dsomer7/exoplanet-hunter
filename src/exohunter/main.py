from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from exohunter.clean import clean
from exohunter.data import load_lightcurve
from exohunter.measure import find_dips, fit_ephemeris, timing_residuals, transit_depth
from exohunter.planets import WASP_121_B


def main() -> None:
    lc = clean(load_lightcurve("WASP-121", sector=7))

    dips = find_dips(lc, threshold=0.008)
    print(f"found {len(dips)} dips:")
    print(np.round(dips, 3))

    period, t0 = fit_ephemeris(dips)
    o_minus_c = timing_residuals(dips, period, t0)
    good = np.abs(o_minus_c) < 5
    print(f"first fit: period {period:.5f} days; rejecting dips at {np.round(dips[~good], 3)}")

    period, t0 = fit_ephemeris(dips[good])
    o_minus_c = timing_residuals(dips, period, t0)
    print(f"period: {period:.5f} days (archive: {WASP_121_B.period:.5f})")

    duration = 0.12  # days, read off the zoomed-in plot
    depths = np.array([transit_depth(lc, t, duration) for t in dips[good]])
    depth = np.median(depths)
    print(f"depth: {depth * 100:.2f}% (scatter between transits: {depths.std() * 100:.2f}%)")

    star_radius = lc.meta["RADIUS"] * u.R_sun
    planet_radius = np.sqrt(depth) * star_radius
    print(f"star radius: {star_radius:.2f}")
    print(f"planet radius: {planet_radius.to(u.R_jup):.2f} = {planet_radius.to(u.R_earth):.1f}")
    print(f"(archive: {(WASP_121_B.radius_earth * u.R_earth).to(u.R_jup):.2f})")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    t = dips[4]
    lc.truncate(t - 0.25, t + 0.25).scatter(ax=axes[0], label=None)
    axes[0].axhline(1, color="grey")
    axes[0].axhline(1 - depth, color="red", label=f"depth {depth * 100:.2f}%")
    axes[0].axvline(t - duration / 2, color="orange", linestyle="--", label="duration")
    axes[0].axvline(t + duration / 2, color="orange", linestyle="--")
    axes[0].legend(loc="lower left")
    axes[0].set_title("One transit")

    epochs = np.round((dips - t0) / period)
    axes[1].plot(epochs[good], o_minus_c[good], "o", label="used")
    axes[1].plot(epochs[~good], o_minus_c[~good], "o", color="red", label="rejected")
    axes[1].axhline(0, color="grey")
    axes[1].legend()
    axes[1].set_xlabel("Transit number")
    axes[1].set_ylabel("Observed - calculated [minutes]")
    axes[1].set_title(f"Transit times vs. a period of {period:.5f} days")

    fig.suptitle("WASP-121 b, TESS sector 7")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/03-wasp121-measure.png", dpi=150)
    print("Saved plots/03-wasp121-measure.png")