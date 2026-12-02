from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from exohunter.clean import clean, flatten
from exohunter.data import load_lightcurve
from exohunter.measure import predicted_transits, transit_depth
from exohunter.planets import PI_MEN_C
from exohunter.plots import plot_folded


def main() -> None:
    planet = PI_MEN_C
    lc = load_lightcurve(planet.star, sector=1).remove_nans().normalize()

    transits = predicted_transits(lc, planet.period, planet.transit_time)
    print(f"{len(transits)} transits, at {np.round(transits, 2)}")

    mask = lc.create_transit_mask(
        period=planet.period, transit_time=planet.transit_time, duration=1.5 * planet.duration
    )
    flat = clean(flatten(lc, window_days=0.5, mask=mask)[0])

    folded = flat.fold(period=planet.period, epoch_time=planet.transit_time)
    depth = transit_depth(folded, transit_time=0.0, duration=planet.duration)

    noise = np.std(flat.flux.value)
    n_in_transit = np.sum(np.abs(folded.time.value) < planet.duration / 2)
    snr = depth / noise * np.sqrt(n_in_transit)
    print(f"depth {depth * 1e6:.0f} ppm; scatter of one measurement {noise * 1e6:.0f} ppm")
    print(f"{n_in_transit} measurements in transit: signal-to-noise {snr:.0f}")

    star_radius = lc.meta["RADIUS"] * u.R_sun
    planet_radius = (np.sqrt(depth) * star_radius).to(u.R_earth)
    print(f"planet radius {planet_radius:.2f} (archive: {planet.radius_earth:.2f} earthRad)")

    wrong_period = planet.period + 0.05
    smeared = flat.fold(period=wrong_period, epoch_time=planet.transit_time)

    fig, axes = plt.subplot_mosaic([["lc", "lc"], ["folded", "wrong"]], figsize=(13, 9))
    flat.scatter(ax=axes["lc"], label=None)
    for t in transits:
        axes["lc"].axvline(t, color="green", alpha=0.2, linewidth=5, zorder=0)
    axes["lc"].set_title("Flattened light curve: the five transits are in the green bands")
    title = f"Folded at {planet.period:.4f} days: depth {depth * 1e6:.0f} ppm"
    plot_folded(axes["folded"], folded, title)
    plot_folded(axes["wrong"], smeared, f"Folded at {wrong_period:.4f} days: smeared out")
    for name in ("folded", "wrong"):
        axes[name].set_xlim(-8, 8)
        axes[name].set_ylim(0.9990, 1.0006)

    fig.suptitle(f"{planet.name}: a planet twice the size of Earth, TESS sector 1")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/05-pimen-folded.png", dpi=150)
    print("Saved plots/05-pimen-folded.png")