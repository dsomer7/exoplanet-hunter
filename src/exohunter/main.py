from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from exohunter.clean import clean, flatten
from exohunter.data import load_lightcurve
from exohunter.measure import predicted_transits, transit_depth
from exohunter.planets import TOI_837_B


def main() -> None:
    planet = TOI_837_B
    lc = load_lightcurve(planet.star, sector=10).remove_nans().normalize()

    transits = predicted_transits(lc, planet.period, planet.transit_time)
    print(f"transits expected at {np.round(transits, 3)}")

    mask = lc.create_transit_mask(
        period=planet.period, transit_time=planet.transit_time, duration=1.5 * planet.duration
    )
    flat, trend = flatten(lc, window_days=0.5, mask=mask)
    flat = clean(flat)

    versions = {
        "lightkurve's default window (101 measurements = 3.4 h)": clean(lc.flatten()),
        "0.5-day window": clean(flatten(lc, window_days=0.5)[0]),
        "0.5-day window, transits masked": flat,
    }
    for label, version in versions.items():
        depths = [transit_depth(version, tt, planet.duration) for tt in transits]
        print(f"{label}: depths {np.round(np.array(depths) * 100, 3)}%")
    before, after = np.std(lc.flux.value), np.std(flat.flux.value)
    print(f"scatter before: {before * 1e6:.0f} ppm, after: {after * 1e6:.0f} ppm")

    fig, axes = plt.subplot_mosaic(
        [["raw", "raw", "raw"], ["flat", "flat", "flat"], ["a", "b", "c"]], figsize=(13, 11)
    )
    lc.scatter(ax=axes["raw"], label=None)
    trend.plot(ax=axes["raw"], color="red", linewidth=1.5, label="trend")
    axes["raw"].set_title("Normalised light curve and the trend fitted to it")
    flat.scatter(ax=axes["flat"], label=None)
    axes["flat"].set_title("Flattened: divided by the trend")
    for name in ("raw", "flat"):
        for tt in transits:
            axes[name].axvline(tt, color="green", alpha=0.2, linewidth=5, zorder=0)

    for name, (label, version) in zip("abc", versions.items()):
        zoom = version.truncate(transits[0] - 0.3, transits[0] + 0.3)
        hours = (zoom.time.value - transits[0]) * 24
        axes[name].plot(hours, zoom.flux.value, ".", markersize=3)
        axes[name].set_ylim(0.993, 1.004)
        axes[name].set_xlabel("Hours from the middle of the transit")
        axes[name].set_title(label, fontsize=9)

    fig.suptitle(f"{planet.name}, TESS sector 10")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/04-toi837-flatten.png", dpi=150)
    print("Saved plots/04-toi837-flatten.png")