from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from exohunter.clean import clean, flatten
from exohunter.data import load_lightcurve
from exohunter.plots import plot_recovery
from exohunter.recovery import (
    EARTH_IN_SUN_RADII,
    expected_snr,
    injection_recovery,
    sun_like_duration,
)

# Two stars TESS watched in sector 1 that have no known planets.
SUN_LIKE = ("TIC 149347948", "a Sun-like star, TESS magnitude 10.2")
BRIGHT = ("TIC 237334931", "a bright star, TESS magnitude 6.6")

PERIODS = [1, 2, 4, 8, 12]  # days
RADII = [1, 1.5, 2, 3, 4, 6]  # Earth radii


def main() -> None:
    runs = [(SUN_LIKE, 0.5), (SUN_LIKE, 1.0), (BRIGHT, 1.0)]
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.5))

    for ax, ((star, description), window) in zip(axes, runs):
        lc = load_lightcurve(star, sector=1).remove_nans().normalize()
        star_radius = lc.meta["RADIUS"]
        noise = np.std(clean(flatten(lc, window_days=window)[0]).flux.value)
        print(f"{star}, {description}: radius {star_radius:.2f} R_sun, noise {noise * 1e6:.0f} ppm")
        print(f"flattening window {window} days:")

        fractions = injection_recovery(lc, PERIODS, RADII, star_radius, window_days=window)

        snr = np.zeros_like(fractions)
        for i, radius in enumerate(RADII):
            depth = (radius * EARTH_IN_SUN_RADII / star_radius) ** 2
            for j, period in enumerate(PERIODS):
                snr[i, j] = expected_snr(depth, noise, len(lc), period, sun_like_duration(period))

        plot_recovery(ax, fractions, snr, PERIODS, RADII, f"{description}\n{window}-day window")

    fig.suptitle("Fake planets found by a blind search (3 tries each), TESS sector 1")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/07-injection-recovery.png", dpi=150)
    print("Saved plots/07-injection-recovery.png")