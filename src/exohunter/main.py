from pathlib import Path

import matplotlib.pyplot as plt

from exohunter.archive import archive_row, load_archive
from exohunter.clean import clean, flatten
from exohunter.data import KEPLER, load_sectors
from exohunter.fit import fit_transit
from exohunter.plots import plot_fit
from exohunter.search import find_planets, star_density, transit_mask
from exohunter.vet import problems, red_noise_snr
from exohunter.world import world_from_fit

TARGET = "Kepler-10"
QUARTERS = [1, 2, 3, 4]
NAMES = {0.8375: "Kepler-10 b", 45.29: "Kepler-10 c"}  # by period, rounded as here
WINDOW = 1.0  # days


def main() -> None:
    archive = load_archive()
    lc = load_sectors(TARGET, QUARTERS, mission=KEPLER)
    print(f"{TARGET}, quarters {QUARTERS}: {len(lc)} measurements over "
          f"{lc.time.value[-1] - lc.time.value[0]:.0f} days")
    found, _ = find_planets(lc, WINDOW, max_planets=3)
    flat = clean(flatten(lc, WINDOW, mask=transit_mask(lc, found))[0])
    radius, logg, teff = (lc.meta[key] for key in ("RADIUS", "LOGG", "TEFF"))
    density = star_density(radius, logg)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes[0, 0].plot(lc.time.value, lc.flux.value, ".", color="black", markersize=1)
    axes[0, 0].set_xlabel("Time [BKJD: days]")
    axes[0, 0].set_ylabel("Normalized flux")
    axes[0, 0].set_title(f"{TARGET}: Kepler quarters {QUARTERS}")
    panels = iter([axes[0, 1], axes[1, 0]])

    for candidate in found:
        alone = flat[~transit_mask(flat, [c for c in found if c is not candidate])]
        doubts = problems(alone, candidate)
        name = next((n for p, n in NAMES.items() if abs(candidate.period - p) < 0.01), None)
        print(f"  {candidate.period:9.4f} d  red-noise SNR {red_noise_snr(alone, candidate):6.1f}  "
              + ("PASSES" if not doubts else "rejected: " + "; ".join(doubts)))
        if doubts or name is None:
            continue

        fit = fit_transit(alone, candidate, star_density=density)
        world = world_from_fit(name, fit, radius, logg, teff)
        row = archive_row(archive, name)
        print(f"    {name}: {world.radius:.2f} +- {world.radius_error:.2f} Earth radii "
              f"(archive {row['pl_rade']:.2f}), b = {fit.values['impact']:.2f}, "
              f"{world.temperature:.0f} K")
        plot_fit(next(panels), alone, fit, f"{name}: Rp = {world.radius:.2f} Earth radii")

        if name == "Kepler-10 b":
            sharp = fit_transit(alone, candidate, star_density=density, exposure=0.0)
            smeared = world_from_fit(name, sharp, radius, logg, teff)
            print(f"    ... without the 30-minute exposures: {smeared.radius:.2f} Earth radii, "
                  f"b = {sharp.values['impact']:.2f}")
            plot_fit(axes[1, 1], alone, sharp,
                     f"{name}, ignoring the exposures: Rp = {smeared.radius:.2f} Earth radii")

    fig.suptitle("Kepler data")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/15-kepler.png", dpi=150)
    print("Saved plots/15-kepler.png")