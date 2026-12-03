from pathlib import Path

import matplotlib.pyplot as plt

from exohunter.archive import archive_row, load_archive
from exohunter.clean import clean, flatten
from exohunter.data import load_sectors
from exohunter.fit import fit_transit
from exohunter.planets import (
    HD_21749_B,
    L_98_59_B,
    L_98_59_C,
    L_98_59_D,
    PI_MEN_C,
    WASP_121_B,
)
from exohunter.plots import plot_population
from exohunter.search import Candidate, find_planets, star_density, transit_mask
from exohunter.world import World, world_from_fit

SYSTEMS = [("WASP-121", [7], 1), ("Pi Mensae", [1], 1), ("L 98-59", [8, 9, 10], 3), ("HD 21749", [1, 2, 3], 1)]
KNOWN = [WASP_121_B, PI_MEN_C, L_98_59_B, L_98_59_C, L_98_59_D, HD_21749_B]
WINDOW = 1.0  # days


def name_of(target: str, candidate: Candidate) -> str:
    """The known planet with this period around this star, or a made-up name."""
    for planet in KNOWN:
        if planet.star == target and abs(planet.period - candidate.period) / planet.period < 0.01:
            return planet.name
    return f"{target} ({candidate.period:.2f} d)"


def main() -> None:
    archive = load_archive()
    worlds: list[World] = []

    for target, sectors, planets in SYSTEMS:
        lc = load_sectors(target, sectors)
        found, _ = find_planets(lc, WINDOW, max_planets=planets)
        flat = clean(flatten(lc, WINDOW, mask=transit_mask(lc, found))[0])
        radius, logg, teff = (lc.meta[key] for key in ("RADIUS", "LOGG", "TEFF"))

        for candidate in found:
            others = [c for c in found if c is not candidate]
            alone = flat[~transit_mask(flat, others)]
            fit = fit_transit(alone, candidate, star_density=star_density(radius, logg))
            world = world_from_fit(name_of(target, candidate), fit, radius, logg, teff)
            worlds.append(world)

            print(f"{world.name} ({world.size_class})")
            print(f"  radius      {world.radius:6.2f} +- {world.radius_error:.2f} Earth radii")
            print(f"  orbit       {world.orbit:6.4f} AU, every {world.period:.4f} days")
            print(f"  starlight   {world.insolation:6.1f} times the Earth's")
            print(f"  temperature {world.temperature:6.0f} K ({world.temperature - 273:.0f} C)")
            print(f"  habitable zone: {'yes' if world.habitable_zone else 'no'}")
            row = archive_row(archive, world.name)
            if row is not None:
                print(f"  archive:    {row['pl_rade']:.2f} Earth radii, {row['pl_orbsmax']:.4f} AU, "
                      f"{row['pl_insol']:.1f} x Earth, {row['pl_eqt']:.0f} K")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    plot_population(axes[0], archive, worlds, "period", "Our planets among the known ones")
    plot_population(axes[1], archive, worlds, "insolation", "How much starlight they get")
    fig.suptitle("From a dip to a world")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/14-worlds.png", dpi=150)
    print("Saved plots/14-worlds.png")