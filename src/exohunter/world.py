"""From a fitted transit to a world: its size, its orbit and how much starlight it gets."""

from dataclasses import dataclass

import numpy as np

from exohunter.fit import EARTH_A_OVER_R, Fit
from exohunter.search import SUN_LOGG
from exohunter.vet import EARTH_RADII_PER_SUN

SUN_TEFF = 5772.0   # kelvin
# The habitable zone around a Sun-like star, as starlight received compared with the Earth's
# (Kopparapu et al. 2013): closer in, oceans boil away; further out, no greenhouse keeps them liquid.
HABITABLE_INNER = 1.107
HABITABLE_OUTER = 0.356
# Size classes used for the Kepler mission's planets (Borucki et al. 2011), in Earth radii.
SIZES = [(1.25, "Earth-size"), (2.0, "super-Earth"), (6.0, "Neptune-size"), (15.0, "Jupiter-size")]


@dataclass(frozen=True)
class World:
    """A planet, in physical units."""

    name: str
    period: float  # days
    radius: float  # Earth radii
    radius_error: float
    orbit: float  # semi-major axis, AU
    insolation: float  # starlight received, Earth = 1
    temperature: float  # equilibrium temperature, kelvin

    @property
    def size_class(self) -> str:
        return next((name for limit, name in SIZES if self.radius < limit), "larger than Jupiter")

    @property
    def habitable_zone(self) -> bool:
        return HABITABLE_OUTER <= self.insolation <= HABITABLE_INNER


def star_mass(radius: float, logg: float) -> float:
    """The star's mass in Suns: gravity is mass / radius^2, so mass is gravity x radius^2."""
    return 10 ** (logg - SUN_LOGG) * radius**2


def orbit_au(period: float, mass: float) -> float:
    """Kepler's third law: the orbit's size in AU, for a period in days around a star of
    `mass` Suns. (A year around the Sun: 1 AU.)"""
    return (mass * (period / 365.25) ** 2) ** (1 / 3)


def luminosity(radius: float, teff: float) -> float:
    """How much light the star gives out, in Suns: its area times temperature to the fourth."""
    return radius**2 * (teff / SUN_TEFF) ** 4


def equilibrium_temperature(teff: float, star_radius: float, orbit: float) -> float:
    """The temperature of a planet that absorbs all its starlight and spreads the heat around
    evenly, in kelvin. `star_radius` in Suns, `orbit` in AU."""
    return teff * np.sqrt(star_radius / (2 * orbit * EARTH_A_OVER_R))


def world_from_fit(name: str, fit: Fit, star_radius: float, star_logg: float,
                   star_teff: float) -> World:
    """Turn a transit fit and the star's catalogue values into a planet in physical units."""
    period = fit.values["period"]
    orbit = orbit_au(period, star_mass(star_radius, star_logg))
    return World(
        name=name,
        period=period,
        radius=fit.values["radius_ratio"] * star_radius * EARTH_RADII_PER_SUN,
        radius_error=fit.errors["radius_ratio"] * star_radius * EARTH_RADII_PER_SUN,
        orbit=orbit,
        insolation=luminosity(star_radius, star_teff) / orbit**2,
        temperature=equilibrium_temperature(star_teff, star_radius, orbit),
    )
