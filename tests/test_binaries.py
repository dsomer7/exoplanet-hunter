import lightkurve as lk
import numpy as np
import pytest

from exohunter.search import Candidate
from exohunter.synthetic import fake_lightcurve, inject_transits
from exohunter.vet import (
    max_secondary,
    odd_even,
    planck_ratio,
    problems,
    secondary_eclipse,
    transit_depths,
)

# A star like the Sun, as a TESS file's header would describe it.
SUN = {"RADIUS": 1.0, "LOGG": 4.438, "TEFF": 5772.0}


def planet(**changes):
    """The candidate matching fake_lightcurve's default planet, with any field changed."""
    fields = {"period": 3.0, "transit_time": 1.0, "duration": 0.1, "depth": 0.01, "snr": 50.0}
    return Candidate(**(fields | changes))


def with_second_dip(lc: lk.LightCurve, period: float, t0: float, depth: float) -> lk.LightCurve:
    """A copy of `lc` with a second series of 0.1-day dips, and the Sun's values in its header."""
    dipped = inject_transits(lc, period, t0, depth, duration=0.1)
    dipped.meta.update(SUN)
    return dipped


def test_transit_depths_measures_every_transit():
    depths = transit_depths(fake_lightcurve(), planet())
    assert list(depths) == list(range(9))  # transits 0 to 8, at days 1, 4, ..., 25
    assert np.mean(list(depths.values())) == pytest.approx(0.01, abs=0.0005)


def test_odd_even_of_a_planet():
    odd, even, apart = odd_even(fake_lightcurve(), planet())
    assert odd == pytest.approx(even, abs=0.0005)
    assert apart < 3


def test_odd_even_of_a_binary():
    # Eclipses every 3 days, alternately 1% and 0.6% deep: two stars with a 6-day orbit.
    binary = with_second_dip(fake_lightcurve(period=6.0, t0=1.0), period=6.0, t0=4.0, depth=0.006)
    odd, even, apart = odd_even(binary, planet())
    assert even == pytest.approx(0.01, abs=0.0005)
    assert odd == pytest.approx(0.006, abs=0.0005)
    assert apart > 10
    assert "odd and even" in problems(binary, planet())[0]


def test_secondary_eclipse():
    lc = with_second_dip(fake_lightcurve(), period=3.0, t0=2.5, depth=0.001)
    depth, error = secondary_eclipse(lc, planet())
    assert depth == pytest.approx(0.001, abs=3 * error)
    assert depth / error > 5


def test_planck_ratio():
    assert planck_ratio(5772, 5772) == pytest.approx(1)
    assert planck_ratio(3000, 6000) < 0.1  # at TESS's wavelength, half the temperature is far dimmer


def test_max_secondary_for_the_earth():
    # The Earth is 215 Suns' radii from the Sun: reflecting everything, it would send back
    # 1/215^2 of what its area blocks. At about 360 K, its own glow adds nothing at 0.8 micrometres.
    assert max_secondary(0.01, 365.25, 1.0, 4.438, 5772) == pytest.approx(0.01 / 215**2, rel=0.02)


def test_problems_catches_a_binary_by_its_secondary_eclipse():
    hot = with_second_dip(fake_lightcurve(), period=3.0, t0=2.5, depth=0.002)
    assert any("secondary eclipse" in p for p in problems(hot, planet()))
    assert problems(with_second_dip(fake_lightcurve(), 3.0, 2.5, 0.0), planet()) == []


def test_problems_catches_a_star_too_big_to_be_a_planet():
    # 4% deep: 0.2 Suns' radii, 21.8 Earth radii, in front of the Sun; 24 around a 1.1-Sun star.
    big = with_second_dip(fake_lightcurve(depth=0.04), 3.0, 2.5, 0.0)
    assert problems(big, planet(depth=0.04)) == []
    big.meta["RADIUS"] = 1.1
    assert "too big" in problems(big, planet(depth=0.04))[0]
