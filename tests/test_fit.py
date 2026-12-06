import numpy as np
import pytest

from exohunter.fit import (
    NAMES,
    Fit,
    fit_duration_hours,
    fit_transit,
    model,
    star_density_from_orbit,
)
from exohunter.search import Candidate
from exohunter.synthetic import fake_lightcurve

# A hot Neptune around a Sun-like star: transit_time, period, k, a/R, b, q1, q2.
TRUE = [1.0, 3.0, 0.05, 9.0, 0.4, 0.36, 0.3]


def fit_of(params: list[float]) -> Fit:
    """A Fit with the given values (and no uncertainties), for testing its properties."""
    return Fit(dict(zip(NAMES, params)), dict.fromkeys(NAMES, 0.0), chi2=0.0, points=0)


def test_without_limb_darkening_the_depth_is_k_squared():
    time = np.linspace(0.9, 1.1, 2001)
    flux = model(time, [1.0, 3.0, 0.1, 9.0, 0.0, 0.0, 0.0])
    assert flux.min() == pytest.approx(0.99)
    assert flux[0] == 1.0  # before the transit


def test_limb_darkening_makes_the_middle_deeper():
    # The middle of the star is brighter than its edge, so covering it blocks more light.
    time = np.linspace(0.9, 1.1, 2001)
    assert model(time, TRUE).min() < 1 - 0.05**2


def test_the_earth_and_the_sun():
    assert star_density_from_orbit(215.03, 365.25) == pytest.approx(1)
    # Crossing the middle of the Sun: 13 hours, plus the time to cross its own width.
    earth = fit_of([0.0, 365.25, 0.0092, 215.03, 0.0, 0.36, 0.3])
    assert fit_duration_hours(earth) == pytest.approx(13.0 * 1.0092, rel=0.01)
    assert not earth.grazing


def test_grazing():
    assert fit_of([0.0, 3.0, 0.1, 9.0, 0.95, 0.36, 0.3]).grazing
    assert not fit_of([0.0, 3.0, 0.1, 9.0, 0.85, 0.36, 0.3]).grazing


def test_fit_recovers_a_fake_planet():
    lc = fake_lightcurve(depth=0, noise=0.0005)
    lc.flux = lc.flux * model(lc.time.value, TRUE)
    rough = Candidate(period=3.001, transit_time=1.01, duration=0.12, depth=0.002, snr=30)
    fit = fit_transit(lc, rough, star_density=star_density_from_orbit(9.0, 3.0))
    for name, true in zip(NAMES[:5], TRUE):
        assert fit.values[name] == pytest.approx(true, abs=4 * fit.errors[name]), name
    assert fit.errors["radius_ratio"] < 0.002
    assert fit.chi2 / fit.points == pytest.approx(1, abs=0.1)
