from pathlib import Path

import lightkurve as lk
import numpy as np
import pytest

from exohunter.data import KEPLER, cache_path
from exohunter.fit import fit_transit, model, star_density_from_orbit
from exohunter.search import Candidate

# A planet like Kepler-10 b: transit_time, period, k, a/R, b, q1, q2.
TRUE = [0.3, 0.8375, 0.0125, 3.5, 0.3, 0.36, 0.3]
LONG_CADENCE = 29.4 / 1440  # Kepler's long cadence, in days


def test_cache_names_for_both_missions():
    assert cache_path("Kepler-10", 3, Path("data"), KEPLER) == Path("data/kepler-10_q03.fits")
    assert cache_path("Kepler-10", 3, Path("data")) == Path("data/kepler-10_s03.fits")


def test_long_exposures_smear_the_transit():
    time = np.linspace(0.2, 0.4, 2001)
    sharp = model(time, TRUE)
    smeared = model(time, TRUE, exposure=LONG_CADENCE)
    assert smeared.min() > sharp.min()  # shallower in the middle
    # ... but no light is created or destroyed: the total missing light is the same.
    assert np.sum(1 - smeared) == pytest.approx(np.sum(1 - sharp), rel=0.01)


def kepler_like_lightcurve(seed: int = 0) -> lk.LightCurve:
    """90 days of 30-minute exposures of a Kepler-10 b-like planet, with 50 ppm of noise."""
    rng = np.random.default_rng(seed)
    time = np.arange(0, 90, LONG_CADENCE)
    flux = model(time, TRUE, exposure=LONG_CADENCE) + rng.normal(0, 50e-6, time.size)
    return lk.LightCurve(time=time, flux=flux, flux_err=np.full(time.size, 50e-6))


def test_the_fit_needs_the_exposures():
    lc = kepler_like_lightcurve()
    rough = Candidate(period=0.8375, transit_time=0.3, duration=1.5 / 24, depth=0.00015, snr=50)
    density = star_density_from_orbit(3.5, 0.8375)
    right = fit_transit(lc, rough, star_density=density)  # exposures found from the cadence
    wrong = fit_transit(lc, rough, star_density=density, exposure=0.0)
    assert right.exposure == pytest.approx(LONG_CADENCE)
    k = right.values["radius_ratio"]
    assert k == pytest.approx(0.0125, abs=3 * right.errors["radius_ratio"])
    assert wrong.values["radius_ratio"] < k  # a smeared transit, fitted as sharp, looks smaller
