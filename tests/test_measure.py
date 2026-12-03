import numpy as np
import pytest

from exohunter.measure import (
    find_dips, 
    fit_ephemeris,
    predicted_transits, 
    timing_residuals, 
    transit_depth,
)
from exohunter.synthetic import fake_lightcurve


def test_find_dips_finds_every_transit():
    lc = fake_lightcurve(days=27, period=3.0, t0=1.0)
    dips = find_dips(lc, threshold=0.005)
    expected = 1.0 + 3.0 * np.arange(9)  # 1, 4, 7, ..., 25
    assert dips == pytest.approx(expected, abs=0.005)


def test_find_dips_ignores_single_low_points():
    lc = fake_lightcurve(depth=0)  # no planet
    lc.flux[1000] = 0.9  # one bad measurement
    assert len(find_dips(lc, threshold=0.005)) == 0


def test_fit_ephemeris_recovers_period_and_t0():
    times = 1.0 + 3.0 * np.arange(9)
    period, t0 = fit_ephemeris(times)
    assert period == pytest.approx(3.0)
    assert t0 == pytest.approx(1.0)


def test_fit_ephemeris_copes_with_missing_transits():
    times = 1.0 + 3.0 * np.array([0, 1, 2, 5, 6, 8])  # 3, 4 and 7 fell in data gaps
    period, t0 = fit_ephemeris(times)
    assert period == pytest.approx(3.0)
    assert t0 == pytest.approx(1.0)
    

def test_fit_ephemeris_across_a_long_gap_needs_a_good_rough_period():
    rng = np.random.default_rng(1)
    # Two sectors, 560 orbits apart, with timing errors of 1.4 minutes.
    epochs = np.concatenate([np.arange(0, 20), np.arange(560, 580)])
    times = 1.0 + 1.27 * epochs + rng.normal(0, 0.001, epochs.size)
    period, _ = fit_ephemeris(times, rough_period=1.2700)
    assert period == pytest.approx(1.27, abs=1e-5)
    # 0.0015 days too short: over 560 orbits that's 0.84 days, more than half an orbit.
    wrong, _ = fit_ephemeris(times, rough_period=1.2685)
    assert wrong != pytest.approx(1.27, abs=1e-5)


def test_timing_residuals_in_minutes():
    times = 1.0 + 3.0 * np.arange(5)
    times[2] += 0.01  # one transit 0.01 days = 14.4 minutes late
    residuals = timing_residuals(times, period=3.0, t0=1.0)
    assert residuals == pytest.approx([0, 0, 14.4, 0, 0])


def test_transit_depth_of_a_box():
    lc = fake_lightcurve(depth=0.01, duration=0.1, noise=0.0005)
    assert transit_depth(lc, transit_time=7.0, duration=0.1) == pytest.approx(0.01, abs=0.0005)
    

def test_predicted_transits_skips_gaps_in_the_data():
    lc = fake_lightcurve(days=27, period=3.0, t0=1.0)
    t = lc.time.value
    lc = lc[(t < 9.5) | (t > 14.5)]  # a gap hiding the transits at days 10 and 13
    transits = predicted_transits(lc, period=3.0, transit_time=1.0)
    assert transits == pytest.approx([1, 4, 7, 16, 19, 22, 25])