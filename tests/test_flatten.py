import lightkurve as lk
import numpy as np
import pytest

from exohunter.clean import flatten
from exohunter.measure import transit_depth
from exohunter.synthetic import fake_lightcurve


def spotted_star():
    """A fake spotted star: brightness swinging by +-2% every 3 days,
    with 0.5%-deep, 2.4-hour transits every 5 days, the first at day 2."""
    lc = fake_lightcurve(days=27, period=5.0, t0=2.0, depth=0.005, duration=0.1, noise=0.001)
    spots = 1 + 0.02 * np.sin(2 * np.pi * lc.time.value / 3.0)
    return lk.LightCurve(time=lc.time, flux=lc.flux * spots)


TRANSITS = [2.0, 7.0, 12.0, 17.0, 22.0]


def transit_mask(lc):
    return lc.create_transit_mask(period=5.0, transit_time=2.0, duration=0.15)


def mean_depth(lc):
    return np.mean([transit_depth(lc, t, duration=0.1) for t in TRANSITS])


def test_flatten_removes_the_spots():
    lc = spotted_star()
    flat, _ = flatten(lc, window_days=0.5, mask=transit_mask(lc))
    out_of_transit = flat.flux.value[~transit_mask(flat)]
    assert np.std(out_of_transit) == pytest.approx(0.001, rel=0.05)  # just the noise is left


def test_flatten_keeps_the_transit_depth():
    lc = spotted_star()
    flat, _ = flatten(lc, window_days=0.5, mask=transit_mask(lc))
    assert mean_depth(flat) == pytest.approx(0.005, abs=0.0003)


def test_too_short_a_window_eats_the_transit():
    lc = spotted_star()
    flat, _ = flatten(lc, window_days=0.1)  # as long as the transit itself
    assert mean_depth(flat) < 0.0025


def test_flatten_returns_the_trend():
    lc = spotted_star()
    flat, trend = flatten(lc, window_days=0.5, mask=transit_mask(lc))
    assert flat.flux.value * trend.flux.value == pytest.approx(lc.flux.value)
