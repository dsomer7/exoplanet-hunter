import numpy as np
import pytest

from exohunter.search import bls_search, period_grid
from exohunter.synthetic import fake_lightcurve


def test_period_grid_covers_the_range():
    periods = period_grid(baseline=27, min_period=0.5, max_period=13.5, min_duration=1 / 24)
    assert periods[0] == pytest.approx(0.5)
    assert periods[-1] >= 13.5


def test_period_grid_steps_are_a_fixed_fraction():
    periods = period_grid(baseline=27, min_period=0.5, max_period=13.5, min_duration=1 / 24)
    ratios = periods[1:] / periods[:-1]
    assert ratios == pytest.approx(1 + (1 / 24) / (3 * 27))


def test_bls_finds_a_fake_planet():
    lc = fake_lightcurve(days=27, period=3.7, t0=1.2, depth=0.002, duration=0.1, noise=0.001)
    candidate, _ = bls_search(lc)
    assert candidate.period == pytest.approx(3.7, abs=0.005)
    off_by = (candidate.transit_time - 1.2 + 3.7 / 2) % 3.7 - 3.7 / 2  # from the nearest transit
    assert off_by == pytest.approx(0, abs=0.02)
    assert candidate.depth == pytest.approx(0.002, abs=0.0003)
    assert candidate.snr > 20


def test_bls_longest_period_leaves_room_for_two_transits():
    lc = fake_lightcurve(days=27, period=3.7, t0=1.2)
    _, pg = bls_search(lc)
    baseline = lc.time.value[-1] - lc.time.value[0]
    assert pg.period.value.max() == pytest.approx(baseline / 2, rel=0.01)
    assert np.all(np.diff(pg.period.value) > 0)
