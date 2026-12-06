import lightkurve as lk
import numpy as np
import pytest

from exohunter.search import Candidate, find_planets, transit_mask
from exohunter.synthetic import box_model, fake_lightcurve


def two_planet_star():
    """Planets at 3.1 days (0.3% deep) and 5.3 days (0.2% deep), in white noise."""
    lc = fake_lightcurve(days=27, period=3.1, t0=1.0, depth=0.003, duration=0.1, noise=0.001)
    second = box_model(lc.time.value, period=5.3, t0=2.0, depth=0.002, duration=0.12)
    return lk.LightCurve(time=lc.time, flux=lc.flux * second, flux_err=lc.flux_err)


def test_transit_mask_covers_every_candidate():
    lc = fake_lightcurve(days=27, depth=0)
    candidates = [
        Candidate(period=3.1, transit_time=1.0, duration=0.1, depth=0.003, snr=50),
        Candidate(period=5.3, transit_time=2.0, duration=0.12, depth=0.002, snr=30),
    ]
    mask = transit_mask(lc, candidates)
    t = lc.time.value
    assert mask[np.argmin(np.abs(t - 4.1))]  # a transit of the first
    assert mask[np.argmin(np.abs(t - 7.3))]  # a transit of the second
    assert not mask[np.argmin(np.abs(t - 3.0))]  # between transits
    # 1.5 x the duration, every period: about 0.15/3.1 + 0.18/5.3 of the time.
    assert mask.mean() == pytest.approx(0.15 / 3.1 + 0.18 / 5.3, rel=0.05)


def test_find_planets_finds_both_and_stops():
    found, periodograms = find_planets(two_planet_star())
    assert [c.period for c in found] == pytest.approx([3.1, 5.3], abs=0.01)
    assert len(periodograms) == len(found) + 1  # the last search found nothing strong enough


def test_find_planets_on_a_star_without_planets():
    found, periodograms = find_planets(fake_lightcurve(days=27, depth=0))
    assert found == []
    assert len(periodograms) == 1
