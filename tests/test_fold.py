import pytest

from exohunter.measure import transit_depth
from exohunter.synthetic import fake_lightcurve


def hidden_planet():
    """Transits 0.05% deep, half the noise on a single measurement: invisible by eye."""
    return fake_lightcurve(days=27, period=3.0, t0=1.0, depth=0.0005, duration=0.1, noise=0.001)


def test_folding_reveals_the_transit():
    folded = hidden_planet().fold(period=3.0, epoch_time=1.0)
    depth = transit_depth(folded, transit_time=0.0, duration=0.1)
    assert depth == pytest.approx(0.0005, abs=0.0002)


def test_folding_at_the_wrong_period_smears_it_out():
    folded = hidden_planet().fold(period=3.05, epoch_time=1.0)
    depth = transit_depth(folded, transit_time=0.0, duration=0.1)
    assert depth < 0.00025
