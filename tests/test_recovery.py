import numpy as np
import pytest

from exohunter.recovery import expected_snr, injection_recovery, is_recovered, sun_like_duration
from exohunter.search import Candidate
from exohunter.synthetic import box_model, fake_lightcurve, inject_transits


def test_box_model_is_one_outside_transits_and_lower_inside():
    time = np.linspace(0, 10, 10_000)
    model = box_model(time, period=3.0, t0=1.0, depth=0.01, duration=0.1)
    assert set(np.unique(model)) == {0.99, 1.0}
    assert model[np.argmin(np.abs(time - 4.0))] == 0.99  # the middle of the second transit


def test_box_model_spends_duration_over_period_in_transit():
    time = np.linspace(0, 300, 300_000)
    model = box_model(time, period=3.0, t0=1.0, depth=0.01, duration=0.1)
    assert np.mean(model < 1) == pytest.approx(0.1 / 3.0, rel=0.01)


def test_inject_transits_multiplies_the_dip_in():
    lc = fake_lightcurve(depth=0, noise=0.001)
    injected = inject_transits(lc, period=3.0, t0=1.0, depth=0.002, duration=0.1)
    ratio = injected.flux.value / lc.flux.value
    assert ratio.min() == pytest.approx(0.998)
    assert ratio.max() == pytest.approx(1.0)


def test_inject_transits_leaves_the_original_alone():
    lc = fake_lightcurve(depth=0, noise=0.001)
    before = lc.flux.value.copy()
    inject_transits(lc, period=3.0, t0=1.0, depth=0.002, duration=0.1)
    assert np.array_equal(lc.flux.value, before)


def test_sun_like_duration_of_a_one_year_orbit_is_13_hours():
    assert sun_like_duration(365.25) * 24 == pytest.approx(13)
    assert sun_like_duration(365.25 / 8) == pytest.approx(sun_like_duration(365.25) / 2)


def test_expected_snr():
    # 10000 points, 4% of them in transit: 400 points, and sqrt(400) = 20.
    assert expected_snr(depth=0.001, noise=0.001, n_points=10_000, period=2.0, duration=0.08) == (
        pytest.approx(20)
    )


def candidate(period=3.0, transit_time=1.0, snr=20.0):
    return Candidate(period=period, transit_time=transit_time, duration=0.1, depth=0.001, snr=snr)


def test_is_recovered_accepts_the_injected_planet():
    assert is_recovered(candidate(), period=3.0, t0=1.0, duration=0.1)
    # A transit three orbits later is the same planet.
    assert is_recovered(candidate(transit_time=10.0), period=3.0, t0=1.0, duration=0.1)


def test_is_recovered_rejects_impostors():
    planet = {"period": 3.0, "t0": 1.0, "duration": 0.1}
    assert not is_recovered(candidate(snr=5.0), **planet)  # too weak
    assert not is_recovered(candidate(period=6.0), **planet)  # the 2P alias
    assert not is_recovered(candidate(transit_time=2.5), **planet)  # transits at the wrong time


def test_injection_recovery_finds_big_planets_and_misses_tiny_ones():
    lc = fake_lightcurve(depth=0, noise=0.001)
    fractions = injection_recovery(lc, [3.0], [1, 10], star_radius=1.0, trials=2)
    assert fractions.tolist() == [[0.0], [1.0]]
