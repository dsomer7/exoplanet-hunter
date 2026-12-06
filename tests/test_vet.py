import lightkurve as lk
import numpy as np
import pytest

from exohunter.search import Candidate, bls_search, max_duration
from exohunter.synthetic import fake_lightcurve
from exohunter.vet import problems, red_noise_snr, transits_with_data

SUN = {"star_radius": 1.0, "star_logg": 4.438}


def planet(**changes):
    """The candidate matching fake_lightcurve's default planet, with any field changed."""
    fields = {"period": 3.0, "transit_time": 1.0, "duration": 0.1, "depth": 0.01, "snr": 50.0}
    return Candidate(**(fields | changes))


def test_max_duration_for_the_earth_is_13_hours():
    assert max_duration(365.25, **SUN) * 24 == pytest.approx(13)


def test_max_duration_is_shorter_for_denser_stars():
    # 8 times the Sun's density (twice the gravity, a quarter of the radius): half the duration.
    dense = max_duration(10, star_radius=0.25, star_logg=4.438 + np.log10(2))
    assert dense == pytest.approx(max_duration(10, **SUN) / 2)


def test_bls_search_refuses_impossibly_long_boxes():
    # A wave, not a transit: without the limit, BLS fits it with long boxes at short periods.
    lc = fake_lightcurve(depth=0, noise=0.001)
    wave = lk.LightCurve(time=lc.time, flux=lc.flux * (1 + 0.001 * np.sin(lc.time.value * 12)),
                         flux_err=lc.flux_err)
    free, _ = bls_search(wave)
    limited, _ = bls_search(wave, **SUN)
    assert free.duration > 1.5 * max_duration(free.period, **SUN)
    assert limited.duration <= 1.5 * max_duration(limited.period, **SUN)


def test_transits_with_data_counts_partial_transits():
    lc = fake_lightcurve(days=27, period=3.0, t0=1.0)
    t = lc.time.value
    assert transits_with_data(lc, planet()) == 9
    cut = lc[(t < 6.98) | (t > 13.5)]  # loses the transits at 10 and 13, and half of the one at 7
    assert transits_with_data(cut, planet()) == 7


def test_red_noise_snr_in_white_noise():
    # 9 transits, each 0.1 days long: the scatter of 0.1-day averages of 0.001 noise is
    # 0.001 / sqrt(72), so the SNR should be 0.01 / (0.001 / sqrt(72)) * sqrt(9) = 255.
    # Averages next to the removed transits hold fewer points and scatter more: a bit less.
    snr = red_noise_snr(fake_lightcurve(), planet())
    assert snr == pytest.approx(255, rel=0.2)


def test_a_real_planet_has_no_problems():
    assert problems(fake_lightcurve(), planet()) == []


def test_problems_catches_each_kind_of_impostor():
    lc = fake_lightcurve()
    assert "below" in problems(fake_lightcurve(depth=0.0002), planet(depth=0.0002))[0]
    assert "transits with data" in problems(lc[:2000], planet())[0]  # only the first 2.8 days
    assert "half" in problems(lc, planet(period=6.0))[0]  # the 2P alias
