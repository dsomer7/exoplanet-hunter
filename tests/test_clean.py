import lightkurve as lk
import numpy as np
import pytest

from exohunter.clean import clean


def make_lightcurve():
    """A fake star: flat at 1000 e-/s with a little noise, one missing value,
    one flare (spike up) and one transit (dip down, 20 measurements long)."""
    rng = np.random.default_rng(42)
    time = np.arange(1000) * (2 / 60 / 24)  # 2-minute cadence, in days
    flux = 1000 + rng.normal(0, 1, time.size)
    flux[100] = np.nan
    flux[300] = 1050  # flare
    flux[600:620] = 990  # transit, 1% deep
    return lk.LightCurve(time=time, flux=flux)


def test_clean_removes_missing_values():
    cleaned = clean(make_lightcurve())
    assert not np.isnan(cleaned.flux.value).any()


def test_clean_normalises_to_one():
    cleaned = clean(make_lightcurve())
    assert np.median(cleaned.flux.value) == pytest.approx(1.0, abs=1e-3)


def test_clean_removes_the_flare():
    cleaned = clean(make_lightcurve())
    assert cleaned.flux.value.max() < 1.01


def test_clean_keeps_the_transit():
    cleaned = clean(make_lightcurve())
    in_transit = cleaned.flux.value < 0.995
    assert in_transit.sum() == 20
