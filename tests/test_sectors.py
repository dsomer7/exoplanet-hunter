import lightkurve as lk
import numpy as np
import pytest

from exohunter.clean import noise
from exohunter.synthetic import fake_lightcurve


def fake_sector(start: float, level: float, noise_level: float = 0.001) -> lk.LightCurve:
    """A planet-free fake sector starting at day `start`, at `level` electrons per second."""
    lc = fake_lightcurve(days=27, depth=0, noise=noise_level)
    return lk.LightCurve(
        time=lc.time.value + start, flux=lc.flux.value * level, flux_err=lc.flux_err.value * level
    )


def test_stitch_normalises_each_sector_on_its_own():
    # The same star can land on a different camera, at a different brightness, each sector.
    stitched = lk.LightCurveCollection([fake_sector(0, 1000), fake_sector(30, 5000)]).stitch()
    first, second = stitched.flux.value[:1000], stitched.flux.value[-1000:]
    assert np.median(first) == pytest.approx(1, abs=1e-3)
    assert np.median(second) == pytest.approx(1, abs=1e-3)


def test_stitch_keeps_every_measurement_in_time_order():
    sectors = [fake_sector(0, 1000), fake_sector(30, 5000)]
    stitched = lk.LightCurveCollection(sectors).stitch()
    assert len(stitched) == len(sectors[0]) + len(sectors[1])
    assert np.all(np.diff(stitched.time.value) > 0)


def test_noise_measures_the_scatter_of_one_measurement():
    assert noise(fake_sector(0, 1000, noise_level=0.002)) == pytest.approx(0.002, rel=0.05)


def test_noise_ignores_the_stars_slow_changes():
    lc = fake_sector(0, 1000, noise_level=0.001)
    spotted = lk.LightCurve(time=lc.time, flux=lc.flux * (1 + 0.02 * np.sin(lc.time.value)))
    assert noise(spotted) == pytest.approx(0.001, rel=0.05)
