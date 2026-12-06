"""Fake light curves and fake planets, put there by us, for testing."""

import lightkurve as lk
import numpy as np

CADENCE = 2 / 60 / 24  # TESS's 2 minutes, in days


def box_model(
    time: np.ndarray, period: float, t0: float, depth: float, duration: float
) -> np.ndarray:
    """The brightness a box-shaped transit gives: 1, or 1 - depth during each transit."""
    # Time since the nearest transit, from -period/2 to +period/2.
    since_transit = (time - t0 + period / 2) % period - period / 2
    return np.where(np.abs(since_transit) < duration / 2, 1 - depth, 1.0)


def fake_lightcurve(
    days: float = 27.0,
    period: float = 3.0,
    t0: float = 1.0,
    depth: float = 0.01,
    duration: float = 0.1,
    noise: float = 0.001,
    seed: int = 0,
) -> lk.LightCurve:
    """A flat star measured every 2 minutes, with box-shaped transits and random noise."""
    rng = np.random.default_rng(seed)
    time = np.arange(0, days, CADENCE)
    flux = box_model(time, period, t0, depth, duration) + rng.normal(0, noise, time.size)
    return lk.LightCurve(time=time, flux=flux, flux_err=np.full(time.size, noise))


def inject_transits(
    lc: lk.LightCurve, period: float, t0: float, depth: float, duration: float
) -> lk.LightCurve:
    """A copy of a real light curve with a fake planet's transits multiplied in."""
    injected = lc.copy()
    injected.flux = lc.flux * box_model(lc.time.value, period, t0, depth, duration)
    return injected
