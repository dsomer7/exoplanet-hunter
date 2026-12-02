"""Fake light curves with planets we put there ourselves, for testing."""

import lightkurve as lk
import numpy as np

CADENCE = 2 / 60 / 24   # TESS's 2 minutes, in days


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
    flux = 1 + rng.normal(0, noise, time.size)
    
    # Time since the nearest transit, from -period/2 to +period/2
    since_transit = (time - t0 + period / 2) % period - period / 2
    flux[np.abs(since_transit) < duration / 2] -= depth
    
    return lk.LightCurve(time=time, flux=flux, flux_err=np.full(time.size, noise))