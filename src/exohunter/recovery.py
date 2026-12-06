"""Injection and recovery: how good is the search at finding planets we put there ourselves?"""

import astropy.units as u
import lightkurve as lk
import numpy as np

from exohunter.clean import clean, flatten
from exohunter.search import Candidate, bls_search
from exohunter.synthetic import inject_transits

MIN_SNR = 7.0
EARTH_IN_SUN_RADII = float((1 * u.R_earth).to(u.R_sun).value)


def sun_like_duration(period: float) -> float:
    """Transit duration in days for a planet crossing the middle of a star like the Sun.
    (13 hours for a one-year orbit, scaling as the cube root of the period.)"""
    return 13 / 24 * (period / 365.25) ** (1 / 3)


def is_recovered(candidate: Candidate, period: float, t0: float, duration: float) -> bool:
    """Is the candidate the planet we injected: significant, same period, same transit times?"""
    if candidate.snr < MIN_SNR:
        return False
    if abs(candidate.period - period) / period > 0.01:
        return False
    off_by = (candidate.transit_time - t0 + period / 2) % period - period / 2
    return abs(off_by) < duration / 2


def injection_recovery(
    lc: lk.LightCurve,
    periods: list[float],
    radii_earth: list[float],
    star_radius: float,
    window_days: float = 0.5,
    trials: int = 3,
    seed: int = 0,
) -> np.ndarray:
    """The fraction of fake planets recovered, for every radius (rows) and period (columns).

    `lc` must be normalised, without NaNs, and around a star with no known planets. Each
    injected light curve is flattened with a `window_days` window, then searched blind.
    """
    rng = np.random.default_rng(seed)
    fractions = np.zeros((len(radii_earth), len(periods)))
    for i, radius in enumerate(radii_earth):
        depth = (radius * EARTH_IN_SUN_RADII / star_radius) ** 2
        for j, period in enumerate(periods):
            duration = sun_like_duration(period)
            found = 0
            for _ in range(trials):
                t0 = lc.time.value[0] + rng.uniform(0, period)
                injected = inject_transits(lc, period, t0, depth, duration)
                candidate, _ = bls_search(clean(flatten(injected, window_days=window_days)[0]))
                found += is_recovered(candidate, period, t0, duration)
            fractions[i, j] = found / trials
        print(f"  {radius} Earth radii: {fractions[i]}")
    return fractions


def expected_snr(
    depth: float, noise: float, n_points: int, period: float, duration: float
) -> float:
    """Roughly what SNR a planet should have: its depth over the noise, times the square root
    of the number of measurements in transit (a fraction duration/period of them all)."""
    return depth / noise * np.sqrt(n_points * duration / period)
