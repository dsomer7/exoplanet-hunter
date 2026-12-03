"""Measuring transits directly in a light curve: when they happen and how deep they are."""

import lightkurve as lk
import numpy as np


def find_dips(
    lc: lk.LightCurve, threshold: float, max_gap: float = 0.1, min_points: int = 5
) -> np.ndarray:
    """The middle times of the dips in a normalised light curve.
    
    A dip is a group of at least 'min_points' measurements below 1- threshold, with no
    more than 'max_gap' days between one and the next.
    """
    low = lc.time.value[lc.flux.value < 1 - threshold]
    if low.size == 0:
        return np.array([])
    groups = np.split(low, np.where(np.diff(low) > max_gap)[0] + 1)
    return np.array([(g[0] + g[-1]) / 2 for g in groups if g.size >= min_points])


def fit_ephemeris(
    transit_times: np.ndarray, rough_period: float | None = None
) -> tuple[float, float]:
    """Fit transit_time = t0 + n * period to the measured times. Returns (period, t0).

    The epoch number n of each transit comes from `rough_period`: by default, the shortest
    gap between two transits, so missing transits (in a gap in the data) don't matter.
    Across a long gap, pass a more precise period, or the transits may be miscounted.
    """
    if rough_period is None:
        rough_period = np.min(np.diff(transit_times))
    epochs = np.round((transit_times - transit_times[0]) / rough_period)
    period, t0 = np.polyfit(epochs, transit_times, 1)
    return float(period), float(t0)


def transit_depth(lc: lk.LightCurve, transit_time: float, duration: float) -> float:
    """The fraction of the star's light blocked in the transit at 'transit_time'.
    
    Compares the middle half of the transit, where the bottom is flat, with the light
    just before and after it.
    """
    dt = np.abs(lc.time.value - transit_time)
    flux = lc.flux.value
    inside = dt < duration / 4
    around = (dt > duration) & (dt < 2 * duration)
    return float(1 - np.median(flux[inside]) / np.median(flux[around]))


def timing_residuals(transit_times: np.ndarray, period: float, t0: float) -> np.ndarray:
    """Observed minus calculated: how many minutes each transit came early (-) or late (+)
    compared with a strictly periodic orbit."""
    epochs = np.round((transit_times - t0) / period)
    return (transit_times - (t0 + epochs * period)) * 24 * 60


def predicted_transits(lc: lk.LightCurve, period: float, transit_time: float) -> np.ndarray:
    """Middle times of a known planet's transits that fall where the light curve has data"""
    time = lc.time.value
    first = np.ceil((time[0] - transit_time) / period)
    last = np.floor((time[-1] - transit_time) / period)
    times = transit_time + np.arange(first, last + 1) * period
    has_data = np.array([np.min(np.abs(time - t)) < 0.01 for t in times], dtype=bool)
    return times[has_data]
