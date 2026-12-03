"""Preparing a light curve for analysis."""

import lightkurve as lk
import numpy as np


def clean(lc: lk.LightCurve, sigma_upper: float = 4.0) -> lk.LightCurve:
    """Drop missing measurements, normalise the flux to 1 and remove upward outliers.
    
    Only *upward* outliers (flares, cosmic rays) are removed: a transit is a run of
    downward "outliers", and those are exactly what we are looking for.
    """
    return (
        lc.remove_nans()
        .normalize()
        .remove_outliers(sigma_lower=float("inf"), sigma_upper=sigma_upper)
    )
    

def flatten(
    lc: lk.LightCurve, window_days: float, mask: np.ndarray | None = None
    ) -> tuple[lk.LightCurve, lk.LightCurve]:
    """Remove the star's own slow brightness changes. Returns (flattened, trend).
    
    The trend is a Savitzky-Golay filter 'window_days' wide; the light curve is divided by it.
    Measurements where 'mask' is True (known transits) are ignored when fitting the trend.
    """
    cadence = np.median(np.diff(lc.time.value))
    window_length = int(window_days / cadence) // 2 * 2 + 1     # must be an odd number
    return lc.flatten(window_length=window_length, mask=mask, return_trend=True)


def noise(lc: lk.LightCurve, window_days: float = 1.0) -> float:
    """The scatter of a single measurement, after flattening and cleaning."""
    flat, _ = flatten(lc.remove_nans().normalize(), window_days)
    return float(np.std(clean(flat).flux.value))