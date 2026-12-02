"""Preparing a light curve for analysis."""

import lightkurve as lk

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