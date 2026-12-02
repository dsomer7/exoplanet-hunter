"""Searching a light curve for periodic transits, with Box Least Squares (BLS)."""

from dataclasses import dataclass

import lightkurve as lk
import numpy as np
from  lightkurve.periodogram import BoxLeastSquaresPeriodogram

# Transit durations to try, in days: from 1 to 8 hours
DURATIONS = np.array([1, 1.5, 2, 3, 4, 6, 8]) / 24


@dataclass(frozen=True)
class Candidate:
    """A possible planet: the best box-shaped transit a search found."""
    
    period: float       # days
    transit_time: float # the middle of one transit, BTJD
    duration: float     # days
    depth: float        # fraction of the star's light
    snr: float          # depth divided by its uncertainty
    

def period_grid(
    baseline: float, min_period: float, max_period: float, min_duration: float, oversample: int = 3
) -> np.ndarray:
    """Trial periods from 'min_period' to 'max_period', each a fixed fraction longer than the last.
    
    The step is chosen so that, over 'baseline' days, a period error of one step moves the last transit
    by at most 1/'oversample' of the shortest transit duration.
    """
    ratio = 1 + min_duration / (oversample * baseline)
    n = int(np.ceil(np.log(max_period / min_period) / np.log(ratio)))
    return min_period * ratio ** np.arange(n + 1)


def bls_search(
    lc: lk.LightCurve,
    min_period: float = 0.5,
    max_period: float | None = None,
    durations: np.ndarray = DURATIONS,
) -> tuple[Candidate, BoxLeastSquaresPeriodogram]:
    """Search a flattened light curve for periodic transits. Returns the best candidate
    and the periodogram. By default the longest period tried leaves room for two transits."""
    time = lc.time.value
    baseline = time[-1] - time[0]
    if max_period is None:
        max_period = baseline / 2
    periods = period_grid(baseline, min_period, max_period, durations.min())

    pg = lc.to_periodogram(method="bls", period=periods, duration=durations)
    best = np.argmax(pg.power)
    candidate = Candidate(
        period=float(pg.period[best].value),
        transit_time=float(pg.transit_time[best].value),
        duration=float(pg.duration[best].value),
        depth=float(pg.depth[best].value),
        snr=float(pg.snr[best].value),
    )
    return candidate, pg

