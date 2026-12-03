"""Searching a light curve for periodic transits, with Box Least Squares (BLS)."""

from dataclasses import dataclass

import logging
import lightkurve as lk
import numpy as np
from  lightkurve.periodogram import BoxLeastSquaresPeriodogram

from exohunter.clean import clean, flatten

# Transit durations to try, in days: from 1 to 8 hours
DURATIONS = np.array([1, 1.5, 2, 3, 4, 6, 8]) / 24
# The Sun's surface gravity, as log10 of cm/s²
SUN_LOGG = 4.438

log = logging.getLogger(__name__)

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


def star_density(star_radius: float, star_logg: float) -> float:
    """The star's density in Suns, from its radius (in Suns) and surface gravity:
    gravity is mass / radius², so density, mass / radius³, is gravity / radius."""
    return 10 ** (star_logg - SUN_LOGG) / star_radius


def max_duration(period, star_radius: float, star_logg: float):
    """The longest a transit can last, in days: a circular orbit, crossing the middle
    of the star.
    
    13 hours for a one-year orbit around the Sun, scaling as (period / star density)⁽1/3).
    The density, in Suns, comes from the star's surface gravity and radius.
    Works on a single period or an array of them.
    """
    density = star_density(star_radius, star_logg)
    return 13 / 24 * (np.asarray(period) / 365.25) ** (1 / 3) * density ** (-1 / 3)


def bls_search(
    lc: lk.LightCurve,
    min_period: float = 0.5,
    max_period: float | None = None,
    durations: np.ndarray = DURATIONS,
    star_radius: float | None = None,
    star_logg: float | None = None,
) -> tuple[Candidate, BoxLeastSquaresPeriodogram]:
    """Search a flattened light curve for periodic transits. Returns the best candidate
    and the periodogram. By default the longest period tried leaves room for two transits.

    Given the star's radius and surface gravity, boxes more than 1.5 times longer than any
    transit around that star could last are not allowed to win.
    """
    time = lc.time.value
    baseline = time[-1] - time[0]
    if max_period is None:
        max_period = baseline / 2
    periods = period_grid(baseline, min_period, max_period, durations.min())

    pg = lc.to_periodogram(method="bls", period=periods, duration=durations)
    power = pg.power.value
    if star_radius is not None and star_logg is not None:
        longest = 1.5 * max_duration(pg.period.value, star_radius, star_logg)
        power = np.where(pg.duration.value <= longest, power, 0)
    best = int(np.argmax(power))
    candidate = Candidate(
        period=float(pg.period[best].value),
        transit_time=float(pg.transit_time[best].value),
        duration=float(pg.duration[best].value),
        depth=float(pg.depth[best].value),
        snr=float(pg.snr[best].value),
    )
    return candidate, pg


def transit_mask(lc: lk.LightCurve, candidates: list[Candidate]) -> np.ndarray:
    """True for every measurement in a transit of any of the candidates (with a 50% margin)."""
    mask = np.zeros(len(lc), dtype=bool)
    for c in candidates:
        mask |= lc.create_transit_mask(
            period=c.period, transit_time=c.transit_time, duration=1.5 * c.duration
        )
    return mask


def find_planets(
    lc: lk.LightCurve, window_days: float = 1.0, min_snr: float = 7.0, max_planets: int = 5,
    min_period: float = 0.5, max_period: float | None = None,
) -> tuple[list[Candidate], list[BoxLeastSquaresPeriodogram]]:
    """Search, mask the strongest signal's transits, and search again, until the strongest signal
    left is weaker than 'min_snr'. 'lc' must be normalised and without NaNs.
    
    Returns the candidates found and the periodogram of every search, including the last one, which
    found nothing strong enough. Periods from 'min_period' to 'max_period' are tried (by default,
    up to half the time the light curve covers).
    """
    found: list[Candidate] = []
    periodograms: list[BoxLeastSquaresPeriodogram] = []
    options = {"min_period": min_period, "max_period": max_period,
               "star_radius": lc.meta.get("RADIUS"), "star_logg": lc.meta.get("LOGG")}
    while len(found) < max_planets:
        flat = clean(flatten(lc, window_days, mask=transit_mask(lc, found))[0])
        candidate, pg = bls_search(flat[~transit_mask(flat, found)], **options)
        periodograms.append(pg)
        n = len(periodograms)
        log.info("search %d: period %.4f d, SNR %.1f", n, candidate.period, candidate.snr)
        if candidate.snr < min_snr:
            break
        found.append(candidate)
    return found, periodograms