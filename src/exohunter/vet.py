"""Vetting: is a candidate a plausible planet, or noise that happens to look like one?"""

import lightkurve as lk
import numpy as np

from exohunter.measure import transit_depth
from exohunter.search import Candidate, transit_mask

MIN_SNR = 7.1  # the threshold NASA's TESS pipeline uses


def transits_with_data(lc: lk.LightCurve, candidate: Candidate) -> int:
    """How many of the candidate's transits have at least one measurement during the transit."""
    time = lc.time.value
    epochs = np.round((time - candidate.transit_time) / candidate.period)
    middles = candidate.transit_time + epochs * candidate.period
    in_transit = np.abs(time - middles) < candidate.duration / 2
    return len(np.unique(epochs[in_transit]))


def red_noise_snr(flat: lk.LightCurve, candidate: Candidate) -> float:
    """The depth over the scatter of averages one transit long, times the square root of the
    number of transits. Unlike BLS's SNR, it counts noise that doesn't average away."""
    outside = flat[~transit_mask(flat, [candidate])]
    averages = outside.bin(time_bin_size=candidate.duration).remove_nans()
    scatter = np.std(averages.flux.value)
    return float(candidate.depth / scatter * np.sqrt(transits_with_data(flat, candidate)))


def problems(flat: lk.LightCurve, candidate: Candidate) -> list[str]:
    """Reasons to doubt a candidate, found in the flattened light curve `flat` (with any other
    candidates' transits removed). An empty list means it passed every check."""
    found = []

    snr = red_noise_snr(flat, candidate)
    if snr < MIN_SNR:
        found.append(f"red-noise SNR {snr:.1f} is below {MIN_SNR}")

    n = transits_with_data(flat, candidate)
    if n < 2:
        found.append(f"fewer than two transits with data ({n})")

    # Only possible when the transits are short compared with the time between them.
    if candidate.duration < candidate.period / 4:
        at_transit = flat.fold(period=candidate.period, epoch_time=candidate.transit_time)
        half_on = candidate.transit_time + candidate.period / 2
        halfway = flat.fold(period=candidate.period, epoch_time=half_on)
        depth = transit_depth(at_transit, 0.0, candidate.duration)
        if transit_depth(halfway, 0.0, candidate.duration) > depth / 4:
            found.append("it dips halfway between the transits too: the period is probably half")

    return found