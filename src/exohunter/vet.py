"""Vetting: is a candidate a plausible planet, or noise that happens to look like one?"""

import lightkurve as lk
import numpy as np

from exohunter.measure import transit_depth
from exohunter.search import Candidate, max_duration, transit_mask

MIN_SNR = 7.1               # the threshold NASA's TESS pipeline uses
SIGNIFICANT = 3.0           # how many uncertainties a difference must be to count
MAX_RADIUS_EARTH = 22.4     # twice Jupiter's radius: nothing bigger is a planet
EARTH_RADII_PER_SUN = 109.1
TESS_WAVELENGTH = 0.8       # micrometres, the middle of TESS's band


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


def transit_depths(flat: lk.LightCurve, candidate: Candidate, shift: float = 0.0) -> dict[int, float]:
    """The depth of every transit with enough data, by epoch number: the mean light missing in the
    middle half of the transit. 'shift' moves every window (by half a period, for the secondary eclipse).
    A transit counts if at least half its middle half was measured."""
    time, flux = flat.time.value, flat.flux.value
    middle = candidate.transit_time + shift
    epochs = np.round((time - middle) / candidate.period)
    since = time - (middle + epochs * candidate.period)
    inside = np.abs(since) < candidate.duration / 4
    cadence = np.median(np.diff(time))
    enough = 0.5 * (candidate.duration / 2) / cadence
    
    depths = {}
    for epoch in np.unique(epochs[inside]):
        this = inside & (epochs == epoch)
        if this.sum() >= enough:
            depths[int(epoch)] = float(1 - np.mean(flux[this]))
    return depths


def snr_without_deepest(flat: lk.LightCurve, candidate: Candidate) -> float:
    """The red-noise SNR from every transit but the deepest. A planet's signal comes from all
    its transits; one big dip and some ordinary data around the other "transits" doesn't.
    0 when fewer than two transits have enough data."""
    depths = sorted(transit_depths(flat, candidate).values())
    if len(depths) < 2:
        return 0.0
    rest = depths[:-1]
    outside = flat[~transit_mask(flat, [candidate])]
    scatter = np.std(outside.bin(time_bin_size=candidate.duration).remove_nans().flux.value)
    return float(np.mean(rest) / scatter * np.sqrt(len(rest)))


def depth_noise(flat: lk.LightCurve, candidate: Candidate) -> float:
    """The uncertainty of one transit's depth: the scatter of averages over half
    a transit (as long as the window 'transit_depth' averages), outside the transits.
    Red noise included."""
    outside = flat[~transit_mask(flat, [candidate])]
    averages = outside.bin(time_bin_size=candidate.duration / 2).remove_nans()
    return float(np.std(averages.flux.value))


def odd_even(flat: lk.LightCurve, candidate: Candidate) -> tuple[float, float, float]:
    """The mean depths of the odd and even transits, and how many uncertainties apart they are.
    The difference is NaN unless there is at least one odd and one even transit."""
    depths = transit_depths(flat, candidate)
    odd =[d for epoch, d in depths.items() if epoch % 2 == 1]
    even = [d for epoch, d in depths.items() if epoch % 2 == 0]
    if not odd or not even:
        return float("nan"), float("nan"), float("nan")
    error = depth_noise(flat, candidate) * np.sqrt(1 / len(odd) + 1 / len(even))
    return float(np.mean(odd)), float(np.mean(even)), float(abs(np.mean(odd) - np.mean(even)) / error)


def secondary_eclipse(flat: lk.LightCurve, candidate: Candidate) -> tuple[float, float]:
    """The mean depth half an orbit after the transits, and its uncertainty."""
    depths = list(transit_depths(flat, candidate, shift=candidate.period / 2).values())
    if not depths:
        return float("nan"), float("nan")
    return float(np.mean(depths)), float(depth_noise(flat, candidate) / np.sqrt(len(depths)))


def planck_ratio(cool: float, hot: float) -> float:
    """How bright a surface at temperature 'cool' is compared with one at 'hot' (kelvin),
    per unit area, at TESS's wavelength."""
    x = 14388 / TESS_WAVELENGTH # hc / (wavelength k), in kelvin
    return float((np.exp(x / hot) - 1) / (np.exp(x / cool) - 1))


def max_secondary(depth: float, period: float, star_radius: float, star_logg: float, star_teff: float) -> float:
    """The deepest secondary eclipse a planet could make: it reflects all the light it gets and its
    day side is as hot as it can be. Both scale with the transit depth (the planet's area over the star's)."""
    a_over_r = period / (np.pi * max_duration(period, star_radius, star_logg))
    reflected = 1 / a_over_r**2
    hottest = star_teff * np.sqrt(1 / a_over_r) * (2 / 3) ** (1 / 4)
    return float(depth * (reflected + planck_ratio(hottest, star_teff)))    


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
    else:
        # The other transits needn't be a detection on their own, but they must show a dip.
        rest = snr_without_deepest(flat, candidate)
        if rest < SIGNIFICANT:
            found.append(f"without its deepest transit, red-noise SNR is {rest:.1f}: "
                         "one event, not a series")

    # Only possible when the transits are short compared with the time between them.
    if candidate.duration < candidate.period / 4:
        at_transit = flat.fold(period=candidate.period, epoch_time=candidate.transit_time)
        half_on = candidate.transit_time + candidate.period / 2
        halfway = flat.fold(period=candidate.period, epoch_time=half_on)
        depth = transit_depth(at_transit, 0.0, candidate.duration)
        if transit_depth(halfway, 0.0, candidate.duration) > depth / 4:
            found.append("it dips halfway between the transits too: the period is probably half")

    odd, even, apart = odd_even(flat, candidate)
    if apart > SIGNIFICANT:
        found.append(f"odd and even transits differ ({odd * 1e6:.0f} vs {even * 1e6:.0f} ppm, "
                     f"{apart:.1f} sigma): two stars, at twice the period")

    radius, logg, teff = (flat.meta.get(key) for key in ("RADIUS", "LOGG", "TEFF"))
    if radius is None or logg is None or teff is None:
        return found  # a fake light curve: nothing known about the star

    depth = np.mean(list(transit_depths(flat, candidate).values()) or [candidate.depth])
    size = np.sqrt(depth) * radius * EARTH_RADII_PER_SUN
    if size > MAX_RADIUS_EARTH:
        found.append(f"{size:.1f} Earth radii is too big for a planet")

    secondary, error = secondary_eclipse(flat, candidate)
    limit = max_secondary(depth, candidate.period, radius, logg, teff)
    if secondary - limit > SIGNIFICANT * error:
        found.append(f"secondary eclipse of {secondary * 1e6:.0f} +- {error * 1e6:.0f} ppm, "
                     f"more than a planet could give ({limit * 1e6:.0f} ppm)")

    return found