"""Checks for single events: most dips in a light curve are not transits."""

from dataclasses import dataclass

import lightkurve as lk
import numpy as np
from scipy.stats import poisson

from exohunter.events import (
    MAX_GAP,
    MIN_EVENT_SNR,
    MIN_POINTS,
    Event,
    masked_flatten,
    red_noise,
    refine_event,
    search_events,
)

DESATURATION = 32  # TESS's quality flag for a "desaturation event": the thrusters unload the wheels
SIGNIFICANT = 3.0  # differences must be this many uncertainties to count, as in lesson 11


def flagged_times(lc: lk.LightCurve, bits: int = DESATURATION) -> np.ndarray:
    """The times of the measurements carrying any of `bits` in their quality flags. The light
    curve must be read with quality_bitmask="none": the default drops these measurements."""
    if "quality" not in lc.columns:  # a light curve made by hand
        return np.array([])
    return lc.time.value[(np.asarray(lc.quality.value) & bits) != 0]


def mean_between(time: np.ndarray, values: np.ndarray, start: float, end: float) -> float | None:
    """The mean of the values from `start` to `end`, or None if there are too few."""
    inside = (time >= start) & (time < end)
    return float(np.mean(values[inside])) if inside.sum() >= MIN_POINTS else None


def edge_distance(time: np.ndarray, when: float) -> float:
    """How far `when` is from the start, the end, or either side of a gap, in days."""
    gaps = np.where(np.diff(time) > MAX_GAP)[0]
    edges = np.concatenate([[time[0], time[-1]], time[gaps], time[gaps + 1]])
    return float(np.min(np.abs(edges - when)))


def event_notes(event: Event, flagged: np.ndarray) -> list[str]:
    """Things worth knowing about `event` that aren't reasons to reject it. `flagged` is the
    times of desaturations."""
    notes = []
    # A desaturation makes the telescope jitter. But desaturations come every few days, and a
    # long dip often has one inside: as a reason to reject, it costs too many real transits
    # (lesson 20 measures it).
    if np.any(np.abs(flagged - event.time) < event.duration / 2):
        notes.append("a desaturation (thruster firing) during the dip")
    return notes


def event_problems(flat: lk.LightCurve, event: Event,
                   background: lk.LightCurve | None = None) -> list[str]:
    """Why `event` may not be a transit, in plain words; an empty list if it looks like one.
    `flat` is the flattened light curve the event was found in, `background` the background
    light (the light curve's `sap_bkg`). The event should be refined (`refine_event`) first."""
    time, flux = flat.time.value, np.asarray(flat.flux.value, dtype=float)
    t, d = event.time, event.duration
    found = []

    # 0. With its box fitted to the dip, is it still significant?
    if event.snr < MIN_EVENT_SNR:
        found.append(f"SNR {event.snr:.1f} once the box fits the dip, below {MIN_EVENT_SNR}")

    # 1. At an edge, the flattening sees data on one side only, and the spacecraft is often
    #    settling down (after a data download, or a pause).
    distance = edge_distance(time, t)
    if distance < d:
        hours = round(distance * 24)
        found.append(f"{hours} hour{'s' * (hours != 1)} from an edge of the data")

    # 2. A transit is symmetric: the planet goes in and comes out the same way. A flare's
    #    aftermath, a jump or a slow drift isn't.
    noise = red_noise(time, flux, d / 2) * np.sqrt(2)  # of the difference of two half-averages
    first = mean_between(time, flux, t - d / 2, t)
    second = mean_between(time, flux, t, t + d / 2)
    if first is not None and second is not None:
        difference = abs(first - second)
        if difference > SIGNIFICANT * noise and difference > event.depth / 2:
            found.append(f"lopsided: the first half {(1 - first) * 1e6:.0f} ppm deep, "
                         f"the second {(1 - second) * 1e6:.0f} ppm")

    # 3. After a transit, the star is as bright as before. After a step, it isn't.
    noise = red_noise(time, flux, d) * np.sqrt(2)
    before = mean_between(time, flux, t - 1.5 * d, t - d / 2)
    after = mean_between(time, flux, t + d / 2, t + 1.5 * d)
    if before is not None and after is not None:
        difference = abs(before - after)
        if difference > SIGNIFICANT * noise and difference > event.depth / 2:
            found.append(f"doesn't recover: {difference * 1e6:.0f} ppm between before and after")

    # 4. Scattered light (from the Earth or the Moon) raises the background. If the background
    #    is over-subtracted, the star seems to dim.
    if background is not None:
        btime = background.time.value
        bflux = np.asarray(background.flux.value, dtype=float)
        good = np.isfinite(bflux)
        btime, bflux = btime[good], bflux[good]
        during = mean_between(btime, bflux, t - d / 2, t + d / 2)
        around = np.concatenate([bflux[(btime > t - 2.5 * d) & (btime < t - d / 2)],
                                 bflux[(btime > t + d / 2) & (btime < t + 2.5 * d)]])
        if during is not None and len(around) >= MIN_POINTS and len(btime) > 2 * MIN_POINTS:
            rise = during - np.mean(around)
            if rise > SIGNIFICANT * red_noise(btime, bflux, d):
                found.append(f"the background light rises during the dip ({rise:.1f} more)")
    return found


@dataclass(frozen=True)
class Checked:
    """An event, refined, with what's wrong with it and what's worth knowing."""

    event: Event
    problems: tuple[str, ...]
    notes: tuple[str, ...]

    @property
    def passes(self) -> bool:
        return not self.problems


def check_events(lc: lk.LightCurve, raw: lk.LightCurve) -> list[Checked]:
    """Search one sector's light curve (normalised) for events, refine each one and check it.
    `raw` is the same light curve read with quality_bitmask="none", for the flags."""
    events = search_events(lc)
    flat = masked_flatten(lc, events)
    background = None
    if "sap_bkg" in lc.columns:
        background = lk.LightCurve(time=lc.time, flux=lc["sap_bkg"])
    flagged = flagged_times(raw)
    checked = []
    for event in events:
        event = refine_event(flat, event)
        checked.append(Checked(event, tuple(event_problems(flat, event, background)),
                               tuple(event_notes(event, flagged))))
    return checked


BUSY_WIDTH = 0.5  # days
BUSY_CHANCE = 1e-3


def busy_times(times: np.ndarray, width: float = BUSY_WIDTH, chance: float = BUSY_CHANCE) -> np.ndarray:
    """Which of these events (one sector, many stars) fall when far more stars dip than chance
    allows. Stars don't know about each other: a crowd of events at the same moment is the
    spacecraft. For each event, count the others within half a `width`, and compare with the
    count if events fell at random times: a Poisson count, with `chance` shared out over every
    `width`-long stretch of the sector."""
    times = np.asarray(times, dtype=float)
    if times.size < 2:
        return np.zeros(times.size, dtype=bool)
    order = np.sort(times)
    span = max(order[-1] - order[0], width)
    expected = times.size * width / span
    nearby = (np.searchsorted(order, times + width / 2, side="right")
              - np.searchsorted(order, times - width / 2, side="left"))
    # The chance of at least this many by luck, in any one of the sector's stretches.
    return poisson.sf(nearby - 1, expected) < chance / (span / width)
