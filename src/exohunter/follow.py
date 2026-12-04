"""Following a pair up: every sector TESS has of the star, and the one period that explains its
events."""

import logging
from dataclasses import dataclass

import lightkurve as lk
import numpy as np

from exohunter.data import TESS_FFI, available_sectors, load_lightcurve
from exohunter.events import Event, masked_flatten
from exohunter.glitches import check_events
from exohunter.pairs import Pair, pair_events
from exohunter.search import Candidate
from exohunter.vet import problems, transit_depths

log = logging.getLogger(__name__)

MIN_EVENTS = 3  # two events allow many periods; a third chooses between them
SAME_PERIOD = 0.01  # periods within 1% of each other are one period, measured by two pairs
CADENCE = 30 / 1440  # days: the longest full-frame-image cadence, which every sector is binned to


def binned(lc: lk.LightCurve) -> lk.LightCurve:
    """The light curve in 30-minute bins. Stitched together, sectors measured every 30 minutes,
    every 10 and every 200 seconds would have a median cadence of the shortest, and lesson 11's
    "enough measurements in a transit" would then leave the others out of the vetting. (Not for
    pairing: a 1-hour dip in 30-minute bins has too few measurements to rule any period out.)"""
    return lc.bin(time_bin_size=CADENCE).remove_nans()


def every_sector(tic: int) -> dict[int, tuple[lk.LightCurve, lk.LightCurve]]:
    """Every full-frame-image light curve TESS-SPOC made of the star, each read twice: cleaned,
    and with every measurement and its quality flags (as `check_events` wants)."""
    target = f"TIC {tic}"
    sectors = {}
    for sector in available_sectors(target, TESS_FFI):
        try:
            lc = load_lightcurve(target, sector, mission=TESS_FFI).remove_nans().normalize()
            raw = load_lightcurve(target, sector, mission=TESS_FFI, quality_bitmask="none")
        except (LookupError, OSError) as error:  # one missing sector: carry on with the rest
            log.warning("%s sector %d: %s", target, sector, error)
            continue
        sectors[sector] = (lc, raw)
    return sectors


def on_transit(time: float, epoch: float, period: float, tolerance: float) -> bool:
    """Is `time` within `tolerance` of one of the transits at `epoch` + n × `period`?"""
    return abs((time - epoch + period / 2) % period - period / 2) < tolerance


def distinct(events: list[tuple[int, Event]]) -> list[tuple[int, Event]]:
    """The events with each dip only once: the search sometimes finds one dip with two boxes, and
    both end up on it. Of events whose middles are within half a duration of each other, the one
    with the highest SNR stays. In time order."""
    kept: list[tuple[int, Event]] = []
    for sector, e in sorted(events, key=lambda se: -se[1].snr):
        if all(abs(e.time - k.time) >= max(e.duration, k.duration) / 2 for _, k in kept):
            kept.append((sector, e))
    return sorted(kept, key=lambda se: se[1].time)


@dataclass
class Orbit:
    """A period that puts several events on its transits."""

    period: float
    epoch: float  # the middle of the first transit, BTJD
    events: list[tuple[int, Event]]  # (sector, event): the events it explains
    ties: list[float]  # other periods that explain as many events
    depth: float | None = None  # the mean of every transit with data, measured in the flattened light curve


def best_period(events: list[tuple[int, Event]], pairs: list[Pair]) -> Orbit | None:
    """Of every period the `pairs` allow, the one that puts the most `events` on a transit, with
    the period and epoch fitted to their times. A period less than twice the first event's duration
    is skipped: in transit half the time, it would explain any event. None unless it explains at
    least `MIN_EVENTS`:
    with two, every allowed period explains both. When several explain as many, the shortest:
    the others are its multiples, whose missing transits fell where TESS wasn't looking."""
    best: list[tuple[int, float, Pair]] = []
    for pair in pairs:
        first = pair.first
        for period in pair.periods:
            if period < 2 * first.duration:  # in transit half the time or more: it explains anything
                continue
            explained = sum(on_transit(e.time, first.time, period, max(first.duration, e.duration) / 2)
                            for _, e in events)
            best.append((explained, period, pair))
    if not best:
        return None
    most = max(b[0] for b in best)
    if most < MIN_EVENTS:
        return None
    ties = sorted(period for count, period, _ in best if count == most)
    period = ties[0]
    first = next(pair.first for count, p, pair in best if count == most and p == period)
    on = [(s, e) for s, e in events
          if on_transit(e.time, first.time, period, max(first.duration, e.duration) / 2)]
    # Fit time = epoch + cycle × period to the events' times: a straight line.
    times = np.array([e.time for _, e in on])
    cycles = np.round((times - times.min()) / period)
    fitted_period, epoch = np.polyfit(cycles, times, 1)
    # Different pairs give the same period, a little differently: those aren't ties.
    others = []
    for p in ties[1:]:
        if all(abs(p / q - 1) > SAME_PERIOD for q in [period, *others]):
            others.append(p)
    return Orbit(float(fitted_period), float(epoch), sorted(on, key=lambda se: se[1].time), others)


def second_eclipse(events: list[tuple[int, Event]], orbit: Orbit) -> tuple[float, int] | None:
    """Events the orbit doesn't explain that all fall at the same point of it: (that point, as a
    fraction of the orbit, and how many), or None for fewer than `MIN_EVENTS`. A planet's other
    transits can't do that, and its secondary eclipse is far too shallow to find: these are a
    second star's eclipses, on an eccentric orbit that keeps them away from half an orbit."""
    explained = {e.time for _, e in orbit.events}
    others = [e for _, e in events if e.time not in explained]
    best = None
    for e in others:
        same = [o for o in others if on_transit(o.time, e.time, orbit.period, max(e.duration, o.duration) / 2)]
        if len(same) >= MIN_EVENTS and (best is None or len(same) > best[1]):
            phase = float(np.median([(o.time - orbit.epoch) / orbit.period % 1 for o in same]))
            best = (phase, len(same))
    return best


def orbit_candidate(orbit: Orbit) -> Candidate:
    """The orbit as lesson 08's `Candidate`, so lesson 11's vetting can check it."""
    events = [e for _, e in orbit.events]
    depth = float(np.mean([e.depth for e in events]))
    snr = float(np.sqrt(np.sum([e.snr ** 2 for e in events])))  # independent events add in quadrature
    return Candidate(orbit.period, orbit.epoch, float(np.median([e.duration for e in events])), depth, snr)


def orbit_flat(lcs: list[lk.LightCurve], candidate: Candidate) -> lk.LightCurve:
    """Every light curve flattened with every transit the orbit predicts masked, so that the
    flattening swallows none of them (seen or not), binned to 30 minutes, and stitched together."""
    flats = []
    for lc in lcs:
        time = lc.time.value
        cycles = np.arange(np.floor((time[0] - candidate.transit_time) / candidate.period),
                           np.ceil((time[-1] - candidate.transit_time) / candidate.period) + 1)
        predicted = [Event(float(candidate.transit_time + n * candidate.period), candidate.duration,
                           candidate.depth, 0.0, 0) for n in cycles]
        flats.append(binned(masked_flatten(lc, predicted)))
    return lk.LightCurveCollection(flats).stitch(corrector_func=lambda lc: lc)


@dataclass
class FollowUp:
    """A star followed up in every sector."""

    tic: int
    sectors: dict[int, tuple[lk.LightCurve, lk.LightCurve]]  # sector: (light curve, with flags)
    events: list[tuple[int, Event]]  # every event that passed its checks, in every sector
    pairs: list[Pair]  # every pair of them
    orbit: Orbit | None  # the period that explains them, if there's one
    problems: list[str]  # lesson 11's vetting of that orbit, and a second eclipse (empty: it passed, or no orbit)


def follow_star(tic: int, sectors: dict[int, tuple[lk.LightCurve, lk.LightCurve]] | None = None) -> FollowUp:
    """Search every sector of the star (all of TESS-SPOC's, unless given), pair the events that
    pass their checks, find the period that explains the most, and vet it as lesson 11 did, and
    for a second eclipse away from half an orbit."""
    sectors = every_sector(tic) if sectors is None else sectors
    events, flats = [], []
    for sector, (lc, raw) in sorted(sectors.items()):
        checked = check_events(lc, raw)
        events += [(sector, c.event) for c in checked if c.passes]
        flats.append(masked_flatten(lc, [c.event for c in checked]))
    events = distinct(events)
    pairs = []
    if len({sector for sector, _ in events}) >= 2:
        flat = lk.LightCurveCollection(flats).stitch(corrector_func=lambda lc: lc)
        pairs = pair_events(tic, events, flat)
    orbit = best_period(events, pairs)
    found = []
    if orbit is not None:
        candidate = orbit_candidate(orbit)
        flat = orbit_flat([lc for lc, _ in sectors.values()], candidate)
        # The events we found are the ones that came out deep (lesson 22): every transit, seen or not, is fairer.
        depths = list(transit_depths(flat, candidate).values())
        orbit.depth = float(np.mean(depths)) if depths else None
        found = problems(flat, candidate)
        second = second_eclipse(events, orbit)
        if second is not None:
            found.append(f"{second[1]} more events at {second[0]:.2f} of the orbit: a second eclipse, two stars")
    return FollowUp(tic, sectors, events, pairs, orbit, found)
