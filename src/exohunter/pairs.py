"""Pairs of single events on one star, months or years apart: the same planet, coming back?"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import lightkurve as lk
import numpy as np

from exohunter.data import TESS_FFI, cache_path
from exohunter.events import Event, masked_flatten, red_noise
from exohunter.glitches import BUSY_WIDTH, busy_times, check_events
from exohunter.survey import read_table, run_all

log = logging.getLogger(__name__)

SIGNIFICANT = 3.0  # uncertainties, as everywhere
MAX_DURATION_RATIO = 1.5  # a planet's transits all last the same; the boxes come in steps of 1.5


def same_transit(a: Event, b: Event) -> bool:
    """Could `a` and `b` be transits of the same planet? The same depth, within 3 combined
    uncertainties (a depth's uncertainty is depth / SNR), and about the same duration."""
    error = np.hypot(a.depth / a.snr, b.depth / b.snr)
    ratio = max(a.duration, b.duration) / min(a.duration, b.duration)
    return abs(a.depth - b.depth) < SIGNIFICANT * error and ratio <= MAX_DURATION_RATIO * 1.001


def aliases(t1: float, t2: float, min_period: float) -> list[float]:
    """The periods that put a transit at both `t1` and `t2`: the gap divided by 1, 2, 3, ...,
    down to `min_period`."""
    gap = abs(t2 - t1)
    return [gap / n for n in range(1, int(gap // min_period) + 1)]


def ruled_out(period: float, first: Event, flat: lk.LightCurve, observed: list[float]) -> bool:
    """Does the data rule `period` out? It does if the period predicts a transit, other than the
    `observed` ones, where at least half the transit's time has data, and there's no dip there:
    nothing significant (under 3 uncertainties deep), and clearly shallower than `first`, by 3
    uncertainties. Not "shallower than half of `first`": the events we found are the ones that
    came out deep, and the planet's other transits are often shallower than they were."""
    return periods_ruled_out([period], first, flat, observed)[0]


def periods_ruled_out(periods: list[float], first: Event, flat: lk.LightCurve,
                      observed: list[float]) -> list[bool]:
    """`ruled_out` for each of `periods`. The running totals, the cadence and the noise don't
    depend on the period: they are worked out once, not again for each of a pair's thousands
    of periods (on a star with 30 sectors, that took hours)."""
    time = flat.time.value
    flux = np.asarray(flat.flux.value, dtype=float)
    d = first.duration
    total = np.concatenate([[0.0], np.cumsum(flux)])  # running totals (lesson 19)
    expected = d / np.median(np.diff(time))  # measurements in a whole transit
    noise = red_noise(time, flux, d)
    seen = np.array(observed)
    ruled = []
    for period in periods:
        # Every transit the period predicts while there are data, but the ones we saw.
        k = np.arange(np.floor((time[0] - first.time) / period), np.ceil((time[-1] - first.time) / period) + 1)
        predicted = first.time + k * period
        predicted = predicted[np.min(np.abs(predicted[:, None] - seen[None, :]), axis=1) > d]
        # The mean flux during each one that has data for at least half its time.
        start = np.searchsorted(time, predicted - d / 2)
        end = np.searchsorted(time, predicted + d / 2)
        points = end - start
        covered = points >= max(3, 0.5 * expected)
        depths = 1 - (total[end[covered]] - total[start[covered]]) / points[covered]
        no_dip = depths < SIGNIFICANT * noise
        ruled.append(bool(np.any(no_dip & (first.depth - depths > SIGNIFICANT * noise))))
    return ruled


def period_from_duration(duration: float, star_density: float | None) -> float | None:
    """The period, in days, that gives a transit `duration` days long across the middle of a star
    of `star_density` (in Suns), on a circular orbit: lesson 10's 13 hours for a year around
    the Sun, turned round. A transit that doesn't cross the middle is shorter, so the real
    period is usually longer than this. None without a density."""
    if star_density is None:
        return None
    return 365.25 * star_density * (duration / (13 / 24)) ** 3


@dataclass
class Pair:
    """Two events on one star that could be transits of the same planet."""

    tic: int
    first: Event
    second: Event
    periods: list[float] = field(default_factory=list)  # the periods the data still allow
    ruled: list[float] = field(default_factory=list)  # the periods the data rule out
    sectors: tuple[int, int] = (0, 0)  # where the first and the second were seen


def pair_events(tic: int, events: list[tuple[int, Event]], flat: lk.LightCurve) -> list[Pair]:
    """Every pair of matching events in different sectors of one star, with its periods.
    `events` are (sector, event) for the events that passed their checks; `flat` is all the
    star's sectors, flattened and stitched together."""
    pairs = []
    for i, (sector_a, a) in enumerate(events):
        for sector_b, b in events[i + 1:]:
            if sector_a == sector_b or not same_transit(a, b):
                continue
            (sector_1, first), (sector_2, second) = sorted([(sector_a, a), (sector_b, b)],
                                                           key=lambda se: se[1].time)
            pair = Pair(tic, first, second, sectors=(sector_1, sector_2))
            periods = aliases(first.time, second.time, min_period=2 * first.duration)
            for period, ruled in zip(periods, periods_ruled_out(periods, first, flat, [first.time, second.time])):
                (pair.ruled if ruled else pair.periods).append(period)
            pairs.append(pair)
    return pairs


def pair_star(tic: int, sectors: dict[int, tuple[lk.LightCurve, lk.LightCurve]],
              keep: Callable[[int, Event], bool] = lambda sector, event: True) -> list[Pair]:
    """Search every sector of one star for events, check them, and pair the ones that pass
    (and that `keep` keeps). `sectors` maps each sector to its light curve and the same read
    with every quality flag (as `check_events` wants)."""
    passing, flats = [], []
    for sector, (lc, raw) in sorted(sectors.items()):
        checked = check_events(lc, raw)
        passing += [(sector, c.event) for c in checked if c.passes and keep(sector, c.event)]
        flats.append(masked_flatten(lc, [c.event for c in checked]))
    if len({sector for sector, _ in passing}) < 2:
        return []
    flat = lk.LightCurveCollection(flats).stitch(corrector_func=lambda lc: lc)
    return pair_events(tic, passing, flat)


PAIR_COLUMNS = ["tic", "number", "tmag", "star_density", "sector1", "time1", "sector2", "time2",
                "depth1_ppm", "depth2_ppm", "duration_hours", "snr1", "snr2",
                "period_from_duration", "periods", "ruled_out", "error", "seconds"]
SUN_LOGG = 4.438  # the Sun's surface gravity, log10 of cm/s²


def star_density(logg: str, radius: str) -> float | None:
    """A star's mean density in Suns, from its surface gravity and its radius (in Suns):
    gravity goes as mass / radius², density as mass / radius³, so density = gravity / radius.
    None when the catalogue has neither."""
    try:
        return 10 ** (float(logg) - SUN_LOGG) / float(radius)
    except ValueError:  # an empty cell
        return None


def passing(row: dict) -> bool:
    return row.get("passes") == "True" and not row.get("error")


def stars_to_pair(rows: list[dict]) -> set[int]:
    """The stars with events that passed their checks in at least two different sectors."""
    sectors: dict[int, set[int]] = {}
    for r in rows:
        if passing(r):
            sectors.setdefault(int(r["tic"]), set()).add(int(r["sector"]))
    return {tic for tic, s in sectors.items() if len(s) >= 2}


@dataclass(frozen=True)
class Busy:
    """The times, sector by sector, when far more stars had an event than chance allows."""

    times: dict[int, tuple[float, ...]]
    width: float = BUSY_WIDTH

    def __call__(self, sector: int, when) -> bool:
        when = getattr(when, "time", when)  # an Event or a time
        return any(abs(when - t) < self.width / 2 for t in self.times.get(sector, ()))


def busy_events(rows: list[dict]) -> Busy:
    """Every event of every star, sector by sector, through `busy_times`."""
    times: dict[int, list[float]] = {}
    for r in rows:
        if r["number"] != "0" and not r.get("error"):
            times.setdefault(int(r["sector"]), []).append(float(r["time"]))
    busy = {}
    for sector, t in times.items():
        t = np.array(t)
        busy[sector] = tuple(t[busy_times(t)].tolist())
    return Busy(busy)


def pair_hunt_star(tic: int, paths: dict[int, Path], busy: Busy) -> list[dict]:
    """Search, check and pair every sector of one star, leaving out events at busy times."""
    start = time.perf_counter()
    try:
        sectors, meta = {}, {}
        for sector, path in sorted(paths.items()):
            lc = lk.read(path).remove_nans().normalize()
            sectors[sector] = (lc, lk.read(path, quality_bitmask="none"))
            meta = lc.meta
        density = star_density(str(meta.get("LOGG") or ""), str(meta.get("RADIUS") or ""))
        star = {"tic": tic, "tmag": meta.get("TESSMAG"),
                "star_density": None if density is None else round(density, 3)}
        rows = []
        for number, p in enumerate(pair_star(tic, sectors, keep=lambda s, e: not busy(s, e)), 1):
            a, b = p.first, p.second
            estimate = period_from_duration(max(a.duration, b.duration), density)
            rows.append(star | {
                "number": number, "sector1": p.sectors[0], "time1": round(a.time, 4),
                "sector2": p.sectors[1], "time2": round(b.time, 4), "depth1_ppm": round(a.depth * 1e6, 1),
                "depth2_ppm": round(b.depth * 1e6, 1),
                "duration_hours": round(max(a.duration, b.duration) * 24, 2),
                "snr1": round(a.snr, 2), "snr2": round(b.snr, 2),
                "period_from_duration": None if estimate is None else round(estimate, 1),
                "periods": " ".join(f"{x:.3f}" for x in p.periods),
                "ruled_out": len(p.ruled)})
        rows = rows or [star | {"number": 0}]
    except Exception as error:  # anything at all: record it and go on
        rows = [{"tic": tic, "number": 0, "error": f"{type(error).__name__}: {error}"}]
    for row in rows:
        row["seconds"] = round(time.perf_counter() - start, 2)
    return rows


def pair_hunt(hunt_table: Path, table: Path, workers: int) -> int:
    """Pair the events of every star in `hunt_table` that has passing events in two sectors."""
    rows = read_table(hunt_table)
    busy = busy_events(rows)
    log.info("busy times: %s", {s: [round(t, 2) for t in ts] for s, ts in sorted(busy.times.items())})
    jobs = {}
    for tic in sorted(stars_to_pair(rows)):
        sectors = {int(r["sector"]) for r in rows if int(r["tic"]) == tic and r.get("sector")}
        jobs[tic] = (tic, {s: cache_path(f"TIC {tic}", s, mission=TESS_FFI) for s in sectors}, busy)
    log.info("%d stars with passing events in two sectors", len(jobs))
    return run_all(pair_hunt_star, jobs, table, PAIR_COLUMNS, workers)
