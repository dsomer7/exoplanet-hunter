"""Single transit-like events, found without assuming a period."""

from dataclasses import dataclass

import lightkurve as lk
import numpy as np

from exohunter.clean import clean, flatten

# Single transits of long-period planets last long: a planet on a 200-day orbit takes about 11
# hours to cross a star like the Sun. Boxes up to 16 hours.
EVENT_DURATIONS = np.array([1, 1.5, 2, 3, 4, 6, 8, 12, 16]) / 24
EVENT_WINDOW_DAYS = 2.0  # flattening window: lesson 19 measures 1, 2 and 3 days
FIRST_PASS_SNR = 5.0  # dips this strong are masked before the second flattening
MIN_EVENT_SNR = 7.1  # the same threshold as for a periodic signal, for a start: lesson 19 measures it
MIN_POINTS = 3  # fewer measurements than this in a box can't tell a dip from noise
MAX_GAP = 0.5  # days: a gap longer than this splits the data, and no box may straddle it


@dataclass(frozen=True)
class Event:
    """One dip: where it is, how long and deep, and how significant."""

    time: float  # the middle of the dip, BTJD
    duration: float  # days
    depth: float  # fraction of the star's light
    snr: float  # depth over the red noise of averages as long as the dip
    points: int  # measurements inside the dip


def red_noise(time: np.ndarray, flux: np.ndarray, duration: float) -> float:
    """The scatter of averages `duration` long, as in lesson 10: noise that comes in hours-long
    wiggles counts in full. Robust (from the median absolute deviation), so the dips themselves
    hardly change it."""
    cadence = np.median(np.diff(time))
    bins = np.floor((time - time[0]) / duration).astype(int)
    counts = np.bincount(bins)
    means = np.bincount(bins, weights=flux) / np.maximum(counts, 1)
    means = means[counts >= 0.5 * duration / cadence]  # only well-filled bins
    if len(means) < 3:
        return np.inf
    return float(1.4826 * np.median(np.abs(means - np.median(means))))


def box_scores(
    flat: lk.LightCurve, duration: float, step: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A box `duration` long slid along the light curve, `step` at a time (a quarter of the
    duration if not given). Returns the box centres, and the depth, SNR and number of
    measurements in each box. Boxes with too few measurements, or across a gap, are left out."""
    time, flux = flat.time.value, np.asarray(flat.flux.value, dtype=float)
    good = np.isfinite(time) & np.isfinite(flux)
    time, flux = time[good], flux[good]
    if len(time) < 2 * MIN_POINTS:
        return np.array([]), np.array([]), np.array([]), np.array([], dtype=int)
    order = np.argsort(time)
    time, flux = time[order], flux[order]

    step = step or duration / 4
    centres = np.arange(time[0] + duration / 2, time[-1] - duration / 2, step)
    # The sum of the flux in any stretch is a difference of two cumulative sums: one pass for
    # all the boxes, however many there are.
    total = np.concatenate([[0.0], np.cumsum(flux)])
    start = np.searchsorted(time, centres - duration / 2)
    end = np.searchsorted(time, centres + duration / 2)
    points = end - start

    # A box that reaches into a long gap is half empty: what it measures is the gap's edge.
    gap = np.where(np.diff(time) > MAX_GAP)[0]
    across = np.zeros(len(centres), dtype=bool)
    for i in gap:
        across |= (centres - duration / 2 < time[i + 1]) & (centres + duration / 2 > time[i])

    expected = duration / np.median(np.diff(time))
    keep = (points >= max(MIN_POINTS, 0.5 * expected)) & ~across
    centres, start, end, points = centres[keep], start[keep], end[keep], points[keep]
    depths = 1 - (total[end] - total[start]) / points
    snrs = depths / red_noise(time, flux, duration)
    return centres, depths, snrs, points


def find_events(
    flat: lk.LightCurve, durations: np.ndarray = EVENT_DURATIONS, min_snr: float = MIN_EVENT_SNR,
    max_events: int = 5,
) -> list[Event]:
    """The strongest dips in a flattened light curve, one at a time: find the best box of any
    duration, keep it if its SNR reaches `min_snr`, cut it out, and look again."""
    events = []
    rest = flat
    while len(events) < max_events:
        best = None
        for duration in durations:
            centres, depths, snrs, points = box_scores(rest, duration)
            if len(snrs) and (best is None or snrs.max() > best.snr):
                i = int(np.argmax(snrs))
                best = Event(float(centres[i]), float(duration), float(depths[i]), float(snrs[i]),
                             int(points[i]))
        if best is None or best.snr < min_snr:
            break
        events.append(best)
        rest = rest[np.abs(rest.time.value - best.time) > best.duration]
    return sorted(events, key=lambda e: e.time)


def masked_flatten(lc: lk.LightCurve, events: list[Event],
                   window_days: float = EVENT_WINDOW_DAYS) -> lk.LightCurve:
    """`lc` flattened and cleaned, with the trend fitted around `events` (masked, one duration
    either side), so that it doesn't swallow them: lesson 09's trick, for single dips."""
    mask = np.zeros(len(lc), dtype=bool)
    for event in events:
        mask |= np.abs(lc.time.value - event.time) < event.duration
    return clean(flatten(lc, window_days, mask=mask)[0])


def search_events(
    lc: lk.LightCurve, window_days: float = EVENT_WINDOW_DAYS, durations: np.ndarray = EVENT_DURATIONS,
    min_snr: float = MIN_EVENT_SNR,
) -> list[Event]:
    """Flatten, find the dips (even weak ones), then flatten again with them masked, and find
    them again."""
    first = find_events(masked_flatten(lc, [], window_days), durations, FIRST_PASS_SNR)
    return find_events(masked_flatten(lc, first, window_days), durations, min_snr)


def refine_event(flat: lk.LightCurve, event: Event) -> Event:
    """A better box for a dip that was found. The search prefers long boxes (the red noise of
    long averages is relatively lower), so a 4-hour dip is often found as an 8-hour box, off
    centre. Here, boxes no longer than the found one, moved 10 minutes at a time within it, are
    scored by depth × √(measurements): the box that best matches the dip itself wins."""
    near = flat[np.abs(flat.time.value - event.time) < 2 * event.duration]
    best, best_score = event, -np.inf
    for duration in EVENT_DURATIONS[EVENT_DURATIONS <= event.duration * 1.001]:
        centres, depths, _, points = box_scores(near, duration, step=10 / 1440)
        inside = np.abs(centres - event.time) <= event.duration / 2
        if not inside.any():
            continue
        scores = depths[inside] * np.sqrt(points[inside])
        i = int(np.argmax(scores))
        if scores[i] > best_score:
            best_score = scores[i]
            best = Event(float(centres[inside][i]), float(duration), float(depths[inside][i]),
                         0.0, int(points[inside][i]))
    noise = red_noise(flat.time.value, np.asarray(flat.flux.value, dtype=float), best.duration)
    return Event(best.time, best.duration, best.depth, best.depth / noise, best.points)
