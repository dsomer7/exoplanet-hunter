import lightkurve as lk
import numpy as np
import pytest

from exohunter import pairs as pairs_module
from exohunter.events import Event
from exohunter.pairs import (
    aliases,
    pair_events,
    period_from_duration,
    periods_ruled_out,
    ruled_out,
    same_transit,
)
from exohunter.synthetic import CADENCE, box_model


def test_the_possible_periods():
    assert aliases(1000.0, 1700.0, 100.0) == pytest.approx([700, 350, 700 / 3, 175, 140, 700 / 6, 100])


def test_a_period_from_a_duration():
    assert period_from_duration(13 / 24, 1.0) == pytest.approx(365.25)  # the Earth across the Sun
    assert period_from_duration(13 / 24, 8.0) == pytest.approx(8 * 365.25)  # a denser star: longer
    assert period_from_duration(0.1, None) is None  # no density: no estimate


def test_the_same_transit_or_not():
    a = Event(10.0, 0.25, 0.0010, 10.0, 100)  # 1000 ± 100 ppm
    assert same_transit(a, Event(710.0, 0.25, 0.0011, 11.0, 100))  # 1100 ± 100: the same
    assert not same_transit(a, Event(710.0, 0.25, 0.0020, 20.0, 100))  # 2000 ± 100: not
    assert not same_transit(a, Event(710.0, 0.60, 0.0010, 10.0, 100))  # 2.4 times longer: not


def three_visits(*dips: float, depth: float = 0.002, duration: float = 0.25) -> lk.LightCurve:
    """A flat star seen for 27 days three times (from day 0, 700 and 1040), with dips at `dips`."""
    rng = np.random.default_rng(0)
    time = np.concatenate([np.arange(start, start + 27, CADENCE) for start in (0, 700, 1040)])
    flux = rng.normal(1, 0.001, time.size)
    for when in dips:
        flux = flux * box_model(time, 10_000.0, when, depth, duration)
    return lk.LightCurve(time=time, flux=flux)


def test_a_period_whose_transit_should_have_been_seen_is_ruled_out():
    flat = three_visits(5.0, 705.0)
    first = Event(5.0, 0.25, 0.002, 30.0, 180)
    assert ruled_out(350.0, first, flat, [5.0, 705.0])  # predicts a transit at 1055: none there
    assert not ruled_out(700.0, first, flat, [5.0, 705.0])  # next at 1405: no data, can't tell
    # A transit at 1055 after all: then 350 days fits.
    assert not ruled_out(350.0, first, three_visits(5.0, 705.0, 1055.0), [5.0, 705.0])


def test_a_shallower_transit_where_one_is_predicted_does_not_rule_the_period_out():
    # The events we found are the ones that came out deep: the planet's other transits are often
    # shallower. A clear dip at 1055, 40% as deep as the first event, is a transit, not its absence.
    first = Event(5.0, 0.25, 0.002, 30.0, 180)
    flat = three_visits(5.0, 705.0)
    flat.flux = flat.flux * box_model(flat.time.value, 10_000.0, 1055.0, 0.0008, 0.25)
    assert not ruled_out(350.0, first, flat, [5.0, 705.0])


def test_every_period_of_a_pair_at_once():
    # Days 5 and 705 seen, data again from 1040 to 1067: of the 1400 periods down to half a day,
    # only 700 divided by an odd number puts no transit where TESS was looking.
    first = Event(5.0, 0.25, 0.002, 30.0, 180)
    periods = aliases(5.0, 705.0, 0.5)
    ruled = periods_ruled_out(periods, first, three_visits(5.0, 705.0), [5.0, 705.0])
    assert len(ruled) == 1400
    assert [p for p, r in zip(periods, ruled) if not r] == pytest.approx([700 / n for n in range(1, 24, 2)])


def test_the_noise_is_measured_once_for_every_period_of_a_pair(monkeypatch):
    # It doesn't depend on the period: measured again for each of thousands, it took most of the time.
    calls = []
    measure = pairs_module.red_noise
    monkeypatch.setattr(pairs_module, "red_noise", lambda *args: calls.append(args) or measure(*args))
    first = Event(5.0, 0.25, 0.002, 30.0, 180)
    periods_ruled_out(aliases(5.0, 705.0, 0.5), first, three_visits(5.0, 705.0), [5.0, 705.0])
    assert len(calls) == 1


def test_two_matching_events_make_a_pair():
    flat = three_visits(5.0, 705.0)
    events = [(1, Event(5.0, 0.25, 0.002, 30.0, 180)), (27, Event(705.0, 0.25, 0.002, 30.0, 180))]
    pairs = pair_events(42, events, flat)
    assert len(pairs) == 1
    assert pairs[0].tic == 42
    assert 700.0 in pairs[0].periods and 350.0 in pairs[0].ruled
    assert all(p >= 2 * 0.25 for p in pairs[0].periods)


def one_visit(start: float, dip: float | None, seed: int) -> lk.LightCurve:
    """27 days of a 30-minute light curve from `start`, with a 6-hour, 4000 ppm dip at `dip`."""
    rng = np.random.default_rng(seed)
    time = np.arange(start, start + 27, 30 / 1440)
    flux = rng.normal(1, 0.001, time.size)
    if dip is not None:
        flux = flux * box_model(time, 10_000.0, dip, 0.004, 0.25)
    lc = lk.LightCurve(time=time, flux=flux)
    lc["quality"] = np.zeros(time.size, dtype=int)
    return lc


def test_a_star_seen_twice_with_one_dip_each_time_gives_a_pair():
    from exohunter.pairs import pair_star
    visits = {14: one_visit(0.0, 10.0, 1), 40: one_visit(700.0, 710.0, 2)}
    pairs = pair_star(7, {s: (lc, lc) for s, lc in visits.items()})
    assert len(pairs) == 1
    assert pairs[0].first.time == pytest.approx(10.0, abs=0.05)
    assert pairs[0].second.time == pytest.approx(710.0, abs=0.05)
    assert 700.0 == pytest.approx(pairs[0].periods[0], abs=0.1)


def test_no_pair_from_one_visit():
    from exohunter.pairs import pair_star
    visits = {14: one_visit(0.0, 10.0, 1), 40: one_visit(700.0, None, 2)}
    assert pair_star(7, {s: (lc, lc) for s, lc in visits.items()}) == []


def test_events_the_caller_leaves_out_are_not_paired():
    from exohunter.pairs import pair_star
    visits = {14: one_visit(0.0, 10.0, 1), 40: one_visit(700.0, 710.0, 2)}
    sectors = {s: (lc, lc) for s, lc in visits.items()}
    assert pair_star(7, sectors)[0].sectors == (14, 40)
    assert pair_star(7, sectors, keep=lambda sector, event: sector != 40) == []


def row(tic, sector, time, passes=True):
    return {"tic": str(tic), "sector": str(sector), "number": "1", "time": str(time),
            "passes": str(passes), "error": ""}


def test_stars_with_passing_events_in_two_sectors_are_paired():
    from exohunter.pairs import stars_to_pair
    rows = [row(1, 14, 5.0), row(1, 14, 9.0),  # two events, one sector: nothing to pair
            row(2, 14, 5.0), row(2, 40, 705.0),  # one in each year
            row(3, 14, 5.0), row(3, 40, 705.0, passes=False)]  # the second failed its checks
    assert stars_to_pair(rows) == {2}


def test_events_at_busy_times_are_the_spacecraft():
    from exohunter.pairs import busy_events
    rows = [row(tic, 14, 10.0 + tic / 1000) for tic in range(60)]  # 60 stars at once
    rows += [row(100 + i, 14, t) for i, t in enumerate(np.linspace(0, 27, 300))]
    busy = busy_events(rows)
    assert busy(14, 10.03) and not busy(14, 20.0)
    assert not busy(40, 10.03)  # another sector, another spacecraft day


def test_a_star_density_from_its_gravity_and_size():
    from exohunter.pairs import star_density
    assert star_density("4.438", "1.0") == pytest.approx(1.0, rel=0.01)  # the Sun
    assert star_density("", "1.0") is None
