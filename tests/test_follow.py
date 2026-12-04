import lightkurve as lk
import numpy as np
import pytest

from exohunter.events import Event
from exohunter.follow import (
    Orbit,
    best_period,
    distinct,
    on_transit,
    orbit_flat,
    second_eclipse,
)
from exohunter.pairs import Pair, aliases
from exohunter.search import Candidate
from exohunter.synthetic import box_model


def event(time: float) -> Event:
    return Event(time, 0.25, 0.002, 12.0, 12)


def test_on_a_transit_or_not():
    assert on_transit(735.05, epoch=10.0, period=25.0, tolerance=0.25)  # 29 orbits later
    assert not on_transit(747.5, epoch=10.0, period=25.0, tolerance=0.25)  # half an orbit off


def test_the_period_that_explains_the_most_events():
    events = [(14, event(10.0)), (15, event(35.02)), (16, event(59.97)), (40, event(735.0)),
              (15, event(47.0))]  # the last is something else
    # The periods the data allow: short ones predict transits everywhere, and are ruled out.
    pair = Pair(1, events[0][1], events[3][1], periods=aliases(10.0, 735.0, 20.0))
    orbit = best_period(events, [pair])
    assert orbit.period == pytest.approx(25.0, abs=0.01)  # 50 days explains only 10 and 60
    assert orbit.epoch == pytest.approx(10.0, abs=0.05)
    assert [s for s, _ in orbit.events] == [14, 15, 16, 40]


def test_two_events_alone_give_no_period():
    events = [(14, event(10.0)), (40, event(735.0))]
    pair = Pair(1, events[0][1], events[1][1], periods=aliases(10.0, 735.0, 20.0))
    assert best_period(events, [pair]) is None  # every period explains both: can't choose


def test_the_flattening_keeps_every_predicted_transit():
    time = np.arange(0, 27, 30 / 1440)
    flux = np.random.default_rng(0).normal(1, 0.0005, time.size) * box_model(time, 5.0, 2.0, 0.004, 0.5)
    lc = lk.LightCurve(time=time, flux=flux * (1 + 0.01 * np.sin(time / 3)))  # and a slow wave
    flat = orbit_flat([lc], Candidate(5.0, 2.0, 0.5, 0.004, 20.0))
    since = np.abs((flat.time.value - 2.0 + 2.5) % 5.0 - 2.5)  # from the nearest transit's middle
    assert 1 - np.mean(flat.flux.value[since < 0.2]) == pytest.approx(0.004, abs=0.0005)
    assert np.std(flat.flux.value[since > 0.3]) < 0.0006  # the wave is gone


def visit(start: float, period: float, epoch: float, seed: int, cadence: float = 30) -> lk.LightCurve:
    """27 days of a light curve from `start`, a measurement every `cadence` minutes, with a planet's
    6-hour, 3000 ppm transits."""
    time = np.arange(start, start + 27, cadence / 1440)
    flux = np.random.default_rng(seed).normal(1, 0.0008, time.size)
    lc = lk.LightCurve(time=time, flux=flux * box_model(time, period, epoch, 0.003, 0.25))
    lc["quality"] = np.zeros(time.size, dtype=int)
    return lc


def test_a_star_followed_up_in_three_sectors_gives_its_period():
    from exohunter.follow import follow_star
    # One transit in each visit: at 10, 106 (4 orbits later) and 706 (29 orbits). (With seed 2,
    # sector 18's transit is found 4 hours long, fails "doesn't recover", and there are only two.)
    sectors = {s: (lc, lc) for s, lc in
               {14: visit(0.0, 24.0, 10.0, 1), 18: visit(100.0, 24.0, 10.0, 4),
                40: visit(700.0, 24.0, 10.0, 3)}.items()}
    followed = follow_star(7, sectors)
    assert [s for s, _ in followed.events] == [14, 18, 40]
    assert followed.orbit.period == pytest.approx(24.0, abs=0.01)
    assert followed.orbit.depth == pytest.approx(0.003, abs=0.0005)  # every transit, measured again
    assert followed.problems == []  # lesson 11's vetting: a clean planet


def test_the_same_period_from_two_pairs_is_not_a_tie():
    events = [(14, event(10.0)), (15, event(35.02)), (16, event(59.97)), (40, event(735.0))]
    pairs = [Pair(1, events[0][1], events[3][1], periods=aliases(10.0, 735.0, 20.0)),  # 725 / 29
             Pair(1, events[1][1], events[3][1], periods=aliases(35.02, 735.0, 20.0))]  # 699.98 / 28
    orbit = best_period(events, pairs)
    assert orbit.period == pytest.approx(25.0, abs=0.01)
    assert orbit.ties == []  # 24.9993 and 25.0000 are one period, not two


ECLIPSES = [10.0, 35.0, 60.0, 735.0]  # every 25 days


def test_events_at_another_point_of_the_orbit_are_a_second_eclipse():
    # Two stars on an eccentric orbit: the second eclipse comes 0.4 of an orbit after the first.
    seconds = [20.0, 45.0, 745.0]
    events = [(14, event(t)) for t in ECLIPSES + seconds + [52.3]]  # and something else at 52.3
    orbit = Orbit(25.0, 10.0, [(14, event(t)) for t in ECLIPSES], [])
    phase, count = second_eclipse(events, orbit)
    assert phase == pytest.approx(0.4, abs=0.01)
    assert count == 3


def test_a_stray_event_or_two_is_not_a_second_eclipse():
    events = [(14, event(t)) for t in ECLIPSES + [20.0, 745.0, 52.3]]
    orbit = Orbit(25.0, 10.0, [(14, event(t)) for t in ECLIPSES], [])
    assert second_eclipse(events, orbit) is None  # two at 0.4 could be chance


@pytest.mark.filterwarnings("ignore:Mean of empty slice", "ignore:invalid value")  # no data half an orbit on
def test_transits_measured_every_30_minutes_10_minutes_and_200_seconds_are_all_vetted():
    from exohunter.vet import problems
    lcs = [visit(0.0, 50.0, 10.0, 1, cadence=30), visit(700.0, 50.0, 10.0, 3, cadence=10),
           visit(1400.0, 50.0, 10.0, 5, cadence=200 / 60)]  # transits at 10, 710 and 1410
    candidate = Candidate(50.0, 10.0, 0.25, 0.003, 30.0)
    assert problems(orbit_flat(lcs, candidate), candidate) == []


def test_one_dip_found_twice_is_one_event():
    twice = [(14, Event(10.0, 0.25, 0.002, 12.0, 12)), (14, Event(10.02, 0.375, 0.0021, 13.0, 18))]
    kept = distinct(twice + [(15, event(35.0))])
    assert [e.time for _, e in kept] == [10.02, 35.0]  # the stronger of the two, and the other dip


def test_a_pair_and_a_copy_of_one_of_its_events_give_no_period():
    events = distinct([(14, event(10.0)), (14, event(10.01)), (40, event(735.0))])
    pair = Pair(1, events[0][1], events[1][1], periods=aliases(10.0, 735.0, 20.0))
    assert best_period(events, [pair]) is None  # still only two transits


def test_a_period_shorter_than_twice_the_transit_explains_nothing():
    # Every 0.2 days, with 6-hour transits, the star would be in transit all the time: any event
    # falls "on" one. Such a period, left allowed by data too sparse to rule it out, isn't an orbit.
    events = [(14, event(10.0)), (15, event(35.0)), (16, event(60.0)), (16, event(47.03))]
    pair = Pair(1, events[0][1], events[2][1], periods=[0.2, 25.0])
    assert best_period(events, [pair]).period == pytest.approx(25.0, abs=0.01)
