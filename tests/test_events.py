import pytest

from exohunter.events import MIN_POINTS, Event, refine_event, box_scores, find_events, search_events
from exohunter.synthetic import box_model, fake_lightcurve


def with_dips(lc, *times, depth=0.005, duration=0.1):
    """A copy of `lc` with a single box-shaped dip at each of `times`."""
    dipped = lc.copy()
    for time in times:
        dipped.flux = dipped.flux * box_model(lc.time.value, 1000.0, time, depth, duration)
    return dipped


def test_one_dip_is_found():
    events = find_events(with_dips(fake_lightcurve(depth=0.0, noise=0.001), 5.0))
    assert len(events) == 1
    assert abs(events[0].time - 5.0) < 0.02
    assert 0.06 < events[0].duration < 0.15


def test_noise_gives_no_events():
    assert find_events(fake_lightcurve(depth=0.0, noise=0.001)) == []


def test_two_dips_two_events():
    events = find_events(with_dips(fake_lightcurve(depth=0.0, noise=0.001), 20.0, 5.0))
    assert [round(e.time) for e in events] == [5, 20]  # in order of time


def test_long_cadence_never_scores_fewer_than_three_points():
    lc = fake_lightcurve(depth=0.0, noise=0.001)[::15]  # one measurement every 30 minutes
    centres, depths, snrs, points = box_scores(lc, 1 / 24)  # a 1-hour box holds 2 at most
    assert (points >= MIN_POINTS).all()
    assert len(box_scores(lc, 3 / 24)[0]) > 0  # a 3-hour box is fine


def test_no_events_at_the_edges_of_a_gap():
    lc = fake_lightcurve(depth=0.0, noise=0.001)
    gapped = lc[(lc.time.value < 12) | (lc.time.value > 15)]
    assert find_events(gapped) == []


def test_an_empty_light_curve_has_no_events():
    assert find_events(fake_lightcurve(depth=0.0)[:0]) == []


def test_masking_keeps_a_long_dip_deep():
    lc = with_dips(fake_lightcurve(depth=0.0, noise=0.001), 10.0, depth=0.002, duration=0.5)  # 12 hours
    events = search_events(lc)
    assert len(events) == 1 and abs(events[0].time - 10.0) < 0.1
    assert events[0].depth > 0.9 * 0.002  # flattened again with the dip masked: nearly all of it
    assert 11 / 24 < events[0].duration < 13 / 24
    
    
def test_a_box_too_long_and_off_centre_is_refined():
    lc = with_dips(fake_lightcurve(depth=0.0, noise=0.001), 10.0, depth=0.002, duration=4 / 24)
    found = Event(10.08, 8 / 24, 0.001, 10.0, 240)  # twice too long, two hours late
    better = refine_event(lc, found)
    assert better.duration == pytest.approx(4 / 24)
    assert abs(better.time - 10.0) < 0.02
    assert better.depth == pytest.approx(0.002, rel=0.15)