import lightkurve as lk
import numpy as np

from exohunter.events import Event
from exohunter.glitches import (
    DESATURATION,
    check_events,
    event_notes,
    event_problems,
    flagged_times,
)
from exohunter.synthetic import box_model, fake_lightcurve


def star(seed: int = 0) -> lk.LightCurve:
    return fake_lightcurve(depth=0.0, noise=0.001, seed=seed)


def with_shape(lc: lk.LightCurve, shape: np.ndarray) -> lk.LightCurve:
    """A copy of `lc` multiplied by `shape`."""
    changed = lc.copy()
    changed.flux = lc.flux * shape
    return changed


def test_a_clean_box_passes():
    lc = with_shape(star(), box_model(star().time.value, 1000.0, 10.0, 0.003, 0.2))
    assert event_problems(lc, Event(10.0, 0.2, 0.003, 30.0, 144)) == []


def test_near_an_edge():
    lc = star()
    problems = event_problems(lc, Event(0.1, 0.2, 0.003, 30.0, 72))
    assert any("edge" in p for p in problems)


def test_a_desaturation_is_a_note_not_a_problem():
    lc = with_shape(star(), box_model(star().time.value, 1000.0, 10.0, 0.003, 0.2))
    event = Event(10.0, 0.2, 0.003, 30.0, 144)
    assert event_problems(lc, event) == []
    assert any("desaturation" in note for note in event_notes(event, np.array([10.02])))
    assert event_notes(event, np.array([12.0])) == []


def test_too_weak_once_refined():
    lc = with_shape(star(), box_model(star().time.value, 1000.0, 10.0, 0.003, 0.2))
    problems = event_problems(lc, Event(10.0, 0.2, 0.003, 5.0, 144))
    assert any("below" in p for p in problems)


def test_a_step_that_doesnt_recover():
    time = star().time.value
    lc = with_shape(star(), np.where(time > 10.0, 0.997, 1.0))  # down, and it stays down
    problems = event_problems(lc, Event(10.1, 0.2, 0.003, 30.0, 144))
    assert any("doesn't recover" in p for p in problems)


def test_a_lopsided_dip():
    time = star().time.value
    # A sudden drop at 10.0, then a straight climb back to normal by 10.2.
    ramp = np.where((time > 10.0) & (time < 10.2), 1 - 0.004 * (10.2 - time) / 0.2, 1.0)
    problems = event_problems(with_shape(star(), ramp), Event(10.1, 0.2, 0.002, 20.0, 144))
    assert any("lopsided" in p for p in problems)


def test_a_bump_in_the_background():
    lc = with_shape(star(), box_model(star().time.value, 1000.0, 10.0, 0.003, 0.2))
    background = star(seed=1)
    background.flux = 100 + 100 * (background.flux - 1)  # 100 counts, 0.1 counts of noise
    background.flux = background.flux + 2 * (np.abs(background.time.value - 10.0) < 0.1)
    problems = event_problems(lc, Event(10.0, 0.2, 0.003, 30.0, 144), background)
    assert any("background" in p for p in problems)


def test_flagged_times():
    lc = star()[:100]
    lc["quality"] = np.where(np.arange(100) == 50, DESATURATION, 0)
    lc["quality"][60] = 128  # another kind of flag: not a desaturation
    assert list(flagged_times(lc)) == [lc.time.value[50]]


def test_events_are_found_refined_and_checked():
    lc = with_shape(star(), box_model(star().time.value, 1000.0, 10.0, 0.003, 4 / 24))
    lc["quality"] = np.zeros(len(lc), dtype=int)
    checked = check_events(lc, lc)
    assert len(checked) == 1
    assert abs(checked[0].event.time - 10.0) < 0.02
    assert checked[0].problems == () and checked[0].notes == ()


def test_no_flags_without_a_quality_column():
    assert len(flagged_times(star())) == 0  # a light curve made by hand has no flags


def test_times_when_many_stars_dip_at_once_are_busy():
    from exohunter.glitches import busy_times
    rng = np.random.default_rng(0)
    scattered = rng.uniform(0, 27, 1000)  # 1000 events on 1000 stars, at random times
    assert not busy_times(scattered).any()
    crowd = rng.normal(10.0, 0.03, 50)  # 50 stars dipping at day 10: the spacecraft, not the stars
    busy = busy_times(np.concatenate([scattered, crowd]))
    assert busy[1000:].all()
    # Random events are caught only when they fall in the crowd's half day: suspect too.
    assert np.all(np.abs(scattered[busy[:1000]] - 10.0) < 0.35)
