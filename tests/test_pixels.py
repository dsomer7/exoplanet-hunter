from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest

from exohunter.events import Event
from exohunter.pixels import Neighbour, Shift, centroid_shift, depth_if_on, event_shift
from exohunter.search import Candidate
from exohunter.synthetic import CADENCE, box_model

PLANET = Candidate(period=3.0, transit_time=1.0, duration=0.1, depth=0.01, snr=50.0)


def star_image(x: float, y: float, size: int = 7) -> np.ndarray:
    """A star's light spread over the pixels: a Gaussian about one pixel wide, adding up to 1."""
    rows, cols = np.indices((size, size))
    image = np.exp(-((cols - x) ** 2 + (rows - y) ** 2) / 2)
    return image / image.sum()


def fake_pixels(eclipsed: str, depth: float = 0.1, noise: float = 0.0002, seed: int = 0,
                period: float = PLANET.period):
    """27 days of 7x7 images of a target at pixel (3, 3) and a star 4 times fainter at (4, 3),
    with an eclipse on one of them. Not a real TargetPixelFile: just the parts our code uses."""
    rng = np.random.default_rng(seed)
    time = np.arange(0, 27, CADENCE)
    dip = box_model(time, period, PLANET.transit_time, depth, PLANET.duration)
    steady = np.ones(time.size)
    target = (dip if eclipsed == "target" else steady)[:, None, None] * star_image(3, 3)
    other = (dip if eclipsed == "neighbour" else steady)[:, None, None] * 0.25 * star_image(4, 3)
    flux = target + other + rng.normal(0, noise, (time.size, 7, 7))
    mask = np.zeros((7, 7), dtype=bool)
    mask[1:6, 1:6] = True
    return SimpleNamespace(time=time * u.day, flux=flux * u.electron / u.s,
                           shape=flux.shape, pipeline_mask=mask)


def test_an_eclipse_on_the_target_points_at_the_target():
    shift = centroid_shift(fake_pixels("target"), PLANET)
    assert shift.transits == 9
    # The centre of the light is between the stars: at x = 3.2 if all the light were in the
    # aperture, a little less because some of the neighbour's isn't. When the target dims, the
    # centre moves towards the neighbour (dx > 0), but the source still comes out at the target.
    assert 3.1 < shift.x < 3.2
    assert shift.dx > 0
    assert shift.source == pytest.approx((3, 3), abs=0.05)


def test_no_shift_without_a_neighbour():
    alone = fake_pixels("target")
    alone.flux = alone.flux - 0.25 * star_image(4, 3) * alone.flux.unit  # take the neighbour away
    assert centroid_shift(alone, PLANET).sigma < 3


def test_the_shift_points_at_the_eclipsed_neighbour():
    shift = centroid_shift(fake_pixels("neighbour"), PLANET)
    assert shift.sigma > 10
    assert shift.dx < 0  # the light's centre moves away from the neighbour, towards the target
    # Nearly all of both stars' light is in the aperture, so the source comes out close to (4, 3).
    assert shift.source == pytest.approx((4, 3), abs=0.15)


def test_shift_arithmetic():
    shift = Shift(x=3.0, y=3.0, dx=-0.002, dy=0.0, error_x=0.0001, error_y=0.0001, depth=0.01,
                  transits=9)
    assert shift.sigma == pytest.approx(20)
    assert shift.lever == pytest.approx(99)  # a 1% dip: the source is 99 times further away
    assert shift.source == pytest.approx((3.198, 3.0))
    offset, error = shift.offset_arcsec
    assert offset == pytest.approx(0.198 * 21)
    assert error == pytest.approx(np.sqrt(2) * 0.0099 * 21)


def test_depth_if_on_a_fainter_star():
    target = Neighbour(tic=1, tess_mag=10.0, x=0, y=0)
    faint = Neighbour(tic=2, tess_mag=15.0, x=1, y=0)  # 5 magnitudes: 100 times fainter
    assert depth_if_on(faint, target, 0.002) == pytest.approx(0.2)
    assert depth_if_on(target, target, 0.002) == pytest.approx(0.002)


ONE_DIP = Event(time=1.0, duration=0.1, depth=0.01, snr=30.0, points=72)


def test_one_event_on_a_neighbour_shifts_the_light():
    shift = event_shift(fake_pixels("neighbour", period=1000.0), ONE_DIP)  # a single dip
    assert shift.transits == 1
    assert shift.sigma > 10
    assert shift.source == pytest.approx((4, 3), abs=0.3)


def test_one_event_on_the_target_has_no_significant_shift_without_a_neighbour():
    alone = fake_pixels("target", period=1000.0)
    alone.flux = alone.flux - 0.25 * star_image(4, 3) * alone.flux.unit
    assert event_shift(alone, ONE_DIP).sigma < 3


def test_a_cutout_without_an_aperture_gets_one():
    cutout = fake_pixels("neighbour", period=1000.0)
    cutout.pipeline_mask = np.zeros((7, 7), dtype=bool)  # TESScut cutouts have no aperture

    def threshold_mask(threshold, reference_pixel):
        mask = np.zeros((7, 7), dtype=bool)
        mask[2:5, 2:5] = True
        return mask
    cutout.create_threshold_mask = threshold_mask
    assert event_shift(cutout, ONE_DIP).sigma > 10


def test_a_cutout_s_background_is_taken_away():
    # TESScut cutouts are the full-frame images as they are: every pixel has the sky's glow on top
    # of the stars. Left in, it dilutes the dip (and pulls the centre of the light to the middle).
    cutout = fake_pixels("target", depth=0.01, period=1000.0)
    cutout.flux = cutout.flux - 0.25 * star_image(4, 3) * cutout.flux.unit  # the target alone
    cutout.flux = cutout.flux + 0.1 * cutout.flux.unit  # the sky: 0.1 in every pixel
    cutout.pipeline_mask = np.zeros((7, 7), dtype=bool)

    def threshold_mask(threshold, reference_pixel):
        mask = np.zeros((7, 7), dtype=bool)
        mask[2:5, 2:5] = True
        return mask
    cutout.create_threshold_mask = threshold_mask
    assert event_shift(cutout, ONE_DIP).depth == pytest.approx(0.01, rel=0.1)


def test_each_star_s_cutouts_go_in_its_own_folder(tmp_path, monkeypatch):
    # TESScut names its download after the second it started: two stars fetched at once, in one
    # folder, would write the same file. One folder per star, and they never meet.
    from exohunter.pixels import cutout
    folders = []

    class Found:
        def download(self, cutout_size, download_dir):
            folders.append(download_dir)
            return "pixels"
    monkeypatch.setattr("exohunter.pixels.lk.search_tesscut", lambda target, sector: Found())
    assert cutout(155657159, 14, tmp_path) == "pixels"
    cutout(20920160, 14, tmp_path)
    assert folders == [str(tmp_path / "155657159"), str(tmp_path / "20920160")]
