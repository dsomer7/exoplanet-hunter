import numpy as np
import pytest

from exohunter.dossier import (
    CTOI_COLUMNS,
    Dossier,
    ctoi_row,
    planet_radius,
    write_dossier,
)
from exohunter.events import Event

BJD = 2457000.0
FIRST = Event(1700.0, 0.25, 0.0020, 15.0, 12)
SECOND = Event(2402.1, 0.25, 0.0021, 14.0, 36)
STAR = {"tmag": 11.2, "radius": 1.0, "density": 1.0, "teff": 5800}


def test_the_row_has_exofops_columns():
    row = ctoi_row(42, [FIRST, SECOND], [702.1, 351.05], STAR)
    assert list(row) == CTOI_COLUMNS
    assert CTOI_COLUMNS[:3] == ["target", "flag", "disp"] and CTOI_COLUMNS[-1] == "notes"
    assert len(CTOI_COLUMNS) == 46
    assert row["target"] == "TIC42.01" and row["flag"] == "newctoi" and row["disp"] == "PC"
    assert float(row["epoch"]) == pytest.approx(1700.0 + BJD)  # ExoFOP wants BJD
    assert float(row["depth"]) == pytest.approx(2050, abs=1)  # ppm
    assert float(row["duration"]) == pytest.approx(6.0)  # hours
    assert row["prop_period"] == "0"
    assert "702.1" in row["notes"] and len(row["notes"]) <= 120


def test_a_single_event_has_no_period_and_says_why():
    row = ctoi_row(42, [FIRST], [], STAR)
    assert row["period"] == ""
    assert "single" in row["notes"] and "d" in row["notes"]  # the period estimate from the duration
    assert len(row["notes"]) <= 120


def test_a_planet_radius_needs_the_stars():
    assert planet_radius(0.01, 1.0) == pytest.approx(10.9, abs=0.1)  # 10% of the Sun: about Jupiter
    assert planet_radius(0.01, None) is None
    row = ctoi_row(42, [FIRST], [], {**STAR, "radius": None})
    assert row["radius"] == ""


def test_the_candidate_file_has_its_five_files(tmp_path):
    import lightkurve as lk
    time = np.arange(1690.0, 1710.0, 30 / 1440)
    lc = lk.LightCurve(time=time, flux=np.ones(time.size))
    dossier = Dossier(tic=42, events=[(14, FIRST)], periods=[], ruled=0, star=STAR, verdict="new",
                      warnings=[], shifts=[None], light={14: (lc, lc)}, differences={})
    folder = write_dossier(dossier, tmp_path)
    assert folder == tmp_path / "TIC42"
    assert sorted(p.name for p in folder.iterdir()) == [
        "aliases.txt", "events.png", "params_planet.txt", "pixels.png", "report.md"]
    lines = (folder / "params_planet.txt").read_text().splitlines()
    assert lines[0] == "|".join(CTOI_COLUMNS) and lines[1].startswith("TIC42.01|newctoi|PC|")


def test_an_orbit_gives_the_period_and_its_first_transit():
    from exohunter.follow import Orbit
    orbit = Orbit(23.92, 1691.2, [(14, FIRST), (19, SECOND), (40, SECOND)], [])
    row = ctoi_row(42, [FIRST, SECOND], [717.6, 23.92], STAR, orbit)
    assert float(row["period"]) == pytest.approx(23.92)
    assert float(row["epoch"]) == pytest.approx(1691.2 + BJD)
    assert "3 transits" in row["notes"] and len(row["notes"]) <= 120


def test_a_candidate_with_an_orbit_has_a_folded_light_curve(tmp_path):
    import lightkurve as lk

    from exohunter.follow import Orbit
    time = np.arange(1690.0, 1710.0, 30 / 1440)
    lc = lk.LightCurve(time=time, flux=np.ones(time.size))
    orbit = Orbit(5.0, 1700.0, [(14, FIRST), (14, Event(1705.0, 0.25, 0.002, 12.0, 12)),
                                (40, SECOND)], [])
    dossier = Dossier(tic=42, events=[(14, FIRST), (40, SECOND)], periods=[5.0], ruled=10, star=STAR,
                      verdict="new", warnings=[], shifts=[None, None], light={14: (lc, lc), 40: (lc, lc)},
                      orbit=orbit, problems=[], flat=lc)
    folder = write_dossier(dossier, tmp_path)
    assert (folder / "fold.png").exists()
    report = (folder / "report.md").read_text()
    assert "5.0000 days" in report and "passes every check" in report


def test_the_shortlist():
    from exohunter.candidates import shortlist

    def pair(tic, s1, t1, s2, t2, depth=2000.0):
        return {"tic": str(tic), "number": "1", "sector1": str(s1), "time1": str(t1), "sector2": str(s2),
                "time2": str(t2), "depth1_ppm": str(depth), "depth2_ppm": str(depth)}
    rows = [pair(1, 14, 1700.0, 40, 2400.0),
            # 2: a 15.5-day planet, twice in each of two sectors: four pairs
            pair(2, 40, 2392.24, 41, 2423.21), pair(2, 40, 2392.24, 41, 2438.68),
            pair(2, 40, 2407.74, 41, 2423.21), pair(2, 40, 2407.74, 41, 2438.68),
            # 3: four events in sector 14, every five days: dipping all the time
            *[pair(3, 14, t, 40, 2400.0) for t in (1690.0, 1695.0, 1700.0, 1705.0)],
            pair(4, 14, 1700.0, 40, 2400.0, depth=80_000.0)]  # 4: too deep
    assert sorted({r["tic"] for r in shortlist(rows)}) == ["1", "2"]


def test_no_dip_in_the_pixels_gives_no_distance():
    from exohunter.dossier import report_lines
    from exohunter.pixels import Shift
    shift = Shift(x=5.0, y=5.0, dx=0.001, dy=0.0, error_x=0.003, error_y=0.003, depth=-0.0005, transits=1)
    dossier = Dossier(tic=42, events=[(14, FIRST)], periods=[], ruled=0, star=STAR, verdict="new",
                      warnings=[], shifts=[shift], light={}, differences={})
    text = "\n".join(report_lines(dossier))
    assert "no dip in the pixels" in text


def test_a_pair_with_no_period_left_says_so():
    from exohunter.dossier import report_lines
    row = ctoi_row(42, [FIRST, SECOND], [], STAR)  # every period the pair allows is ruled out
    assert row["period"] == "" and "none" in row["notes"] and len(row["notes"]) <= 120
    dossier = Dossier(tic=42, events=[(14, FIRST), (40, SECOND)], periods=[], ruled=30, star=STAR,
                      verdict="new", warnings=[], shifts=[None, None], light={}, differences={})
    report = "\n".join(report_lines(dossier))
    assert "No period left" in report and "One transit" not in report


def test_a_star_that_fails_the_vetting_has_no_exofop_line(tmp_path):
    import lightkurve as lk
    time = np.arange(1690.0, 1710.0, 30 / 1440)
    lc = lk.LightCurve(time=time, flux=np.ones(time.size))
    dossier = Dossier(tic=42, events=[(14, FIRST)], periods=[], ruled=0, star=STAR, verdict="new",
                      warnings=[], shifts=[None], light={14: (lc, lc)}, differences={},
                      problems=["8 more events at 0.46 of the orbit: a second eclipse, two stars"])
    folder = write_dossier(dossier, tmp_path)
    assert not (folder / "params_planet.txt").exists()  # the evidence, but not as a planet candidate
    assert (folder / "report.md").exists()


def test_the_file_has_the_depth_measured_in_every_transit():
    from exohunter.follow import Orbit
    orbit = Orbit(23.92, 1691.2, [(14, FIRST), (19, SECOND), (40, SECOND)], [], depth=0.0015)
    row = ctoi_row(42, [FIRST, SECOND], [717.6, 23.92], STAR, orbit)
    assert float(row["depth"]) == pytest.approx(1500)  # not the found events' 2000 and 2100
    assert float(row["radius"]) == pytest.approx(planet_radius(0.0015, 1.0), abs=0.01)
