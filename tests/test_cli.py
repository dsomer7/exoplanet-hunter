import json
from pathlib import Path

import lightkurve as lk
import pytest

from exohunter.cli import build_parser, main, parse_sectors
from exohunter.config import Settings, load_settings
from exohunter.pipeline import analyse_lightcurve, trial_periods
from exohunter.report import write_report
from exohunter.synthetic import box_model, fake_lightcurve


def test_parse_sectors():
    assert parse_sectors("all") is None
    assert parse_sectors("7") == [7]
    assert parse_sectors("1,2,5-7") == [1, 2, 5, 6, 7]
    assert parse_sectors("3,1,3") == [1, 3]


def test_a_bad_sector_list_is_refused(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["search", "WASP-121", "--sectors", "seven"])
    assert stop.value.code == 2  # argparse's code for a bad command line
    assert "not 'all' or a list" in capsys.readouterr().err


def test_the_command_line_is_read():
    args = build_parser().parse_args(["search", "TIC 1", "--sectors", "1-2", "--max-planets", "2"])
    assert (args.command, args.target, args.sectors, args.max_planets) == ("search", "TIC 1", [1, 2], 2)
    assert args.mission is None  # not given: the settings decide


def test_settings_from_a_file(tmp_path):
    path = tmp_path / "exohunter.toml"
    path.write_text("min_snr = 8\nmission = 'kepler'\n")
    settings = load_settings(path)
    assert settings.min_snr == 8 and settings.mission == "kepler"
    assert settings.max_planets == Settings().max_planets  # not in the file: the default


@pytest.mark.parametrize("text, message", [("min_snr = 'high'", "should be a float"),
                                           ("max_planet = 3", "unknown setting")])
def test_mistakes_in_the_settings_file_are_errors(tmp_path, text, message):
    path = tmp_path / "exohunter.toml"
    path.write_text(text + "\n")
    with pytest.raises(ValueError, match=message):
        load_settings(path)


def test_the_pipeline_finds_and_reports_a_fake_planet(tmp_path):
    lc = fake_lightcurve(period=3.0, depth=0.005)
    result = analyse_lightcurve(lc, "Fake Star", Settings(max_planets=2), sectors=[1])
    first = result.findings[0]
    assert first.candidate.period == pytest.approx(3.0, rel=0.01)
    assert first.passes
    assert first.fit is None  # nothing known about a fake star: no fit, no world

    folder = write_report(result, tmp_path)
    assert folder == tmp_path / "fake-star"
    assert {p.name for p in folder.iterdir()} == {"report.md", "summary.png", "result.json"}
    saved = json.loads((folder / "result.json").read_text())
    assert saved["candidates"][0]["period"] == pytest.approx(3.0, rel=0.01)
    assert saved["settings"]["max_planets"] == 2


def test_a_search_that_would_take_hours_is_refused():
    lc = fake_lightcurve(days=27.0)
    settings = Settings(max_trial_periods=trial_periods(lc, Settings()) - 1)
    with pytest.raises(ValueError, match="trial periods"):
        analyse_lightcurve(lc, "Fake Star", settings)
        
        
def test_the_events_command_lists_single_dips(monkeypatch, capsys):
    def fake_sector(target, sector, mission, quality_bitmask="default"):
        lc = fake_lightcurve(depth=0.0, noise=0.001, seed=sector)
        lc = lk.LightCurve(time=lc.time.value + 30 * sector, flux=lc.flux)  # one after another
        if sector == 2:  # one dip, in the second sector only
            lc.flux = lc.flux * box_model(lc.time.value, 1000.0, 70.0, 0.003, 0.25)
        return lc
    monkeypatch.setattr("exohunter.cli.load_lightcurve", fake_sector)
    assert main(["events", "Fake Star", "--sectors", "1-3"]) == 0
    out = capsys.readouterr().out
    assert "1 event in 3 sectors" in out
    assert "      2        70.00" in out  # the sector, and the dip's time
    assert "looks like a transit" in out


def test_the_hunt_command_line_is_read():
    args = build_parser().parse_args(["hunt", "--first", "14", "--second", "40-41", "--stars", "50"])
    assert (args.first, args.second, args.stars, args.seed) == ([14], [40, 41], 50, 0)


def test_the_pairs_command():
    args = build_parser().parse_args(["pairs", "results/hunt-14-40.csv"])
    assert args.hunt_table == Path("results/hunt-14-40.csv")
    assert args.table is None  # then results/pairs-14-40.csv


def test_the_candidates_command():
    args = build_parser().parse_args(["candidates", "results/pairs-14-40.csv"])
    assert args.pairs_table == Path("results/pairs-14-40.csv")
    assert args.out == Path("candidates")
    assert args.workers == 8  # more, and MAST's searches time out
