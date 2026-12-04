import csv

import numpy as np

from exohunter.data import TESS_FFI, cache_path
from exohunter.hunt import (
    EVENT_COLUMNS,
    event_rows,
    ffi_files,
    hunt_all,
    hunt_star,
    target_list,
)
from exohunter.survey import done_stars, read_table
from exohunter.synthetic import box_model, fake_lightcurve

SCRIPT = """#!/bin/sh
curl -f --create-dirs -C - --output 's0014/target/0000/0009/5076/1231/hlsp_tess-spoc_tess_phot_0000000950761231-s0014_tess_v1_lc.fits' 'https://mast.stsci.edu/api/v0.1/Download/file/?uri=mast:HLSP/tess-spoc/s0014/target/0000/0009/5076/1231/hlsp_tess-spoc_tess_phot_0000000950761231-s0014_tess_v1_lc.fits'
curl -f --create-dirs -C - --output 's0014/target/0000/0009/5066/5488/hlsp_tess-spoc_tess_phot_0000000950665488-s0014_tess_v1_lc.fits' 'https://mast.stsci.edu/api/v0.1/Download/file/?uri=mast:HLSP/tess-spoc/s0014/target/0000/0009/5066/5488/hlsp_tess-spoc_tess_phot_0000000950665488-s0014_tess_v1_lc.fits'
"""


def test_the_ffi_download_script_is_read(tmp_path):
    (tmp_path / "hlsp_tess-spoc_tess_phot_s0014_tess_v1_dl-lc.sh").write_text(SCRIPT)
    files = ffi_files(14, tmp_path)
    assert sorted(files) == [950665488, 950761231]
    assert files[950761231].endswith("0000000950761231-s0014_tess_v1_lc.fits")


def test_ffi_light_curves_have_their_own_cache_names():
    assert cache_path("TIC 5", 14, mission=TESS_FFI).name == "tic-5_f14.fits"


def test_stars_seen_in_both_years_without_2_minute_data():
    files = {14: {1: "a", 2: "b", 3: "c", 4: "d"}, 40: {1: "e", 2: "f"}, 41: {2: "g", 3: "h", 4: "i"}}
    two_minute = {4}  # star 4 has 2-minute data: NASA's own searches covered it
    stars = target_list(files, first=(14,), second=(40, 41), two_minute=two_minute)
    assert stars == {1: {14: "a", 40: "e"}, 2: {14: "b", 40: "f", 41: "g"}, 3: {14: "c", 41: "h"}}


def thirty_minute_star():
    lc = fake_lightcurve(depth=0.0, noise=0.001)[::15]  # one measurement every 30 minutes
    lc.flux = lc.flux * box_model(lc.time.value, 1000.0, 10.0, 0.004, 6 / 24)
    lc["quality"] = np.zeros(len(lc), dtype=int)
    return lc


def test_one_dip_gives_one_row():
    lc = thirty_minute_star()
    rows = event_rows(7, 14, lc, lc)
    assert len(rows) == 1
    assert rows[0]["number"] == 1 and abs(rows[0]["time"] - 10.0) < 0.05
    assert rows[0]["passes"] is True
    assert rows[0]["star_radius"] is None  # a fake star has no size: an empty cell in the table


def test_no_dip_gives_a_row_with_number_0():
    lc = fake_lightcurve(depth=0.0, noise=0.001)[::15]
    rows = event_rows(7, 14, lc, lc)
    assert [r["number"] for r in rows] == [0]


def test_a_missing_file_is_recorded_not_fatal(tmp_path):
    rows = hunt_star(1, {14: tmp_path / "missing.fits"})
    assert len(rows) == 1 and "FileNotFoundError" in rows[0]["error"]


def test_a_stopped_hunt_carries_on(tmp_path):
    stars = {1: {14: tmp_path / "a.fits"}, 2: {14: tmp_path / "b.fits", 40: tmp_path / "c.fits"}}
    table = tmp_path / "hunt.csv"
    assert hunt_all(stars, table, workers=2) == 2
    assert done_stars(table) == {1, 2}
    assert hunt_all(stars, table, workers=2) == 0  # nothing left to do
    rows = read_table(table)
    assert list(rows[0]) == EVENT_COLUMNS
    assert rows[0]["star_radius"] == ""  # None is written as an empty cell
    with open(table) as file:
        assert len(list(csv.reader(file))) == 3  # the header and one row per star



def test_a_target_list_cut_off_halfway_is_not_kept(tmp_path, monkeypatch):
    import http.client
    import io

    import pytest

    from exohunter.hunt import ffi_files

    class CutOff(io.BytesIO):
        def info(self):
            return {}

        def read(self, *args):
            raise http.client.IncompleteRead(b"curl -f --create-dirs")
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: CutOff())
    with pytest.raises(http.client.IncompleteRead):
        ffi_files(14, tmp_path)
    assert list(tmp_path.glob("*.sh")) == []  # nothing half-written to be read next time
