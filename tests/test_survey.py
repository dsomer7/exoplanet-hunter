from exohunter.config import Settings
from exohunter.survey import (
    choose,
    done_stars,
    download,
    read_table,
    search_all,
    search_star,
    sector_files,
)

SCRIPT = """#!/bin/sh
curl -C - -L -o tess2019085135100-s0010-0000000002454921-0140-s_lc.fits https://mast.stsci.edu/api/v0.1/Download/file/?uri=mast:TESS/product/tess2019085135100-s0010-0000000002454921-0140-s_lc.fits
curl -C - -L -o tess2019085135100-s0010-0000000002455329-0140-s_lc.fits https://mast.stsci.edu/api/v0.1/Download/file/?uri=mast:TESS/product/tess2019085135100-s0010-0000000002455329-0140-s_lc.fits
"""


def test_the_bulk_download_script_is_read(tmp_path):
    (tmp_path / "tesscurl_sector_10_lc.sh").write_text(SCRIPT)  # already "downloaded"
    files = sector_files(10, tmp_path)
    assert sorted(files) == [2454921, 2455329]
    assert files[2454921].startswith("https://mast.stsci.edu/")
    assert files[2454921].endswith("-0000000002454921-0140-s_lc.fits")


def test_the_random_choice_is_the_same_every_time():
    stars = list(range(1000))
    assert choose(stars, 10) == choose(stars, 10)
    assert choose(stars, 10) != choose(stars, 10, seed=1)
    assert len(choose(stars, 10)) == 10
    assert choose(stars[:5], 10) == stars[:5]  # can't choose more than there are


def test_a_download_appears_only_when_complete(tmp_path):
    source = tmp_path / "source.fits"
    source.write_bytes(b"light curve")
    path = download(source.as_uri(), tmp_path / "data" / "copy.fits")  # a file:// address
    assert path.read_bytes() == b"light curve"
    assert not path.with_suffix(".part").exists()


def test_one_bad_star_is_recorded_not_fatal(tmp_path):
    rows = search_star(1, 10, tmp_path / "missing.fits", Settings())
    assert len(rows) == 1
    assert rows[0]["number"] == 0
    assert "FileNotFoundError" in rows[0]["error"]


def test_a_stopped_survey_carries_on(tmp_path):
    paths = {1: tmp_path / "missing-1.fits", 2: tmp_path / "missing-2.fits"}
    table = tmp_path / "results.csv"
    assert search_all(paths, 10, Settings(), table, workers=2) == 2
    assert done_stars(table) == {1, 2}
    assert len(read_table(table)) == 2
    # Run again: both stars are already in the table, so there's nothing to do.
    assert search_all(paths, 10, Settings(), table, workers=2) == 0
    assert len(read_table(table)) == 2


def test_a_server_that_never_answers_is_given_up_on(tmp_path):
    import socket
    import time

    import pytest
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()  # accepts the connection, then says nothing
    url = f"http://127.0.0.1:{server.getsockname()[1]}/lc.fits"
    start = time.perf_counter()
    with pytest.raises(OSError):
        download(url, tmp_path / "lc.fits", timeout=0.5)
    assert time.perf_counter() - start < 5
    assert not (tmp_path / "lc.fits").exists()
    server.close()


def one_row(tic: int) -> list[dict]:
    return [{"tic": tic}]


def test_the_table_is_read_once_however_many_stars(tmp_path, monkeypatch):
    from exohunter import survey
    reads = []
    real = survey.done_stars
    monkeypatch.setattr(survey, "done_stars", lambda table: reads.append(1) or real(table))
    jobs = {tic: (tic,) for tic in range(50)}
    survey.run_all(one_row, jobs, tmp_path / "t.csv", ["tic"], workers=1)
    assert len(reads) == 1
