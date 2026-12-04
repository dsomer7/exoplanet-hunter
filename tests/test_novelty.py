import pytest

from exohunter.events import Event
from exohunter.novelty import Known, index_known, load_catalogue, matches, verdict

BJD = 2457000.0  # BTJD is BJD minus this


def test_a_known_period_matches_a_possible_period():
    known = Known("Exoplanet Archive", "X b", "planet", period=350.0, epoch=None)  # no transit time
    assert matches(known, [5.0, 705.0], [700.0, 350.0, 233.3], 0.25)
    assert not matches(known, [5.0, 705.0], [233.3], 0.25)  # 233.3 / 350 is 2/3: not the same


def test_known_transits_that_fall_on_our_events_match():
    known = Known("TOI", "TOI-9.01", "candidate", period=350.0, epoch=5.0)
    assert matches(known, [5.0, 705.0], [], 0.25)  # 5 + 2 × 350 = 705
    assert not matches(known, [6.0], [], 0.25)  # a day off


def test_a_single_transit_toi_matches_by_its_time():
    known = Known("TOI", "TOI-8.01", "candidate", period=None, epoch=1000.1)
    assert matches(known, [1000.0], [], 0.25)
    assert not matches(known, [1003.0], [], 0.25)


def test_the_catalogues_are_indexed_by_star():
    tois = [{"TIC ID": "7", "TOI": "100.01", "Period (days)": "3.5", "Epoch (BJD)": str(BJD + 10),
             "TFOPWG Disposition": "CP"}]
    ctois = [{"TIC ID": "7", "CTOI": "7.01", "Period (days)": "", "Transit Epoch (BJD)": str(BJD + 20)}]
    ebs = [{"tess_id": "8", "period": "2.5", "bjd0": "1500.0"}]  # already BTJD
    planets = [{"tic_id": "TIC 9", "pl_name": "HD 1 b", "pl_orbper": "11.0", "pl_tranmid": str(BJD + 30)}]
    known = index_known(tois, ctois, ebs, planets)
    assert known[7] == [Known("TOI", "TOI-100.01", "planet", 3.5, 10.0),
                        Known("CTOI", "CTOI 7.01", "candidate", None, 20.0)]
    assert known[8] == [Known("TESS EB catalogue", "TIC 8", "binary", 2.5, 1500.0)]
    assert known[9] == [Known("Exoplanet Archive", "HD 1 b", "planet", 11.0, 30.0)]


def test_verdicts():
    event = Event(1500.0, 0.25, 0.002, 20.0, 180)
    binary = Known("TESS EB catalogue", "TIC 8", "binary", 2.5, 1500.0)
    planet = Known("TOI", "TOI-100.01", "planet", 3.5, 10.0)  # doesn't fall on the event
    assert verdict([binary], [event], [])[0] == "binary"
    label, warnings = verdict([planet], [event], [])
    assert label == "new"  # a second signal on a star with a planet
    assert any("TOI-100.01" in w for w in warnings)
    assert verdict([], [event], []) == ("new", [])
    assert verdict([Known("CTOI", "CTOI 7.01", "candidate", None, 1500.05)], [event], [])[0] == "known"


def test_a_catalogue_without_its_columns_is_an_error(tmp_path):
    path = tmp_path / "ctoi.csv"
    path.write_text("TIC ID,Something else\n1,2\n")
    with pytest.raises(ValueError, match="ctoi.*Period"):
        load_catalogue("ctoi", path)


def test_the_cached_copy_is_used_when_the_download_fails(tmp_path, monkeypatch):
    path = tmp_path / "ctoi.csv"
    path.write_text("TIC ID,CTOI,Period (days),Transit Epoch (BJD)\n1,1.01,5.0,2459000.0\n")
    old = 1e9  # a copy far older than 30 days
    import os
    os.utime(path, (old, old))

    def no_network(url, timeout):
        raise OSError("no network")
    monkeypatch.setattr("exohunter.novelty.urllib.request.urlopen", no_network)
    assert load_catalogue("ctoi", path)[0]["CTOI"] == "1.01"


def test_a_known_signal_whose_transit_time_has_drifted_still_matches_by_its_period():
    # CTOI 165530270.01, against our pair 745.833 days apart: 5 orbits of 149.167 days. Its listed
    # period, a little off, predicts transits 0.5 and 0.6 days from ours: the same signal.
    known = Known("CTOI", "CTOI 165530270.01", "candidate", period=148.9449, epoch=2460324.6879 - BJD)
    periods = [745.833 / n for n in range(1, 21)]
    assert matches(known, [1685.782, 2431.615], periods, 0.5)
    assert not matches(known, [1685.782, 2431.615], [745.833 / n for n in (1, 2, 3)], 0.5)


def test_a_download_cut_off_halfway_leaves_the_old_copy(tmp_path, monkeypatch):
    import http.client
    import io
    import os
    path = tmp_path / "ctoi.csv"
    path.write_text("TIC ID,CTOI,Period (days),Transit Epoch (BJD)\n1,1.01,5.0,2459000.0\n")
    os.utime(path, (1e9, 1e9))

    class CutOff(io.BytesIO):
        def read(self, *args):
            raise http.client.IncompleteRead(b"TIC ID,CT")
    monkeypatch.setattr("exohunter.novelty.urllib.request.urlopen", lambda url, timeout=None: CutOff())
    assert load_catalogue("ctoi", path)[0]["CTOI"] == "1.01"  # not a truncated file


def test_the_tois_are_a_catalogue_like_the_others(tmp_path):
    path = tmp_path / "toi.csv"
    path.write_text("TIC ID,TOI,TFOPWG Disposition,Period (days),Epoch (BJD)\n7,101.01,PC,3.5,2459000.5\n")
    assert load_catalogue("tois", path)[0]["TOI"] == "101.01"  # fresh: read, not downloaded
