from exohunter import candidates
from exohunter.dossier import Dossier

ROW = {"tic": "42", "periods": "717.6 358.8", "duration_hours": "6.0",
       "sector1": "14", "time1": "1691.2", "depth1_ppm": "2186", "snr1": "9.1",
       "sector2": "40", "time2": "2408.8", "depth2_ppm": "2379", "snr2": "8.7"}


def dossier(problems: list[str]) -> Dossier:
    return Dossier(42, candidates.pair_of(ROW), [717.6, 358.8], 0, {}, "new", [], [None, None], {}, {},
                   problems=problems)


def test_a_new_star_that_passes_is_new(tmp_path, monkeypatch):
    monkeypatch.setattr(candidates, "make_dossier", lambda row, known: dossier([]))
    monkeypatch.setattr(candidates, "write_dossier", lambda d, out: out / "TIC42")
    assert candidates.candidate_folder(ROW, [], tmp_path) == (42, "new", tmp_path / "TIC42")


def test_a_new_star_that_fails_the_vetting_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(candidates, "make_dossier", lambda row, known: dossier(["too big"]))
    monkeypatch.setattr(candidates, "write_dossier", lambda d, out: out / "TIC42")
    assert candidates.candidate_folder(ROW, [], tmp_path) == (42, "fails", tmp_path / "TIC42")
