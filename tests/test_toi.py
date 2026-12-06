from exohunter.search import Candidate
from exohunter.synthetic import box_model, fake_lightcurve
from exohunter.toi import match_tois, new_candidates, relation, tois_by_star
from exohunter.vet import snr_without_deepest


def test_periods_that_are_the_same_signal():
    assert relation(3.01, 3.0) == "same period"
    assert relation(6.0, 3.0) == "twice the period"
    assert relation(1.5, 3.0) == "half the period"
    assert relation(3.2, 3.0) is None  # 7% off: something else
    assert relation(3.0, 0.0) is None  # a single-transit TOI has no period


TOIS = [
    {"TIC ID": "1", "TOI": "100.01", "Sectors": "9,10", "Period (days)": "3.0", "TFOPWG Disposition": "CP"},
    {"TIC ID": "1", "TOI": "100.02", "Sectors": "9,10", "Period (days)": "20.0", "TFOPWG Disposition": "PC"},
    {"TIC ID": "2", "TOI": "200.01", "Sectors": "11", "Period (days)": "5.0", "TFOPWG Disposition": "PC"},
]


def row(tic, number, period=None, passes=None, error=""):
    return {"tic": str(tic), "number": str(number), "period": "" if period is None else str(period),
            "passes": str(passes) if passes is not None else "", "red_noise_snr": "10", "error": error}


def test_tois_of_a_sector():
    stars = tois_by_star(TOIS, 10)
    assert list(stars) == [1]  # TOI-200 wasn't seen in sector 10
    assert [t["TOI"] for t in stars[1]] == ["100.01", "100.02"]


def test_matching_candidates_with_tois():
    rows = [row(1, 1, 6.02, True), row(1, 2, 7.7, True), row(3, 1, 2.5, True), row(4, 0)]
    stars = tois_by_star(TOIS, 10)
    matches = match_tois(rows, stars)
    assert [(m.toi["TOI"], m.how, m.passed) for m in matches] == [
        ("100.01", "twice the period", True),  # found, at twice its period
        ("100.02", None, False),  # 20 days: not found
    ]
    # Candidates that pass and aren't a TOI: star 1's 7.7 days, and star 3's.
    assert [(r["tic"], r["period"]) for r in new_candidates(rows, stars)] == [("1", "7.7"), ("3", "2.5")]


def one_dip(lc, time, depth=0.005, duration=0.1):
    """A copy of `lc` with a single box-shaped dip at `time`."""
    dipped = lc.copy()
    dipped.flux = lc.flux * box_model(lc.time.value, 1000.0, time, depth, duration)
    return dipped


def test_one_dip_is_not_a_series():
    star = fake_lightcurve(depth=0.0, noise=0.001)  # no planet: just noise
    candidate = Candidate(period=10.0, transit_time=5.0, duration=0.1, depth=0.005, snr=20)
    single = one_dip(star, 5.0)
    assert snr_without_deepest(single, candidate) < 3  # nothing at 15 and 25
    three = one_dip(one_dip(single, 15.0), 25.0)
    assert snr_without_deepest(three, candidate) > 10  # the other two show it too
