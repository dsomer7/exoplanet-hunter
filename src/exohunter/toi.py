"""The TESS Objects of Interest (TOI) catalogue, and how our candidates compare with it."""

import csv
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TOI_URL = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
TOI_PATH = Path("data/toi.csv")
MAX_AGE_DAYS = 30
# How a candidate's period may relate to a TOI's and still be the same signal: BLS can lock on to
# twice or half the period (or three times, or a third), as lesson 06 showed.
RELATIONS = {1: "same period", 2: "twice the period", 3: "three times the period",
             1 / 2: "half the period", 1 / 3: "a third of the period"}
TOLERANCE = 0.01  # 1%
# The TFOP working group's verdicts
DISPOSITIONS = {"CP": "confirmed planet", "KP": "known planet", "PC": "planet candidate",
                "APC": "ambiguous candidate", "FP": "false positive", "FA": "false alarm",
                "": "no verdict"}


def load_tois(path: Path = TOI_PATH, max_age_days: float = MAX_AGE_DAYS) -> list[dict]:
    """Every TOI, one dict per row. Downloaded from ExoFOP again when the copy is too old."""
    age_days = (time.time() - path.stat().st_mtime) / 86400 if path.exists() else float("inf")
    if age_days > max_age_days:
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TOI_URL, path)
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def tois_by_star(tois: list[dict], sector: int) -> dict[int, list[dict]]:
    """The TOIs that TESS saw in `sector`, grouped by star."""
    stars: dict[int, list[dict]] = {}
    for toi in tois:
        if str(sector) in toi["Sectors"].split(","):
            stars.setdefault(int(toi["TIC ID"]), []).append(toi)
    return stars


def relation(period: float, toi_period: float) -> str | None:
    """How `period` relates to `toi_period`, if it's the same signal; None if it isn't."""
    if toi_period <= 0:
        return None  # a single transit: the TOI has no period
    for ratio, name in RELATIONS.items():
        if abs(period / toi_period - ratio) < TOLERANCE * ratio:
            return name
    return None


@dataclass
class Match:
    """A TOI on a star we searched, and the candidate that found it (if any)."""

    toi: dict
    row: dict | None  # our candidate's row in the results table
    how: str | None  # "same period", "twice the period", ...

    @property
    def found(self) -> bool:
        return self.row is not None

    @property
    def passed(self) -> bool:
        return self.found and self.row["passes"] == "True"


def match_tois(rows: list[dict], stars: dict[int, list[dict]]) -> list[Match]:
    """For every TOI on a star in the table (that didn't fail), the first candidate with a
    related period. A candidate that passed vetting is preferred."""
    matches = []
    searched = {int(r["tic"]) for r in rows if not r["error"]}
    for tic in sorted(searched & stars.keys()):
        candidates = [r for r in rows if int(r["tic"]) == tic and r["number"] != "0"]
        candidates.sort(key=lambda r: r["passes"] != "True")  # passing ones first
        for toi in stars[tic]:
            toi_period = float(toi["Period (days)"] or 0)
            match = Match(toi, None, None)
            for r in candidates:
                how = relation(float(r["period"]), toi_period)
                if how is not None:
                    match = Match(toi, r, how)
                    break
            matches.append(match)
    return matches


def new_candidates(rows: list[dict], stars: dict[int, list[dict]]) -> list[dict]:
    """Candidates that passed vetting and aren't any TOI of their star, best first."""
    new = []
    for r in rows:
        if r["passes"] != "True":
            continue
        tois = stars.get(int(r["tic"]), [])
        if not any(relation(float(r["period"]), float(t["Period (days)"] or 0)) for t in tois):
            new.append(r)
    return sorted(new, key=lambda r: -float(r["red_noise_snr"]))


def why_missed(match: Match, rows: list[dict]) -> str:
    """A reason a TOI wasn't found, from what's known about it and its star."""
    toi_period = float(match.toi["Period (days)"] or 0)
    star = next(r for r in rows if int(r["tic"]) == int(match.toi["TIC ID"]))
    if toi_period <= 0:
        return "a single transit"
    baseline_days = 27.0 * 0.9  # a sector, less the gap in the middle
    if toi_period > baseline_days / 2:
        return "period too long for one sector"
    # The SNR one sector could give: depth over the noise of an average as long as the transit,
    # times the square root of the number of transits.
    depth = float(match.toi["Depth (ppm)"] or 0)
    points_per_transit = float(match.toi["Duration (hours)"] or 1) * 30  # 2-minute cadence
    transits = baseline_days / toi_period
    noise = float(star["noise_ppm"]) / points_per_transit**0.5
    if depth / noise * transits**0.5 < 7:
        return "too shallow for one sector"
    return "other"


def summary(rows: list[dict], matches: list[Match], new: list[dict]) -> list[str]:
    """The comparison, as lines for the terminal."""
    stars = {r["tic"] for r in rows}
    lines = [f"{len(stars)} stars searched ({sum(bool(r['error']) for r in rows)} failed), "
             f"{len({m.toi['TIC ID'] for m in matches})} with TOIs, {len(matches)} TOIs", ""]
    lines.append(f"{'TFOPWG verdict':<22}{'TOIs':>6}{'found':>7}{'passed':>8}")
    by_verdict = Counter(m.toi["TFOPWG Disposition"] for m in matches)
    for code, count in by_verdict.most_common():
        these = [m for m in matches if m.toi["TFOPWG Disposition"] == code]
        lines.append(f"{DISPOSITIONS.get(code, code) + ' (' + code + ')':<22}{count:>6}"
                     f"{sum(m.found for m in these):>7}{sum(m.passed for m in these):>8}")
    how = Counter(m.how for m in matches if m.found)
    lines += ["", "Found at: " + ", ".join(f"{name} {n}" for name, n in how.most_common())]
    missed = Counter(why_missed(m, rows) for m in matches if not m.found)
    lines += ["Missed: " + ", ".join(f"{reason} {n}" for reason, n in missed.most_common())]
    lines += ["", f"Passing vetting, not a TOI: {len(new)} candidates on {len({r['tic'] for r in new})} stars"]
    return lines
