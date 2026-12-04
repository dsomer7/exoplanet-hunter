"""Is it new? Every catalogue of known planets, candidates and eclipsing binaries, by star."""

import csv
import http.client
import logging
import shutil
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from exohunter.events import Event
from exohunter.toi import TOI_PATH, TOI_URL, relation

log = logging.getLogger(__name__)

BJD = 2457000.0  # TESS times (BTJD) are BJD minus this
MAX_AGE_DAYS = 30
DOWNLOAD_TIMEOUT = 120  # seconds without an answer before giving up
ARCHIVE_QUERY = ("select pl_name,tic_id,pl_orbper,pl_tranmid from pscomppars "
                 "where tic_id is not null")
# name: (where it comes from, where it's kept, the columns we need)
CATALOGUES = {
    "tois": (TOI_URL, TOI_PATH, ["TIC ID", "TOI", "TFOPWG Disposition", "Period (days)", "Epoch (BJD)"]),
    "ctoi": ("https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv",
             Path("data/ctoi.csv"), ["TIC ID", "CTOI", "Period (days)", "Transit Epoch (BJD)"]),
    "ebs": ("https://archive.stsci.edu/hlsps/tess-ebs/hlsp_tess-ebs_tess_lcf-ffi_s0001-s0026_tess_v1.0_cat.csv",
            Path("data/tess-ebs.csv"), ["tess_id", "period", "bjd0"]),
    "planets": ("https://exoplanetarchive.ipac.caltech.edu/TAP/sync?format=csv&query="
                + urllib.parse.quote(ARCHIVE_QUERY),
                Path("data/planets-tic.csv"), ["pl_name", "tic_id", "pl_orbper", "pl_tranmid"]),
}
KINDS = {"CP": "planet", "KP": "planet", "FP": "false positive", "FA": "false positive"}


def load_catalogue(name: str, path: Path | None = None, max_age_days: float = MAX_AGE_DAYS) -> list[dict]:
    """One of `CATALOGUES`, one dict per row, downloaded again when the copy is too old. If the
    download fails, an older copy is better than none. The download goes to a `.part` file, and
    takes the copy's place only once it's complete: a cut-off download leaves the old copy alone."""
    url, default_path, columns = CATALOGUES[name]
    path = path or default_path
    age_days = (time.time() - path.stat().st_mtime) / 86400 if path.exists() else float("inf")
    if age_days > max_age_days:
        partial = path.with_suffix(".part")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT) as response, open(partial, "wb") as file:
                shutil.copyfileobj(response, file)
            partial.replace(path)
        except (OSError, http.client.HTTPException) as error:  # incl. a cut-off download
            if not path.exists():
                raise
            log.warning("%s: download failed (%s): using the copy from %.0f days ago",
                        name, error, age_days)
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    missing = [c for c in columns if rows and c not in rows[0]]
    if missing:
        raise ValueError(f"catalogue {name} ({path}) has no columns {', '.join(missing)}: has it changed?")
    return rows


@dataclass(frozen=True)
class Known:
    """A signal someone has already listed on a star."""

    source: str  # "TOI", "CTOI", "TESS EB catalogue", "Exoplanet Archive"
    name: str
    kind: str  # "planet", "candidate", "false positive" or "binary"
    period: float | None  # days; None when unknown (a single transit)
    epoch: float | None  # the middle of one transit (or eclipse), BTJD


def number(text: str) -> float | None:
    """A catalogue's number, or None for an empty cell (or 0, meaning "unknown")."""
    return float(text) if text not in ("", None) and float(text) != 0 else None


def btjd(text: str) -> float | None:
    """A BJD from a catalogue, as BTJD."""
    value = number(text)
    return None if value is None else value - BJD


def index_known(tois: list[dict], ctois: list[dict], ebs: list[dict],
                planets: list[dict]) -> dict[int, list[Known]]:
    """Everything known, by TIC number."""
    known: dict[int, list[Known]] = {}

    def add(tic, signal: Known) -> None:
        known.setdefault(int(tic), []).append(signal)

    for t in tois:
        add(t["TIC ID"], Known("TOI", f"TOI-{t['TOI']}", KINDS.get(t["TFOPWG Disposition"], "candidate"),
                               number(t["Period (days)"]), btjd(t["Epoch (BJD)"])))
    for c in ctois:
        add(c["TIC ID"], Known("CTOI", f"CTOI {c['CTOI']}", "candidate",
                               number(c["Period (days)"]), btjd(c["Transit Epoch (BJD)"])))
    for e in ebs:  # this catalogue's times are already BTJD
        add(e["tess_id"], Known("TESS EB catalogue", f"TIC {e['tess_id']}", "binary",
                                number(e["period"]), number(e["bjd0"])))
    for p in planets:
        add(p["tic_id"].removeprefix("TIC "), Known("Exoplanet Archive", p["pl_name"], "planet",
                                                    number(p["pl_orbper"]), btjd(p["pl_tranmid"])))
    return known


def matches(known: Known, event_times: list[float], periods: list[float], duration: float) -> bool:
    """Is `known` the signal we found? Yes if one of its transits (or eclipses) falls within a
    duration of one of our events. Yes too if its period is one of our possible `periods`: a
    listed period a little off predicts transits further and further from the real ones, years
    later. Without a transit time, twice or half the period counts too (as in lesson 18)."""
    if known.epoch is not None:
        for t in event_times:
            if known.period is None:
                if abs(t - known.epoch) < duration:
                    return True
            else:
                cycles = np.round((t - known.epoch) / known.period)
                if abs(t - (known.epoch + cycles * known.period)) < duration:
                    return True
        return known.period is not None and any(relation(p, known.period) == "same period" for p in periods)
    return known.period is not None and any(relation(p, known.period) for p in periods)


def verdict(known: list[Known], events: list[Event], periods: list[float]) -> tuple[str, list[str]]:
    """"known", "binary" or "new" for a candidate made of `events` (one, or a pair) with
    possible `periods`, and warnings about the other signals on its star."""
    times = [e.time for e in events]
    duration = max(e.duration for e in events)
    warnings = []
    for k in known:
        if matches(k, times, periods, duration):
            return ("binary" if k.kind == "binary" else "known"), [f"{k.name} ({k.source}, {k.kind})"]
        warnings.append(f"the star has {k.name} ({k.source}, {k.kind}), at another time")
    return "new", warnings
