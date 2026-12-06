"""The NASA Exoplanet Archive: every confirmed planet, kept in a local copy."""

import time
from pathlib import Path

from astropy.table import Table
from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive

ARCHIVE_PATH = Path("data/archive.csv")
COLUMNS = "pl_name,hostname,pl_orbper,pl_rade,pl_orbsmax,pl_insol,pl_eqt,discoverymethod"
MAX_AGE_DAYS = 30
# Planets the archive lists under another name.
ARCHIVE_NAMES = {"HD 21749 b": "GJ 143 b"}


def load_archive(path: Path = ARCHIVE_PATH, max_age_days: float = MAX_AGE_DAYS) -> Table:
    """The archive's Planetary Systems Composite Parameters table: one row per planet.
    Downloaded again when the local copy is more than `max_age_days` old."""
    age_days = (time.time() - path.stat().st_mtime) / 86400 if path.exists() else float("inf")
    if age_days > max_age_days:
        table = NasaExoplanetArchive.query_criteria(table="pscomppars", select=COLUMNS)
        path.parent.mkdir(parents=True, exist_ok=True)
        table.write(path, format="csv", overwrite=True)
    return Table.read(path, format="csv")


def archive_row(archive: Table, name: str):
    """The archive's row for a planet, or None if it isn't there."""
    rows = archive[archive["pl_name"] == ARCHIVE_NAMES.get(name, name)]
    return rows[0] if len(rows) else None
