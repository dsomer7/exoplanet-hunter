"""Downloading light curves, with a local cache so each one is downloaded only once."""

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import lightkurve as lk

CACHE_DIR = Path("data")

@dataclass(frozen=True)
class Mission:
    """How to ask the archive for one telescope's light curves."""
    
    name: str       # as the archive calls it
    author: str     # the pipeline that made the light curves
    exptime: int    # seconds per measurement
    unit: str       # what an observing block is called: "sector" or "quarter"
    letter: str     # its letter in cache file names
    

TESS = Mission(name="TESS", author="SPOC", exptime=120, unit="sector", letter="s")
KEPLER = Mission(name="Kepler", author="Kepler", exptime=1800, unit="quarter", letter="q")
# Light curves made by the same pipeline from the full-frame images: up to 160,000 stars a sector,
# every 30 minutes (years 1-2), 10 minutes (years 3-4) or 200 seconds (from year 5). 0: any.
TESS_FFI = Mission(name="TESS", author="TESS-SPOC", exptime=0, unit="sector", letter="f")
MISSIONS = {"tess": TESS, "kepler": KEPLER, "tess-ffi": TESS_FFI}


def slug(target: str) -> str:
    """A name for files: "WASP-121" becomes "wasp-121", "TIC 22529346" becomes "tic-22529346"."""
    return target.strip().lower().replace(" ", "-")


def cache_path(target: str, sector: int, cache_dir: Path = CACHE_DIR, mission: Mission = TESS) -> Path:
    """Where the light curve of 'target' in 'sector' is kept, e.g. data/wasp-121_s07.fits
    or, for Kepler's quarters, data/kepler-10_q03.fits"""
    return cache_dir / f"{slug(target)}_{mission.letter}{sector:02d}.fits"


def load_lightcurve(
    target: str, sector: int, cache_dir: Path = CACHE_DIR, mission: Mission = TESS,
    quality_bitmask: str = "default",
) -> lk.LightCurve:
    """The light curve of 'target' in 'sector' (a quarter, for Kepler), downloaded on first use.
    `quality_bitmask="none"` keeps the measurements the default drops, with their flags."""
    path = cache_path(target, sector, cache_dir, mission)
    if not path.exists():
        which = {mission.unit: sector}
        if mission.exptime:
            which["exptime"] = mission.exptime
        results = lk.search_lightcurve(target, mission=mission.name, author=mission.author, **which)
        if len(results) == 0:
            raise LookupError(f"no {mission.name} light curve of {target!r} in {mission.unit} {sector}")

        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            downloaded = results[0].download(download_dir=tmp)
            shutil.copy(downloaded.meta["FILENAME"], path)

    return lk.read(path, quality_bitmask=quality_bitmask)


def load_pixels(target: str, sector: int, cache_dir: Path = CACHE_DIR) -> lk.TessTargetPixelFile:
    """The TESS 2-minute target pixel file of 'target' in 'sector', downloaded on first use."""
    path = cache_path(target, sector, cache_dir).with_suffix(".tp.fits")
    if not path.exists():
        results = lk.search_targetpixelfile(
            target, mission="TESS", author="SPOC", exptime=120, sector=sector
        )
        if len(results) == 0:
            raise LookupError(f"no TESS 2-minute pixel file of {target!r} in sector {sector}")
        
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            downloaded = results[0].download(download_dir=tmp)
            shutil.copy(downloaded.path, path)
            
    return lk.read(path)


def load_sectors(
    target: str, sectors: list[int], cache_dir: Path = CACHE_DIR, mission: Mission = TESS
) -> lk.LightCurve:
    """Several sectors (or quarters) of 'target', each normalised on its own, stitched into one
    light curve"""
    lcs = [load_lightcurve(target, sector, cache_dir, mission).remove_nans() for sector in sectors]
    return lk.LightCurveCollection(lcs).stitch()


def available_sectors(target: str, mission: Mission = TESS) -> list[int]:
    """Every sector (or quarter) with a light curve of 'target', in order."""
    which = {"exptime": mission.exptime} if mission.exptime else {}
    results = lk.search_lightcurve(target, mission=mission.name, author=mission.author, **which)
    if len(results) == 0:
        return []
    # The archive names them like "TESS Sector 07" or "Kepler Quarter 03".
    return sorted({int(name.split()[-1]) for name in results.table["mission"]})