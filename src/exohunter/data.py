"""Downloading light curves, with a local cache so each one is downloaded only once."""

import shutil
import tempfile
from pathlib import Path

import lightkurve as lk

CACHE_DIR = Path("data")

def cache_path(target: str, sector: int, cache_dir: Path = CACHE_DIR) -> Path:
    """Where the light curve of 'target' in 'sector' is kept, e.g. data/wasp-121_s07.fits"""
    slug = target.strip().lower().replace(" ", "-")
    return cache_dir / f"{slug}_s{sector:02d}.fits"


def load_lightcurve(target: str, sector: int, cache_dir: Path = CACHE_DIR) -> lk.LightCurve:
    """The TESS 2-minute light curve of 'target' in 'sector', downloaded on first use."""
    path = cache_path(target, sector, cache_dir)
    if not path.exists():
        results = lk.search_lightcurve(
            target, mission="TESS", author="SPOC", exptime=120, sector=sector
        )
        if len(results) == 0:
            raise LookupError(f"no TESS 2-minute light curve of {target!r} in sector {sector}")
        
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            downloaded = results[0].download(download_dir=tmp)
            shutil.copy(downloaded.meta["FILENAME"], path)
            
    return lk.read(path)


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


def load_sectors(target: str, sectors: list[int], cache_dir: Path = CACHE_DIR) -> lk.LightCurve:
    """Several sectos of 'target', each normalised on its own, stitched into one light curve"""
    lcs = [load_lightcurve(target, sector, cache_dir).remove_nans() for sector in sectors]
    return lk.LightCurveCollection(lcs).stitch()