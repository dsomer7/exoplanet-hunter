"""Looking at the pixels: where on the sky does the light go missing?"""

from dataclasses import dataclass
from pathlib import Path

import lightkurve as lk
import numpy as np
from astropy.coordinates import SkyCoord
from astroquery.mast import Catalogs

from exohunter.events import Event
from exohunter.search import Candidate

PIXEL_ARCSEC = 21.0  # the width of a TESS pixel on the sky
CUTOUT_DIR = Path("data/tesscut")


@dataclass(frozen=True)
class Neighbour:
    """A star from the TESS Input Catalog, near the target."""

    tic: int
    tess_mag: float
    x: float  # pixel column in the target pixel file
    y: float  # pixel row


@dataclass(frozen=True)
class Shift:
    """How the centre of the light moved during the transits, and where that puts the source."""

    x: float  # the centre of the light just outside the transits, in pixels (column, row)
    y: float
    dx: float  # the mean shift during the transits, in pixels
    dy: float
    error_x: float  # uncertainty of the mean shift
    error_y: float
    depth: float  # the depth in the aperture's own light curve
    transits: int

    @property
    def sigma(self) -> float:
        """How significant the shift is, in uncertainties."""
        return float(np.hypot(self.dx / self.error_x, self.dy / self.error_y))

    @property
    def lever(self) -> float:
        """How many times further the source is from the centre than the centre moved."""
        return (1 - self.depth) / self.depth

    @property
    def source(self) -> tuple[float, float]:
        """Where the dip comes from, in pixels, if all the source's light is in the aperture."""
        return self.x - self.dx * self.lever, self.y - self.dy * self.lever

    @property
    def offset_arcsec(self) -> tuple[float, float]:
        """How far the source is from the centre of the light, and its uncertainty, in arcseconds."""
        offset = np.hypot(self.dx, self.dy) * self.lever * PIXEL_ARCSEC
        error = np.hypot(self.error_x, self.error_y) * self.lever * PIXEL_ARCSEC
        return float(offset), float(error)


def aperture_photometry(tpf: lk.TessTargetPixelFile) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The total light in the pipeline's aperture, and its centre (column, row), at every time.
    A TESScut cutout has no aperture: then the pixels well above the background around the
    middle one. Nor has its background been taken away, as the pipeline's files have: then the
    median of the pixels outside the aperture, frame by frame, is the sky's glow, and is
    taken away from every pixel."""
    rows, cols = np.indices(tpf.shape[1:])
    flux = tpf.flux.value
    mask = tpf.pipeline_mask
    if not mask.any():
        mask = tpf.create_threshold_mask(threshold=3, reference_pixel="center")
        sky = np.nanmedian(flux[:, ~mask], axis=1)
        flux = flux - sky[:, None, None]
    light = np.where(mask, flux, 0)  # zero outside the aperture
    total = light.sum(axis=(1, 2))
    x = (light * cols).sum(axis=(1, 2)) / total
    y = (light * rows).sum(axis=(1, 2)) / total
    return total, x, y


def in_and_out(time: np.ndarray, candidate: Candidate) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Epoch numbers, and which times are in the middle half of a transit, or just outside one
    (between one and two durations from its middle)."""
    epochs = np.round((time - candidate.transit_time) / candidate.period)
    since = np.abs(time - (candidate.transit_time + epochs * candidate.period))
    inside = since < candidate.duration / 4
    outside = (since > candidate.duration) & (since < 2 * candidate.duration)
    return epochs, inside, outside


def centroid_shift(tpf: lk.TessTargetPixelFile, candidate: Candidate) -> Shift:
    """Measure the shift transit by transit, each against the light just before and after it.
    The scatter between transits gives the uncertainty."""
    total, x, y = aperture_photometry(tpf)
    good = np.isfinite(total)
    epochs, inside, outside = in_and_out(tpf.time.value, candidate)

    centres, shifts, depths = [], [], []
    for epoch in np.unique(epochs[inside & good]):
        i = inside & good & (epochs == epoch)
        o = outside & good & (epochs == epoch)
        if i.sum() < 5 or o.sum() < 5:
            continue
        centres.append([x[o].mean(), y[o].mean()])
        shifts.append([x[i].mean() - x[o].mean(), y[i].mean() - y[o].mean()])
        depths.append(1 - total[i].mean() / total[o].mean())

    centre = np.mean(centres, axis=0).tolist()
    mean = np.mean(shifts, axis=0).tolist()
    error = (np.std(shifts, axis=0, ddof=1) / np.sqrt(len(shifts))).tolist()
    return Shift(*centre, *mean, *error, float(np.mean(depths)), len(shifts))



def cutout(tic: int, sector: int, cache_dir: Path = CUTOUT_DIR) -> lk.TessTargetPixelFile:
    """An 11 × 11 pixel TESScut cutout around the star in `sector`, kept in a folder of its own:
    TESScut names each download after the second it started, so two stars fetched at the same
    moment into one folder would write the same file, and break each other."""
    return lk.search_tesscut(f"TIC {tic}", sector=sector).download(
        cutout_size=11, download_dir=str(cache_dir / str(tic)))


def event_shift(tpf: lk.TessTargetPixelFile, event: Event) -> Shift:
    """The shift during one event, against the light just before and after it. One event has no
    scatter between transits to give the uncertainty, so it comes from how much the centre of
    the light wanders on its own: the scatter of its means over stretches as long as the
    middle half of the event, everywhere else in the data."""
    total, x, y = aperture_photometry(tpf)
    time = tpf.time.value
    good = np.isfinite(total) & np.isfinite(x) & np.isfinite(y)
    since = np.abs(time - event.time)
    inside = good & (since < event.duration / 4)
    outside = good & (since > event.duration) & (since < 2 * event.duration)
    if inside.sum() < 3 or outside.sum() < 3:
        raise ValueError(f"not enough pixel data around the event at {event.time:.2f}")

    # The wander: means over half-duration stretches away from the event.
    elsewhere = good & (since > 2 * event.duration)
    bins = np.floor((time[elsewhere] - time[0]) / (event.duration / 2)).astype(int)
    counts = np.bincount(bins)
    full = counts >= max(2, 0.5 * inside.sum())
    scatter = []
    for centre in (x[elsewhere], y[elsewhere]):
        means = np.bincount(bins, weights=centre)[full] / counts[full]
        scatter.append(1.4826 * np.median(np.abs(means - np.median(means))))
    # The in-event mean has the wander of one stretch; the mean outside, of four (two durations).
    error = [s * np.sqrt(1 + 1 / 4) for s in scatter]

    return Shift(float(x[outside].mean()), float(y[outside].mean()),
                 float(x[inside].mean() - x[outside].mean()), float(y[inside].mean() - y[outside].mean()),
                 *error, float(1 - total[inside].mean() / total[outside].mean()), 1)


def difference_image(tpf: lk.TessTargetPixelFile, candidate: Candidate) -> tuple[np.ndarray, np.ndarray]:
    """The mean image just outside the transits, and how much light each pixel lost in them."""
    epochs, inside, outside = in_and_out(tpf.time.value, candidate)
    flux = tpf.flux.value
    good = np.all(np.isfinite(flux), axis=(1, 2))
    out_image = flux[outside & good].mean(axis=0)
    return out_image, out_image - flux[inside & good].mean(axis=0)


def neighbours(tpf: lk.TessTargetPixelFile, radius_pixels: float = 8,
               faintest: float = 16) -> list[Neighbour]:
    """Stars of the TESS Input Catalog around the target, brightest first, with their
    positions in the pixel file."""
    centre = SkyCoord(tpf.ra, tpf.dec, unit="deg")
    stars = Catalogs.query_region(centre, radius=radius_pixels * PIXEL_ARCSEC / 3600, catalog="TIC")
    stars = stars[stars["Tmag"] < faintest]
    stars.sort("Tmag")
    x, y = tpf.wcs.world_to_pixel(SkyCoord(stars["ra"], stars["dec"], unit="deg"))
    return [Neighbour(int(s["ID"]), float(s["Tmag"]), float(px), float(py))
            for s, px, py in zip(stars, x, y)]


def depth_if_on(star: Neighbour, target: Neighbour, depth: float) -> float:
    """How deep an eclipse on `star` would have to be to make the dip we see, if all the light
    in the aperture came from `target` (a lower limit: other light dilutes it further)."""
    return depth * 10 ** (0.4 * (star.tess_mag - target.tess_mag))
