"""Looking at the pixels: where on the sky does the light go missing?"""

from dataclasses import dataclass

import lightkurve as lk
import numpy as np
from astropy.coordinates import SkyCoord
from astroquery.mast import Catalogs

from exohunter.search import Candidate

PIXEL_ARCSEC = 21.0  # the width of a TESS pixel on the sky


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
    """The total light in the pipeline's aperture, and its centre (column, row), at every time."""
    rows, cols = np.indices(tpf.shape[1:])
    light = np.where(tpf.pipeline_mask, tpf.flux.value, 0)  # zero outside the aperture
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