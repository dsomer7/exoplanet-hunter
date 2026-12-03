from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from exohunter.data import load_pixels, load_sectors
from exohunter.pixels import PIXEL_ARCSEC, centroid_shift, depth_if_on, difference_image, neighbours
from exohunter.plots import plot_pixels
from exohunter.search import find_planets

SYSTEMS = [
    ("TIC 141227133", 35),  # TOI-617
    ("TIC 446549905", 27),  # TOI-1110
    ("WASP-121", 7),
]
WINDOW = 1.0  # days
SIGNIFICANT = 3.0


def main() -> None:
    fig, axes = plt.subplots(len(SYSTEMS), 2, figsize=(12, 5.5 * len(SYSTEMS)))

    for row, (target, sector) in zip(axes, SYSTEMS):
        lc = load_sectors(target, [sector])
        found, _ = find_planets(lc, WINDOW, max_planets=1)
        candidate = found[0]
        tpf = load_pixels(target, sector)
        shift = centroid_shift(tpf, candidate)
        offset, error = shift.offset_arcsec
        print(f"{target}, sector {sector}: P = {candidate.period:.4f} d, "
              f"{shift.depth * 1e6:.0f} ppm deep in the aperture ({shift.transits} transits)")
        print(f"  the centre of the light moved ({shift.dx * 1000:+.2f}, {shift.dy * 1000:+.2f}) "
              f"+- ({shift.error_x * 1000:.2f}, {shift.error_y * 1000:.2f}) millipixels: "
              f"{shift.sigma:.1f} sigma")

        stars = neighbours(tpf)
        on_target = shift.sigma < SIGNIFICANT
        if on_target:
            print(f"  no significant shift: the dip is within {3 * error:.1f} arcsec of the centre "
                  "of the light")
        else:
            print(f"  the dip comes from {offset:.1f} +- {error:.1f} arcsec away. Nearest stars:")
            sx, sy = shift.source
            me = next(s for s in stars if s.tic == int(lc.meta["TICID"]))
            for star in sorted(stars, key=lambda s: np.hypot(s.x - sx, s.y - sy))[:3]:
                away = np.hypot(star.x - sx, star.y - sy) * PIXEL_ARCSEC
                needed = depth_if_on(star, me, shift.depth)
                label = "(the target)" if star is me else f"would need a {needed:.1%} eclipse"
                print(f"    TIC {star.tic:<10d} Tmag {star.tess_mag:5.2f}  {away:5.1f} arcsec "
                      f"from the source  {label}")

        out_image, lost = difference_image(tpf, candidate)
        source = None if on_target else shift.source
        plot_pixels(row[0], out_image, tpf, stars, source, f"{target}, sector {sector}: image")
        plot_pixels(row[1], lost, tpf, stars, source, f"{target}: light lost in transit")

    fig.suptitle("Looking at the pixels")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/12-pixels.png", dpi=150)
    print("Saved plots/12-pixels.png")