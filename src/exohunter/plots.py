"""Plots we draw again and again."""

import lightkurve as lk
import numpy as np
from lightkurve.periodogram import BoxLeastSquaresPeriodogram
from matplotlib.axes import Axes
from astropy.table import Table

from exohunter.fit import Fit, fit_duration_hours, model
from exohunter.search import Candidate
from exohunter.pixels import Neighbour
from exohunter.world import HABITABLE_INNER, HABITABLE_OUTER, World


def plot_folded(ax: Axes, folded: lk.FoldedLightCurve, title: str, bin_minutes: float = 20) -> None:
    """Every measurement in grey and averages over `bin_minutes` in red,
    against hours from the middle of the transit."""
    binned = folded.bin(time_bin_size=bin_minutes / 60 / 24)
    ax.plot(folded.time.value * 24, folded.flux.value, ".", color="grey", markersize=1, alpha=0.5)
    ax.plot(binned.time.value * 24, binned.flux.value, "o", color="red", markersize=4)
    ax.set_xlabel("Hours from the middle of the transit")
    ax.set_ylabel("Normalized Flux")
    ax.set_title(title)
    

def plot_periodogram(ax: Axes, pg: BoxLeastSquaresPeriodogram, period: float, title: str) -> None:
    """The BLS power at every trial period, with the best period and its aliases marked."""
    periods = pg.period.value
    ax.plot(periods, pg.power.value, color="black", linewidth=0.7)
    ax.axvline(period, color="red", alpha=0.4, linewidth=4, zorder=0, label=f"P = {period:.4f} d")
    for factor in (1 / 3, 1 / 2, 2, 3):
        ax.axvline(period * factor, color="red", linestyle=":", zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(periods[0], periods[-1])
    ticks = [t for t in (0.5, 1, 2, 3, 5, 10, 20, 50, 100) if periods[0] <= t <= periods[-1]]
    ax.set_xticks(ticks, labels=[f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Period [days]")
    ax.set_ylabel("BLS power")
    ax.legend(loc="upper left")
    ax.set_title(title)


def plot_recovery(
    ax: Axes,
    fractions: np.ndarray,
    snr: np.ndarray,
    periods: list[float],
    radii_earth: list[float],
    title: str,
) -> None:
    """A grid of recovery fractions (radius against period), with the expected SNR in each cell."""
    ax.imshow(fractions, origin="lower", cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for i in range(len(radii_earth)):
        for j in range(len(periods)):
            colour = "black" if fractions[i, j] > 0.5 else "white"
            text = f"{fractions[i, j]:.0%}\nSNR {snr[i, j]:.0f}"
            ax.text(j, i, text, ha="center", va="center", color=colour, fontsize=9)
    ax.set_xticks(range(len(periods)), labels=[f"{p:g}" for p in periods])
    ax.set_yticks(range(len(radii_earth)), labels=[f"{r:g}" for r in radii_earth])
    ax.set_xlabel("Period [days]")
    ax.set_ylabel("Planet radius [Earth radii]")
    ax.set_title(title)
    

def plot_red_noise(ax: Axes, flat: lk.LightCurve, title: str) -> None:
    """How the scatter of averages shrinks with averaging time, against the 1/sqrt(N) law."""
    minutes = np.array([2, 6, 10, 20, 30, 60, 120, 240, 480])
    scatter = [np.std(flat.bin(time_bin_size=m / 1440).remove_nans().flux.value) for m in minutes]
    white = scatter[0] / np.sqrt(minutes / minutes[0])
    ax.loglog(minutes, np.array(scatter) * 1e6, "o-", label="measured")
    ax.loglog(minutes, white * 1e6, "--", color="grey", label="white noise: 1/sqrt(N)")
    ax.set_xticks(minutes, labels=[f"{m:g}" for m in minutes])
    low, high = white[-1] * 1e6, scatter[0] * 1e6
    ppm = [p for p in (20, 50, 100, 200, 500, 1000, 2000) if low <= p <= high]
    ax.set_yticks(ppm, labels=[f"{p:g}" for p in ppm])
    ax.minorticks_off()
    ax.set_xlabel("Averaging time [minutes]")
    ax.set_ylabel("Scatter of the averages [ppm]")
    ax.legend()
    ax.set_title(title)


def plot_snr_comparison(
    ax: Axes,
    periods: list[float],
    bls_snr: list[float],
    red_snr: list[float],
    passed: list[bool],
    threshold: float,
    title: str,
) -> None:
    """For each candidate: the SNR BLS reported (hollow) and the red-noise SNR (filled),
    green if it passed vetting and red if not."""
    for period, bls, red, ok in zip(periods, bls_snr, red_snr, passed):
        colour = "green" if ok else "red"
        ax.plot([period, period], [bls, red], color=colour, alpha=0.5)
        ax.plot(period, bls, "o", markerfacecolor="none", markeredgecolor=colour, markersize=9)
        ax.plot(period, red, "o", color=colour, markersize=9)
    ax.axhline(threshold, color="orange", linestyle="--", label=f"threshold {threshold}")
    ax.set_ylim(0, None)
    ax.set_xlabel("Period [days]")
    ax.set_ylabel("SNR: BLS (hollow), red-noise (filled)")
    ax.legend()
    ax.set_title(title)
    
    
def plot_odd_even(ax: Axes, flat: lk.LightCurve, candidate: Candidate, title: str) -> None:
    """The odd and the even transits, folded separately and averaged over 20 minutes."""
    period, t0 = candidate.period, candidate.transit_time
    for name, middle, colour in (("even", t0, "tab:blue"), ("odd", t0 + period, "tab:orange")):
        folded = flat.fold(period=2 * period, epoch_time=middle)
        near = folded[np.abs(folded.time.value) < 3 * candidate.duration]
        binned = near.bin(time_bin_size=20 / 1440)
        ax.plot(binned.time.value * 24, binned.flux.value, "o-", color=colour, markersize=4, label=name)
    ax.set_xlabel("Hours from the middle of the transit")
    ax.set_ylabel("Normalized flux")
    ax.legend()
    ax.set_title(title)


def plot_secondary(ax: Axes, flat: lk.LightCurve, candidate: Candidate, limit: float, title: str) -> None:
    """The light half an orbit after the transit, averaged over 30 minutes, with the deepest
    secondary eclipse a planet could make."""
    middle = candidate.transit_time + candidate.period / 2
    folded = flat.fold(period=candidate.period, epoch_time=middle)
    near = folded[np.abs(folded.time.value) < 4 * candidate.duration]
    binned = near.bin(time_bin_size=30 / 1440)
    ax.plot(near.time.value * 24, near.flux.value, ".", color="grey", markersize=1, alpha=0.3)
    ax.plot(binned.time.value * 24, binned.flux.value, "o", color="red", markersize=4)
    ax.axhline(1 - limit, color="green", linestyle="--", label="deepest a planet could make")
    half = max(4 * np.std(binned.flux.value), 2 * limit)
    ax.set_ylim(1 - half, 1 + half / 2)
    ax.set_xlabel("Hours from half an orbit after the transit")
    ax.set_ylabel("Normalized flux")
    ax.legend(loc="lower left")
    ax.set_title(title)
    
    
def plot_pixels(ax: Axes, image: np.ndarray, tpf: lk.TessTargetPixelFile, stars: list[Neighbour],
                source: tuple[float, float] | None, title: str) -> None:
    """A pixel image with the pipeline's aperture (white), catalogue stars (red circles, bigger
    for brighter) and, if given, where the dip comes from (yellow cross)."""
    ax.imshow(image, origin="lower", cmap="viridis")
    ax.contour(tpf.pipeline_mask, levels=[0.5], colors="white", linewidths=1)
    for star in stars:
        ax.scatter(star.x, star.y, s=12 * (17 - star.tess_mag), facecolor="none", edgecolor="red")
    if source is not None:
        ax.plot(*source, "x", color="yellow", markersize=12, markeredgewidth=2)
    ax.set_xlim(-0.5, image.shape[1] - 0.5)
    ax.set_ylim(-0.5, image.shape[0] - 0.5)
    ax.set_xlabel("Pixel column")
    ax.set_ylabel("Pixel row")
    ax.set_title(title)
    
    
def plot_fit(ax: Axes, flat: lk.LightCurve, fit: Fit, title: str) -> None:
    """The folded transit (grey dots, red 10-minute averages), the fitted model (black), and
    below it the averaged residuals: data minus model."""
    period, t0 = fit.values["period"], fit.values["transit_time"]
    folded = flat.fold(period=period, epoch_time=t0)
    hours = folded.time.value * 24
    window = np.abs(hours) < 3 * fit_duration_hours(fit)
    folded, hours = folded[window], hours[window]
    binned = folded.bin(time_bin_size=10 / 1440)

    curve_hours = np.linspace(hours.min(), hours.max(), 1000)
    curve = model(t0 + curve_hours / 24, fit.params, fit.exposure)
    depth = 1 - curve.min()
    below = 1 - 1.6 * depth  # where the residuals are drawn

    ax.plot(hours, folded.flux.value, ".", color="grey", markersize=1, alpha=0.3)
    ax.plot(binned.time.value * 24, binned.flux.value, "o", color="red", markersize=3)
    ax.plot(curve_hours, curve, color="black")
    residuals = binned.flux.value - model(t0 + binned.time.value, fit.params, fit.exposure)
    ax.plot(binned.time.value * 24, below + residuals, "o", color="tab:blue", markersize=3)
    ax.axhline(below, color="black", linewidth=0.5)
    spread = 4 * np.nanstd(residuals)
    ax.set_ylim(below - max(spread, 0.3 * depth), 1 + max(spread, 0.3 * depth))
    ax.set_xlabel("Hours from the middle of the transit")
    ax.ticklabel_format(axis="y", useOffset=False)
    ax.set_ylabel("Normalized flux (residuals below)")
    ax.set_title(title)
    
    
def plot_population(ax: Axes, archive: Table, worlds: list[World], x: str, title: str) -> None:
    """Every known planet found by its transits (grey) and ours (red stars), radius against
    `x`: "period" or "insolation"."""
    column = {"period": "pl_orbper", "insolation": "pl_insol"}[x]
    transiting = archive["discoverymethod"] == "Transit"
    known = archive[transiting & np.isfinite(archive[column]) & np.isfinite(archive["pl_rade"])]
    ax.scatter(known[column], known["pl_rade"], s=4, color="grey", alpha=0.4,
               label=f"{len(known)} transiting planets")
    for world in worlds:
        ax.plot(getattr(world, x), world.radius, "*", color="red", markersize=14,
                markeredgecolor="black")
        ax.annotate(world.name, (getattr(world, x), world.radius), xytext=(6, 4),
                    textcoords="offset points", fontsize=9)
    if x == "insolation":
        ax.axvspan(HABITABLE_OUTER, HABITABLE_INNER, color="green", alpha=0.15, label="habitable zone")
        ax.plot(1, 1, "o", color="tab:blue", markersize=8, label="Earth")
        ax.invert_xaxis()  # hot on the left, cold on the right
        ax.set_xlabel("Starlight received [Earth = 1]")
    else:
        ax.set_xlabel("Period [days]")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylabel("Radius [Earth radii]")
    ax.legend(loc="lower left" if x == "period" else "lower right")
    ax.set_title(title)