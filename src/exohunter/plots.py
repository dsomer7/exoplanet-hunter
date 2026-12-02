"""Plots we draw again and again."""

import lightkurve as lk
from lightkurve.periodogram import BoxLeastSquaresPeriodogram
from matplotlib.axes import Axes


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