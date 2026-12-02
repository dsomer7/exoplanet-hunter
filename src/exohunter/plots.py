"""Plots we draw again and again."""

import lightkurve as lk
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