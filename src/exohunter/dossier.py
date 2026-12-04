"""The candidate file: everything someone else needs to judge a candidate, in one folder."""

from dataclasses import dataclass, field
from pathlib import Path

import lightkurve as lk
import matplotlib.pyplot as plt
import numpy as np

from exohunter.events import Event
from exohunter.follow import Orbit
from exohunter.pairs import period_from_duration
from exohunter.pixels import Shift

BJD = 2457000.0  # ExoFOP wants BJD; TESS times are BJD minus this
EARTHS_PER_SUN = 109.1  # the Sun's radius in Earth radii
# ExoFOP's bulk upload of planet parameters, copied on 2026-12-03 from
# https://exofop.ipac.caltech.edu/tess/templates/params_planet_YYYYMMDD_001.txt
# (a copy is in reference/exofop-params-template.txt). Fields separated by "|".
CTOI_COLUMNS = [
    "target", "flag", "disp", "discovery", "candname", "period", "period_unc", "epoch", "epoch_unc",
    "depth", "depth_unc", "duration", "duration_unc", "inc", "inc_unc", "imp", "imp_unc", "r_planet",
    "r_planet_err", "ar_star", "ar_star_err", "radius", "radius_unc", "mass", "mass_unc", "temp",
    "temp_unc", "insol", "insol_unc", "dens", "dens_unc", "sma", "sma_unc", "ecc", "ecc_unc",
    "arg_peri", "arg_peri_err", "time_peri", "time_peri_unc", "vsa", "vsa_unc", "tag", "group",
    "prop_period", "paper", "notes",
]
MAX_NOTES = 120  # ExoFOP's limit, in characters


def planet_radius(depth: float, star_radius: float | None) -> float | None:
    """The planet's radius in Earth radii: the depth is the share of the star's disc it covers,
    (planet / star)², as in lesson 10. None without the star's radius."""
    if star_radius is None:
        return None
    return float(np.sqrt(depth) * star_radius * EARTHS_PER_SUN)


def ctoi_row(tic: int, events: list[Event], periods: list[float], star: dict,
             orbit: Orbit | None = None) -> dict:
    """One line of ExoFOP's upload file for a candidate made of one event or a pair, and its
    orbit if lesson 23 found one. ExoFOP takes one period: without an orbit a pair has several,
    so the period stays empty and the notes give the choices."""
    if orbit is not None:
        events = [e for _, e in orbit.events]
    depth = float(np.mean([e.depth for e in events]))
    if orbit is not None and orbit.depth is not None:
        depth = orbit.depth  # every transit, not only the ones found
    duration = max(e.duration for e in events)
    radius = planet_radius(depth, star.get("radius"))
    first = orbit.epoch if orbit is not None else events[0].time
    if orbit is not None:
        sectors = ", ".join(str(s) for s in sorted({s for s, _ in orbit.events}))
        notes = f"{len(events)} transits (TESS-SPOC FFI, sectors {sectors}); P fitted to their times"
    elif len(events) == 1:
        estimate = period_from_duration(duration, star.get("density"))
        notes = "single transit (TESS-SPOC FFI)" + (
            f"; P ~{estimate:.0f} d from duration if central" if estimate else "")
    else:
        gap = events[-1].time - events[0].time
        notes = (f"2 transits {gap:.1f} d apart; P = {gap:.1f}/n d allowed for "
                 f"{len(periods)} n, shortest {min(periods):.1f} d" if periods else
                 f"2 transits {gap:.1f} d apart; P = {gap:.1f}/n d: none allowed by the other data")
    row = dict.fromkeys(CTOI_COLUMNS, "")
    row.update({
        "target": f"TIC{tic}.01", "flag": "newctoi", "disp": "PC",
        "period": "" if orbit is None else f"{orbit.period:.5f}",
        "epoch": f"{first + BJD:.5f}", "depth": f"{depth * 1e6:.0f}",
        "duration": f"{duration * 24:.2f}", "radius": "" if radius is None else f"{radius:.2f}",
        "tag": "YYYYMMDD_username_exohunter_00001", "prop_period": "0", "notes": notes[:MAX_NOTES],
    })
    return row


@dataclass
class Dossier:
    """A candidate and the evidence for it."""

    tic: int
    events: list[tuple[int, Event]]  # (sector, event): one, or a pair
    periods: list[float]  # the periods the data allow (empty for one event)
    ruled: int  # how many periods the data rule out
    star: dict  # tmag, radius (Suns), density (Suns), teff (K): None when unknown
    verdict: str  # "new", "known" or "binary"
    warnings: list[str]
    shifts: list[Shift | None]  # the centroid shift during each event, if measured
    light: dict[int, tuple[lk.LightCurve, lk.LightCurve]]  # sector: (light curve, flattened)
    differences: dict[int, np.ndarray] = field(default_factory=dict)  # sector: difference image
    orbit: Orbit | None = None  # the period that explains the star's events (lesson 23), if any
    problems: list[str] = field(default_factory=list)  # lesson 11's vetting of the orbit
    flat: lk.LightCurve | None = None  # every sector, flattened around the orbit's transits


def plot_events(dossier: Dossier, path: Path) -> None:
    """Each event, a day either side: the light curve as measured, and flattened."""
    fig, axes = plt.subplots(2, len(dossier.events), figsize=(6 * len(dossier.events), 7),
                             squeeze=False)
    for column, (sector, event) in enumerate(dossier.events):
        lc, flat = dossier.light[sector]
        for row, (curve, label) in enumerate([(lc, "as measured"), (flat, "flattened")]):
            ax = axes[row][column]
            near = np.abs(curve.time.value - event.time) < 1.0
            ax.plot(curve.time.value[near], curve.flux.value[near], ".", ms=3, color="0.3")
            ax.axvspan(event.time - event.duration / 2, event.time + event.duration / 2,
                       color="tab:orange", alpha=0.2)
            ax.set_title(f"sector {sector}, {label}: {event.time:.2f} BTJD")
            ax.set_xlabel("time (BTJD)")
            ax.set_ylabel("relative brightness")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_pixels(dossier: Dossier, path: Path) -> None:
    """Where the light went missing during each event: the difference image (lesson 12), or a
    note that there was none."""
    fig, axes = plt.subplots(1, len(dossier.events), figsize=(5 * len(dossier.events), 4.5),
                             squeeze=False)
    for ax, (sector, event), shift in zip(axes[0], dossier.events, dossier.shifts, strict=True):
        image = dossier.differences.get(sector)
        if image is None:
            ax.text(0.5, 0.5, "no pixel data", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue
        ax.imshow(image, origin="lower", cmap="viridis")
        if shift is not None and shift.depth > 0:  # no dip in the pixels: no source to mark
            ax.plot(shift.x, shift.y, "w+", ms=12, label="centre of the light")
            ax.plot(*shift.source, "rx", ms=12, label="source of the dip")
            ax.legend(loc="upper right", fontsize=8)
            ax.set_title(f"sector {sector}: shift {shift.sigma:.1f}σ")
        else:
            ax.set_title(f"sector {sector}")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_fold(dossier: Dossier, path: Path) -> None:
    """Every sector folded on the orbit's period: the transits on top of each other, and half an
    orbit later, where an eclipsing binary would show its second eclipse."""
    orbit, flat = dossier.orbit, dossier.flat
    time, flux = flat.time.value, np.asarray(flat.flux.value, dtype=float)
    width = 3 * max(e.duration for _, e in orbit.events) * 24  # hours either side
    edges = np.linspace(-width, width, 41)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, shift, label in [(axes[0], 0.0, "the transits"), (axes[1], orbit.period / 2, "half an orbit later")]:
        middle = orbit.epoch + shift
        hours = ((time - middle + orbit.period / 2) % orbit.period - orbit.period / 2) * 24
        near = np.abs(hours) < width
        ax.plot(hours[near], flux[near], ".", ms=2, color="0.6")
        which = np.digitize(hours[near], edges)
        means = [flux[near][which == i].mean() if np.any(which == i) else np.nan for i in range(1, len(edges))]
        ax.plot((edges[1:] + edges[:-1]) / 2, means, "o-", color="tab:orange", ms=4)
        ax.set_title(f"{label}, folded on {orbit.period:.4f} days")
        ax.set_xlabel("hours from the middle")
    axes[0].set_ylabel("relative brightness")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def report_lines(dossier: Dossier) -> list[str]:
    """The report, in Markdown."""
    star = dossier.star
    lines = [f"# TIC {dossier.tic}", "", f"Verdict against the catalogues: **{dossier.verdict}**", ""]
    lines += [f"- {w}" for w in dossier.warnings] + [""] * bool(dossier.warnings)
    lines += ["## The star", "",
              f"- TESS magnitude: {star.get('tmag')}",
              (f"- radius: {star.get('radius') or 'unknown'} Suns, density {star.get('density') or 'unknown'} Suns,"
               f" temperature {star.get('teff') or 'unknown'} K"), "",
              "## The events", "",
              "| sector | time (BTJD) | duration | depth | SNR | planet radius | centroid shift |",
              "|---|---|---|---|---|---|---|"]
    for (sector, e), shift in zip(dossier.events, dossier.shifts, strict=True):
        radius = planet_radius(e.depth, star.get("radius"))
        size = "unknown" if radius is None else f"{radius:.1f} Earths"
        if shift is None:
            moved = "not measured"
        elif shift.depth <= 0:  # then the lever, and the distance, mean nothing
            moved = f"no dip in the pixels ({shift.depth * 1e6:.0f} ppm)"
        else:
            moved = (f"{shift.sigma:.1f}σ, source {shift.offset_arcsec[0]:.0f} ± "
                     f"{shift.offset_arcsec[1]:.0f}″ away")
        lines.append(f"| {sector} | {e.time:.4f} | {e.duration * 24:.1f} h | {e.depth * 1e6:.0f} ppm "
                     f"| {e.snr:.1f} | {size} | {moved} |")
    lines += ["", "## Periods", ""]
    if dossier.orbit is not None:
        orbit = dossier.orbit
        lines.append(f"**{orbit.period:.4f} days**, first transit at {orbit.epoch:.4f} BTJD: it puts "
                     f"{len(orbit.events)} events on its transits, in sectors "
                     f"{', '.join(str(s) for s, _ in orbit.events)}."
                     + (f" As many fall on {', '.join(f'{p:.2f}' for p in orbit.ties)} days." if orbit.ties else ""))
        lines += ["", "Vetting (lesson 11): " + ("; ".join(dossier.problems) or "passes every check") + ".",
                  "", "![fold](fold.png)", ""]
        lines.append(f"The pair alone allowed {len(dossier.periods)} periods (see aliases.txt).")
    elif dossier.periods:
        lines.append(f"{len(dossier.periods)} periods allowed, {dossier.ruled} ruled out by the data "
                     f"(see aliases.txt). Shortest allowed: {min(dossier.periods):.2f} days.")
    elif len(dossier.events) > 1:
        lines.append(f"No period left: all {dossier.ruled} that fit the pair predict a transit where "
                     "the data show none. Either one event isn't a transit, or they're two planets.")
    else:
        e = dossier.events[0][1]
        estimate = period_from_duration(e.duration, star.get("density"))
        lines.append("One transit: no period. " + (
            f"From its duration, about {estimate:.0f} days if it crosses the middle of the star "
            "(longer if not)." if estimate else "The star's density is unknown."))
    lines += ["", "![events](events.png)", "", "![pixels](pixels.png)", ""]
    return lines


def write_dossier(dossier: Dossier, out: Path) -> Path:
    """Write the candidate's folder: report.md, events.png, pixels.png, aliases.txt,
    params_planet.txt (ExoFOP's upload format, to be completed with a tag and a paper), and
    fold.png if there's an orbit. A star that fails the vetting gets the evidence, but no
    ExoFOP line: it isn't a planet candidate."""
    folder = out / f"TIC{dossier.tic}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.md").write_text("\n".join(report_lines(dossier)))
    plot_events(dossier, folder / "events.png")
    plot_pixels(dossier, folder / "pixels.png")
    if dossier.orbit is not None and dossier.flat is not None:
        plot_fold(dossier, folder / "fold.png")
    (folder / "aliases.txt").write_text("".join(f"{p:.4f}\n" for p in dossier.periods))
    if dossier.problems:
        return folder
    row = ctoi_row(dossier.tic, [e for _, e in dossier.events], dossier.periods, dossier.star,
                   dossier.orbit)
    (folder / "params_planet.txt").write_text(
        "|".join(CTOI_COLUMNS) + "\n" + "|".join(row[c] for c in CTOI_COLUMNS) + "\n")
    return folder
