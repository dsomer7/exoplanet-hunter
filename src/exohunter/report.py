"""A report per star: a page to read, a figure to look at, and the numbers for programs."""

import json
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt

from exohunter.data import MISSIONS, slug
from exohunter.pipeline import Finding, Result
from exohunter.plots import plot_fit, plot_folded, plot_periodogram
from exohunter.search import transit_mask


def verdict(finding: Finding) -> str:
    return "passes" if finding.passes else "rejected: " + "; ".join(finding.problems)


def summary(result: Result) -> list[str]:
    """A few lines for the terminal."""
    mission = MISSIONS[result.settings.mission]
    lines = [f"{result.target}: {len(result.lc)} measurements over {result.baseline:.0f} days "
             f"({mission.unit}s {', '.join(map(str, result.sectors))})"]
    if not result.findings:
        lines.append("  no signals above the threshold")
    for f in result.findings:
        c = f.candidate
        lines.append(f"  {f.number}. {c.period:9.4f} d  {c.depth * 1e6:7.0f} ppm  "
                     f"red-noise SNR {f.red_noise_snr:6.1f}  {verdict(f)}")
        if f.world is not None:
            w = f.world
            lines.append(f"     {w.radius:.2f} +- {w.radius_error:.2f} Earth radii ({w.size_class}), "
                         f"{w.temperature:.0f} K")
    return lines


def to_dict(result: Result) -> dict:
    """Everything worth keeping, as plain numbers and text, ready to write as JSON."""
    return {
        "target": result.target,
        "object": result.lc.meta.get("OBJECT"),
        "sectors": result.sectors,
        "measurements": len(result.lc),
        "baseline_days": result.baseline,
        "star": result.star,
        "settings": asdict(result.settings),
        "exohunter_version": version("exohunter"),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "candidates": [
            {
                "number": f.number,
                **asdict(f.candidate),
                "red_noise_snr": f.red_noise_snr,
                "passes": f.passes,
                "problems": f.problems,
                "fit": None if f.fit is None else {"values": f.fit.values, "errors": f.fit.errors},
                "world": None if f.world is None else asdict(f.world),
            }
            for f in result.findings
        ],
    }


def plot_summary(result: Result, path: Path) -> None:
    """One page: the light curve, the first search's periodogram, and every candidate's
    transit (with the fitted model, if there is one)."""
    rows = [["lc", "lc"], ["pg", "pg"]]
    names = [f"c{f.number}" for f in result.findings]
    for i in range(0, len(names), 2):
        rows.append([names[i], names[i + 1] if i + 1 < len(names) else "."])
    fig, axes = plt.subplot_mosaic(rows, figsize=(14, 4 * len(rows)))

    ax = axes["lc"]
    ax.plot(result.lc.time.value, result.lc.flux.value, ".", color="black", markersize=1)
    ax.set_xlabel("Time [days]")
    ax.set_ylabel("Normalized flux")
    ax.set_title(f"{result.target}: {len(result.lc)} measurements")

    pg = result.periodograms[0]
    best = result.findings[0].candidate.period if result.findings else pg.period_at_max_power.value
    plot_periodogram(axes["pg"], pg, best, "The first search")

    found = [f.candidate for f in result.findings]
    for f in result.findings:
        # Each candidate with the others' transits taken out, as it was vetted.
        alone = result.flat[~transit_mask(result.flat, [c for c in found if c is not f.candidate])]
        title = f"{f.number}. P = {f.candidate.period:.4f} d: " + ("passes" if f.passes else "rejected")
        if f.fit is not None:
            plot_fit(axes[f"c{f.number}"], alone, f.fit, title)
        else:
            folded = alone.fold(period=f.candidate.period, epoch_time=f.candidate.transit_time)
            window = abs(folded.time.value) < 3 * f.candidate.duration
            plot_folded(axes[f"c{f.number}"], folded[window], title)

    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def write_markdown(result: Result, path: Path) -> None:
    mission = MISSIONS[result.settings.mission]
    lines = [
        f"# {result.target}",
        "",
        f"{mission.name} {mission.unit}s {', '.join(map(str, result.sectors))}: "
        f"{len(result.lc)} measurements over {result.baseline:.0f} days.",
        "",
    ]
    star = result.star
    if None not in star.values():
        lines += [f"Star: radius {star['RADIUS']:.2f} Suns, log g {star['LOGG']:.2f}, "
                  f"{star['TEFF']:.0f} K.", ""]
    lines += ["| # | Period [d] | Depth [ppm] | Duration [h] | BLS SNR | Red-noise SNR | Verdict |",
              "|---|---|---|---|---|---|---|"]
    for f in result.findings:
        c = f.candidate
        lines.append(f"| {f.number} | {c.period:.4f} | {c.depth * 1e6:.0f} | {c.duration * 24:.1f} | "
                     f"{c.snr:.1f} | {f.red_noise_snr:.1f} | {verdict(f)} |")
    for f in result.findings:
        if f.world is not None:
            w = f.world
            lines += ["", f"## Candidate {f.number}", "",
                      f"- Radius: {w.radius:.2f} +- {w.radius_error:.2f} Earth radii ({w.size_class})",
                      f"- Orbit: {w.orbit:.4f} AU, impact parameter {f.fit.values['impact']:.2f}",
                      f"- Starlight: {w.insolation:.1f} times the Earth's; "
                      f"equilibrium temperature {w.temperature:.0f} K"]
    lines += ["", "![Summary](summary.png)", "", "## Settings", ""]
    lines += [f"- {name}: {value}" for name, value in asdict(result.settings).items()]
    path.write_text("\n".join(lines) + "\n")


def write_report(result: Result, folder: Path) -> Path:
    """Write report.md, summary.png and result.json into a folder named after the star,
    inside `folder`. Returns the star's folder."""
    star_folder = folder / slug(result.target)
    star_folder.mkdir(parents=True, exist_ok=True)
    write_markdown(result, star_folder / "report.md")
    plot_summary(result, star_folder / "summary.png")
    (star_folder / "result.json").write_text(json.dumps(to_dict(result), indent=2))
    return star_folder