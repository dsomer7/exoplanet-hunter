"""The whole analysis of one star, from light curve to judged candidates, as one function."""

import logging
from dataclasses import dataclass

import lightkurve as lk
from lightkurve.periodogram import BoxLeastSquaresPeriodogram

from exohunter.clean import clean, flatten
from exohunter.config import Settings
from exohunter.data import MISSIONS, available_sectors, load_sectors
from exohunter.fit import Fit, fit_transit
from exohunter.search import (DURATIONS, Candidate, find_planets, period_grid, star_density,
                              transit_mask)
from exohunter.vet import problems, red_noise_snr
from exohunter.world import World, world_from_fit

log = logging.getLogger(__name__)


@dataclass
class Finding:
    """One candidate and what we made of it."""

    number: int  # 1 for the strongest signal, 2 for the next...
    candidate: Candidate
    red_noise_snr: float
    problems: list[str]  # empty if it passed every check
    fit: Fit | None = None  # only for candidates that passed, around a known star
    world: World | None = None

    @property
    def passes(self) -> bool:
        return not self.problems


@dataclass
class Result:
    """Everything the pipeline found out about one star."""

    target: str
    settings: Settings
    sectors: list[int]
    lc: lk.LightCurve  # stitched
    flat: lk.LightCurve  # flattened, with every candidate's transits masked from the trend
    periodograms: list[BoxLeastSquaresPeriodogram]
    findings: list[Finding]

    @property
    def star(self) -> dict[str, float | None]:
        """What the light curve's header says about the star (None for a fake light curve)."""
        return {key: self.lc.meta.get(key) for key in ("RADIUS", "LOGG", "TEFF")}

    @property
    def baseline(self) -> float:
        return float(self.lc.time.value[-1] - self.lc.time.value[0])


def trial_periods(lc: lk.LightCurve, settings: Settings) -> int:
    """How many periods a search of `lc` will try."""
    baseline = float(lc.time.value[-1] - lc.time.value[0])
    max_period = settings.max_period or baseline / 2
    return period_grid(baseline, settings.min_period, max_period, DURATIONS.min()).size


def analyse_lightcurve(lc: lk.LightCurve, target: str, settings: Settings,
                       sectors: list[int] | None = None) -> Result:
    """Search a stitched light curve for planets, vet every candidate, and fit and describe
    the ones that pass."""
    n = trial_periods(lc, settings)
    if n > settings.max_trial_periods:
        baseline = lc.time.value[-1] - lc.time.value[0]
        raise ValueError(
            f"{target}: searching {baseline:.0f} days of data needs {n:,} trial periods, more than "
            f"max_trial_periods ({settings.max_trial_periods:,}). Choose fewer sectors, closer "
            f"together."
        )
    log.info("%s: %d measurements, %d trial periods", target, len(lc), n)
    found, periodograms = find_planets(
        lc, settings.window_days, settings.min_snr, settings.max_planets,
        settings.min_period, settings.max_period,
    )
    flat = clean(flatten(lc, settings.window_days, mask=transit_mask(lc, found))[0])
    radius, logg, teff = (lc.meta.get(key) for key in ("RADIUS", "LOGG", "TEFF"))
    known_star = None not in (radius, logg, teff)

    findings = []
    for number, candidate in enumerate(found, start=1):
        alone = flat[~transit_mask(flat, [c for c in found if c is not candidate])]
        finding = Finding(number, candidate, red_noise_snr(alone, candidate), problems(alone, candidate))
        if finding.passes and known_star and settings.fit:
            log.info("fitting candidate %d", number)
            density = star_density(radius, logg)
            finding.fit = fit_transit(alone, candidate, star_density=density)
            finding.world = world_from_fit(f"{target} candidate {number}", finding.fit,
                                           radius, logg, teff)
        findings.append(finding)
    return Result(target, settings, sectors or [], lc, flat, periodograms, findings)


def analyse(target: str, sectors: list[int] | None, settings: Settings) -> Result:
    """Download (or read from the cache) the light curves of `target` and analyse them.
    `sectors` of None means every sector (or quarter) there is."""
    mission = MISSIONS[settings.mission]
    if sectors is None:
        sectors = available_sectors(target, mission)
        if not sectors:
            raise LookupError(f"no {mission.name} light curves of {target!r}")
    log.info("%s: %s %s", target, mission.unit + "s", ", ".join(map(str, sectors)))
    lc = load_sectors(target, sectors, mission=mission)
    return analyse_lightcurve(lc, target, settings, sectors)