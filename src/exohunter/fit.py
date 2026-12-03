"""Fitting a physical transit model: the planet's size, its orbit and how it crosses the star."""

from dataclasses import dataclass

import batman
import lightkurve as lk
import numpy as np 
from scipy.optimize import least_squares

from exohunter.search import Candidate

EARTH_A_OVER_R = 215.03     # a/R for a one-year orbit around the Sun
LONG_EXPOSURE = 10 / 1440   # days: longer exposures than this smear a transit noticeably
SUPERSAMPLE = 11            # model points per long exposure
NAMES = ["transit_time", "period", "radius_ratio", "a_over_r", "impact", "q1", "q2"]


@dataclass(frozen=True)
class Fit:
    """The best fitting transit model's parameters, and their uncertainties"""
    
    values: dict[str, float]
    errors: dict[str, float]
    chi2: float             # sum of squared (data - model) / error, over the measurements
    points: int
    exposure: float = 0.0   # how long each measurement's exposure lasted, in days
    
    @property
    def params(self) -> list[float]:
        """The values in the order 'model' takes them."""
        return [self.values[name] for name in NAMES]
    
    @property
    def density(self) -> float:
        """The star's density in Suns, from a/R and the period (Kepler's third law)."""
        return star_density_from_orbit(self.values["a_over_r"], self.values["period"])
    
    
    @property
    def grazing(self) -> bool:
        """True if the planet never gets fully in front of the star."""
        return self.values["impact"] > 1 - self.values["radius_ratio"]
    
    
def model(time: np.ndarray, p: list[float], exposure: float = 0.0) -> np.ndarray:
    """The brightness during transits of a planet on a circular orbit, with quadratic limb
    darkening. `p` holds the parameters in the order of NAMES.

    With an `exposure` (in days), each value is the average over an exposure that long
    centred on its time, as a long-exposure measurement would be.
    """
    t0, period, k, a, b, q1, q2 = p
    params = batman.TransitParams()
    params.t0, params.per, params.rp, params.a = t0, period, k, a
    params.inc = np.degrees(np.arccos(b / a))
    params.ecc, params.w = 0.0, 90.0
    # Kipping's q1, q2 (each 0 to 1) give every physically possible u1, u2, and nothing else.
    params.u = [2 * np.sqrt(q1) * q2, np.sqrt(q1) * (1 - 2 * q2)]
    params.limb_dark = "quadratic"
    if exposure > 0:
        transit = batman.TransitModel(params, time, supersample_factor=SUPERSAMPLE, exp_time=exposure)
    else:
        transit = batman.TransitModel(params, time)
    return transit.light_curve(params)


def fit_duration_hours(fit: Fit) -> float:
    """How long the transit lasts, from first to last contact, in hours (circular orbit)."""
    k, a, b = (fit.values[name] for name in ("radius_ratio", "a_over_r", "impact"))
    inc = np.arccos(b / a)
    chord = np.sqrt(max((1 + k) ** 2 - b**2, 0.0)) / (a * np.sin(inc))
    return float(fit.values["period"] / np.pi * np.arcsin(min(chord, 1.0)) * 24)


def star_density_from_orbit(a_over_r: float, period: float) -> float:
    """The star's density in Suns: the Earth's orbit has a/R = 215 and lasts a year, and
    density goes as (a/R)³ / period²."""
    return(a_over_r / EARTH_A_OVER_R) ** 3 / (period / 365.25) ** 2


def fit_transit(flat: lk.LightCurve, candidate: Candidate, star_density: float | None = None,
                density_error: float = 0.25, exposure: float | None = None) -> Fit:
    """Fit the transit model to the measurements within two durations of each transit.

    Two priors, each added to the fit as one more "measurement": the limb darkening of a
    typical Sun-like star (loosely), and, if given, the star's density in Suns (with a
    fractional uncertainty `density_error`), which a/R must agree with.

    The model is averaged over each measurement's `exposure` (in days). By default that's the
    time between measurements, if it's long enough to matter (Kepler's 30 minutes, not TESS's 2).
    """
    time, flux, err = flat.time.value, flat.flux.value, flat.flux_err.value
    phase = (time - candidate.transit_time + candidate.period / 2) % candidate.period - candidate.period / 2
    near = np.abs(phase) < 2 * candidate.duration
    time, flux, err = time[near], flux[near], err[near]
    if exposure is None:
        cadence = float(np.median(np.diff(flat.time.value)))
        exposure = cadence if cadence > LONG_EXPOSURE else 0.0
    
    k0 = np.sqrt(candidate.depth)
    a0 = candidate.period / (np.pi * candidate.duration)
    start = [candidate.transit_time, candidate.period, k0, a0, 0.3, 0.36, 0.3]
    lower = [candidate.transit_time - candidate.duration / 2, candidate.period * 0.99, 0.001, 1.5, -1.5, 0, 0]
    upper = [candidate.transit_time + candidate.duration / 2, candidate.period * 1.01, 0.5, 1000, 1.5, 1, 1]
    # BLS's box can imply an orbit no planet could have (a/R below 1.5: inside the star, nearly);
    # least_squares refuses to start outside its bounds, so start at the nearest allowed value.
    start = np.clip(start, lower, upper)
    
    def residuals(p):
        if abs(p[4]) >= p[3]:   # impact parameter beyond the orbit: no transit
            return np.full(time.size + 3, 1e3)
        priors = [(p[5] - 0.36) / 0.2, (p[6] - 0.3) / 0.2]
        if star_density is not None:
            density = star_density_from_orbit(p[3], p[1])
            priors.append(np.log(density / star_density) / density_error)
        else:
            priors.append(0.0)
        return np.concatenate([(flux - model(time, p, exposure)) / err, priors])
        
    result = least_squares(residuals, start, bounds=(lower, upper), x_scale="jac")
    chi2 = float(np.sum(result.fun[: time.size] ** 2))
    dof = time.size - len(start)
    cov = np.linalg.pinv(result.jac.T @ result.jac) * max(chi2 / dof, 1)
    errors = np.sqrt(np.diag(cov))
    values = result.x.tolist()
    values[4] = abs(values[4])   # the orbit looks the same tilted either way
    return Fit(dict(zip(NAMES, values)), dict(zip(NAMES, errors.tolist())), chi2, time.size, exposure)