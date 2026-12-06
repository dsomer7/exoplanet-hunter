"""Settings: every choice the pipeline makes, in one place, with defaults a file can change."""

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

CONFIG_PATH = Path("exohunter.toml")


@dataclass(frozen=True)
class Settings:
    """How to search a star. The defaults are the choices made in lessons 04-15."""

    mission: str = "tess"  # "tess" or "kepler"
    window_days: float = 1.0  # the flattening window
    min_snr: float = 7.0  # BLS SNR below which the search stops
    max_planets: int = 5  # most searches per star
    min_period: float = 0.5  # days
    max_period: float | None = None  # days; None means half the time the light curve covers
    fit: bool = True  # fit a transit model to the candidates that pass vetting
    max_trial_periods: int = 500_000  # refuse bigger searches: they take too long


def load_settings(path: Path | None = None) -> Settings:
    """The defaults, changed by the settings in a TOML file.

    With no `path`, exohunter.toml in the current folder is read if there is one. A setting
    the file gets wrong (a misspelt name, text for a number) is an error: a typo silently
    ignored would make every result after it quietly wrong.
    """
    if path is None:
        if not CONFIG_PATH.exists():
            return Settings()
        path = CONFIG_PATH
    with open(path, "rb") as file:
        values = tomllib.load(file)

    defaults = Settings()
    for name, value in values.items():
        if not hasattr(defaults, name):
            known = ", ".join(f.name for f in fields(Settings))
            raise ValueError(f"{path}: unknown setting {name!r} (known: {known})")
        default = getattr(defaults, name)
        whole_for_float = type(default) is float and type(value) is int  # TOML's 1 is not 1.0
        if default is not None and type(value) is not type(default) and not whole_for_float:
            raise ValueError(f"{path}: {name} = {value!r} should be a {type(default).__name__}")
    return Settings(**values)
