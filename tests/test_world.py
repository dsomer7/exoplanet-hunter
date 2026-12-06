import pytest
from astropy.table import Table

from exohunter.archive import archive_row, load_archive
from exohunter.fit import NAMES, Fit
from exohunter.world import (
    equilibrium_temperature,
    luminosity,
    orbit_au,
    star_mass,
    world_from_fit,
)

SUN = {"star_radius": 1.0, "star_logg": 4.438, "star_teff": 5772.0}


def test_the_sun_and_the_earth():
    assert star_mass(1.0, 4.438) == pytest.approx(1)
    assert orbit_au(365.25, 1.0) == pytest.approx(1)
    assert luminosity(1.0, 5772) == pytest.approx(1)
    # The Earth absorbing everything would be 278 K; its clouds reflect 30%, making it 255 K.
    assert equilibrium_temperature(5772, 1.0, 1.0) == pytest.approx(278, abs=1)


def test_kepler_third_law():
    # Four times the mass: the same period at 4^(1/3) = 1.59 times the distance.
    assert orbit_au(365.25, 4.0) == pytest.approx(4 ** (1 / 3))
    # Mercury: 88 days around the Sun, 0.387 AU.
    assert orbit_au(87.97, 1.0) == pytest.approx(0.387, abs=0.001)


def test_world_from_fit_of_the_earth():
    values = [0.0, 365.25, 0.00917, 215.0, 0.0, 0.36, 0.3]
    fit = Fit(dict(zip(NAMES, values)), dict.fromkeys(NAMES, 0.0), chi2=0.0, points=0)
    earth = world_from_fit("Earth", fit, **SUN)
    assert earth.radius == pytest.approx(1.0, abs=0.01)
    assert earth.orbit == pytest.approx(1.0)
    assert earth.insolation == pytest.approx(1.0)
    assert earth.size_class == "Earth-size"
    assert earth.habitable_zone


def test_size_classes_and_the_habitable_zone():
    fit = Fit(dict(zip(NAMES, [0.0, 10.0, 0.03, 20.0, 0.0, 0.36, 0.3])), dict.fromkeys(NAMES, 0.0),
              chi2=0.0, points=0)
    hot = world_from_fit("hot", fit, **SUN)  # 3.3 Earth radii, 10 days around the Sun
    assert hot.size_class == "Neptune-size"
    assert hot.insolation > 10
    assert not hot.habitable_zone


def test_archive_cache_and_aliases(tmp_path):
    path = tmp_path / "archive.csv"
    Table({"pl_name": ["GJ 143 b", "pi Men c"], "pl_rade": [2.809, 2.107]}).write(path)
    archive = load_archive(path)  # recent, so read from disk without asking the archive
    assert archive_row(archive, "HD 21749 b")["pl_rade"] == pytest.approx(2.809)
    assert archive_row(archive, "pi Men c")["pl_rade"] == pytest.approx(2.107)
    assert archive_row(archive, "no such planet") is None
