from pathlib import Path

from exohunter.data import cache_path


def test_cache_path_is_lowercase_with_dashes():
    assert cache_path("WASP-121", 7) == Path("data/wasp-121_s07.fits")
    assert cache_path("Pi Mensae", 1) == Path("data/pi-mensae_s01.fits")


def test_cache_path_ignores_surrounding_spaces():
    assert cache_path("  AU Mic ", 27) == Path("data/au-mic_s27.fits")


def test_cache_path_uses_the_given_folder():
    assert cache_path("WASP-121", 7, Path("elsewhere")) == Path("elsewhere/wasp-121_s07.fits")
