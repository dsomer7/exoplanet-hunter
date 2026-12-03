"""Known planets, to check our measurements against.

Values from the NASA Exoplanet Archive's "Planetary Systems Composite 
Parameters" table (https://exoplanetarchive.ipac.caltech.edu), November 2026
"""

from dataclasses import dataclass

# TESS times are "BJTD": Barycentric Julian Date minus 2457000
BTJD_OFFSET = 2457000.0

@dataclass(frozen=True)
class KnownPlanet:
    name: str
    star: str                   # the name to search the archive for
    period: float               # days
    transit_time: float         # the middle of one transit, BTJD
    duration: float             # days
    radius_earth: float         # Earth radii
    
    
WASP_121_B = KnownPlanet(
    name="WASP-121 b",
    star="WASP-121",
    period=1.27492504,
    transit_time=2460245 - BTJD_OFFSET,
    duration=2.9053 / 24,
    radius_earth=19.53,
)

TOI_837_B = KnownPlanet(
    name="TOI-837 b",
    star="TOI-837",
    period=8.3249113,
    transit_time=2459356.81398 - BTJD_OFFSET,
    duration=1.983 / 24,
    radius_earth=9.17,
)

PI_MEN_C = KnownPlanet(
    name="pi Men c",
    star="Pi Mensae",
    period=6.267823,
    transit_time=2458325.50410 - BTJD_OFFSET,
    duration=2.969 / 24,
    radius_earth=2.11,
)

# Listed in the archive under the star's other name, GJ 143.
HD_21749_B = KnownPlanet(
    name="HD 21749 b",
    star="HD 21749",
    period=35.613442,
    transit_time=2458385.92562 - BTJD_OFFSET,
    duration=4.05 / 24,
    radius_earth=2.81,
)

L_98_59_B = KnownPlanet(
    name="L 98-59 b",
    star="L 98-59",
    period=2.253114,
    transit_time=2458366.17056 - BTJD_OFFSET,
    duration=1.01 / 24,
    radius_earth=0.84,
)

L_98_59_C = KnownPlanet(
    name="L 98-59 c",
    star="L 98-59",
    period=3.6906764,
    transit_time=2458367.27303 - BTJD_OFFSET,
    duration=1.28 / 24,
    radius_earth=1.33,
)

L_98_59_D = KnownPlanet(
    name="L 98-59 d",
    star="L 98-59",
    period=7.450729,
    transit_time=2458362.74002 - BTJD_OFFSET,
    duration=0.84 / 24,
    radius_earth=1.63,
)