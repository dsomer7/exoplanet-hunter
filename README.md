# exohunter

[![tests](https://github.com/dsomer7/exoplanet-hunter/actions/workflows/tests.yml/badge.svg)](https://github.com/dsomer7/exoplanet-hunter/actions/workflows/tests.yml)

Finding planets around other stars in NASA's TESS and Kepler data, from the raw light curves
up. I built it step by step, to learn how planet hunting works inside.

A planet that passes in front of its star blocks a tiny fraction of its light: a few hundred
parts per million for a planet the size of Earth's neighbours. exohunter downloads a star's
brightness measurements, removes the star's own flickering, searches for those dips, checks
whether a dip is really a planet and not an impostor, and measures the planet's size and orbit.
Then it does the same for thousands of stars at once.

![pi Men c, folded](figures/pimen-c-folded.png)

*pi Men c, a planet twice the size of Earth: its five transits in TESS sector 1, then folded on
the period the search found.*

## What it does

**Searching one star**
- Downloads light curves from the TESS and Kepler archives (through
  [lightkurve](https://lightkurve.github.io)), with a local cache.
- Flattens the star's own variability with a Savitzky–Golay filter, masking the transits so they
  survive.
- Searches for periodic dips with a Box Least Squares periodogram, and for several planets by
  masking each one found and searching again.
- Vets each signal: odd and even transit depths, secondary eclipses, V-shaped dips, and the pixels
  (does the dip come from the target star or from a neighbour?).
- Fits a limb-darkened transit model ([batman](https://lkreidberg.github.io/batman/)) and turns it
  into a planet: radius, orbit, temperature, habitable zone.

**Hunting at scale**
- Searches many stars in parallel, resumably, and compares the results with NASA's list of TESS
  Objects of Interest.
- Tests what it can find by injecting fake planets and searching for them:

![injection and recovery](figures/injection-recovery.png)

**Hunting for new candidates.** A planet with a long period may transit only once in each
27-day visit of TESS. NASA's own pipeline needs two transits in a row, so these single dips are
where unlisted planets can still hide. exohunter:
1. finds single dips, and rejects the glitches that look like them (data edges, spacecraft
   events, flares, background light);
2. picks stars TESS came back to a year or more later, from its full-frame images;
3. pairs dips years apart, lists every period that fits both (the gap divided by 1, 2, 3, ...),
   and rules out the periods that predict a transit where the data show none;
4. checks every other sector of the star for more transits, to find the one period that explains
   them all, and vets that orbit;
5. checks every known list (TOIs, community TOIs, eclipsing binaries, known planets) and the
   pixels of each dip;
6. writes a folder for each new candidate: plots, a report, and a line in ExoFOP's format.

## A candidate

In sectors 14 and 40 (2019 and 2021), TESS saw 20,000 stars that NASA's 2-minute pipeline doesn't
cover. exohunter found 8,017 single dips on them; 3,767 passed the glitch checks. 2,502 pairs of
matching dips fell on 159 stars, and 91 pairs on 30 stars made the shortlist (at most three
paired dips in any sector, none deeper than 3%). A handful of those passed every automated check
against all their sectors. Looked at one by one, most are too big to be planets, V-shaped like
two stars eclipsing each other, or point to a brighter neighbour in the pixels. One is left:

**TIC 155657159**

| | |
|---|---|
| Period | 23.9200 days |
| First transit | BJD 2458691.2046 |
| Depth | 1,518 ppm |
| Duration | 8 hours |
| Radius | 6.6 Earth radii (the star: 1.56 Suns, 6,607 K) |
| Transits seen | 5, in sectors 14, 19, 21, 40 and 60 |
| Catalogues | not a TOI, a community TOI, a known binary or a known planet |
| Pixels | the dips come from the target star, within the uncertainties |

![TIC 155657159, folded](figures/tic155657159-fold.png)

*Left: the five transits folded on 23.92 days. Right: half an orbit later, where a second star's
eclipse would show. There is nothing there.*

![TIC 155657159, the two events](figures/tic155657159-events.png)

*The two dips that started it, two years apart, before and after flattening.*

**This is an amateur candidate, not a planet.** Nobody else has checked it, it hasn't been
submitted anywhere, and most candidates like it turn out to be something else: a binary star in
the background, say, which only follow-up observations can rule out.

## Install

You need [uv](https://docs.astral.sh/uv/) and Python 3.13 (uv installs it if it's missing).

```
git clone https://github.com/dsomer7/exoplanet-hunter
cd exoplanet-hunter
uv sync
```

## Use

```
# search one star, all its sectors, and write a report
uv run exohunter search "TIC 261136679" --report reports/

# the same on Kepler data
uv run exohunter search "Kepler-10" --mission kepler --sectors 1-4

# the single dips in one star
uv run exohunter events "TIC 155657159" --mission tess-ffi --sectors 14

# 100 random stars of sector 1, then compared with the TOI list
uv run exohunter survey 1 --stars 100
uv run exohunter compare results/sector-01.csv

# the hunt for new candidates: single dips, then pairs, then candidate folders
uv run exohunter hunt --first 14 --second 40 --stars 20000
uv run exohunter pairs results/hunt-14-40.csv
uv run exohunter candidates results/pairs-14-40.csv
```

`uv run exohunter --help` and `uv run exohunter COMMAND --help` list every option. Light curves
are cached in `data/`; tables go in `results/`, and candidate folders in `candidates/`. The
20,000-star hunt downloads about 40,000 light curves and takes several hours on one computer.

## Tests

```
uv run pytest
uv run ruff check .
```

The tests run on synthetic light curves (fake stars with fake planets whose answers are known),
so they need no network and no downloads. GitHub Actions runs them on every push.

## Built with

[lightkurve](https://lightkurve.github.io), [astropy](https://www.astropy.org),
[astroquery](https://astroquery.readthedocs.io), [batman](https://lkreidberg.github.io/batman/),
numpy and matplotlib. The data come from the
[Mikulski Archive for Space Telescopes](https://archive.stsci.edu), the
[NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu) and
[ExoFOP-TESS](https://exofop.ipac.caltech.edu/tess/). The paired-transit hunt follows the idea of
Hawthorn et al. 2024, *TESS duotransit candidates from the Southern Ecliptic Hemisphere*.

## Licence

MIT: see [LICENSE](LICENSE).
