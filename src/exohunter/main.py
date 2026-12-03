from pathlib import Path

import matplotlib.pyplot as plt

from exohunter.clean import clean, flatten
from exohunter.data import load_sectors
from exohunter.plots import plot_red_noise, plot_snr_comparison
from exohunter.search import find_planets, transit_mask
from exohunter.vet import MIN_SNR, problems, red_noise_snr

SYSTEMS = [("L 98-59", [8, 9, 10]), ("HD 21749", [1, 2, 3])]
WINDOW = 1.0  # days


def main() -> None:
    fig, axes = plt.subplots(len(SYSTEMS), 2, figsize=(14, 10))

    for row, (target, sectors) in zip(axes, SYSTEMS):
        print(f"{target}, sectors {sectors}:")
        lc = load_sectors(target, sectors)
        found, _ = find_planets(lc, WINDOW)
        flat = clean(flatten(lc, WINDOW, mask=transit_mask(lc, found))[0])

        red, passed = [], []
        for candidate in found:
            others = [c for c in found if c is not candidate]
            alone = flat[~transit_mask(flat, others)]
            red.append(red_noise_snr(alone, candidate))
            doubts = problems(alone, candidate)
            passed.append(not doubts)
            verdict = "PASSES" if not doubts else "rejected: " + "; ".join(doubts)
            print(f"  {candidate.period:8.4f} d  BLS SNR {candidate.snr:5.1f}  "
                  f"red-noise SNR {red[-1]:5.1f}  {verdict}")

        plot_red_noise(row[0], flat[~transit_mask(flat, found)], f"{target}: noise vs averaging")
        plot_snr_comparison(row[1], [c.period for c in found], [c.snr for c in found], red,
                            passed, MIN_SNR, f"{target}: candidates")

    fig.suptitle("Signal or noise?")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/10-signal-or-noise.png", dpi=150)
    print("Saved plots/10-signal-or-noise.png")