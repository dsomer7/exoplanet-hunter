from pathlib import Path

import lightkurve as lk
import matplotlib.pyplot as plt
import numpy as np

from exohunter.clean import clean
from exohunter.data import cache_path, load_lightcurve

def main() -> None:
    lc = load_lightcurve("WASP-121", sector=7)
    print(f"{lc.meta['OBJECT']}, sector {lc.meta['SECTOR']}: {len(lc)} measurements")
    print(f"star: radius {lc.meta['RADIUS']:.2f} R_sun, temperature {lc.meta['TEFF']:.0f} K")
    print(f"columns: {', '.join(lc.colnames)}")
    
    path = cache_path("WASP-121", sector=7)
    everything = lk.read(path, quality_bitmask="none")
    print(f"quality flags removed {len(everything) - len(lc)} measurements")
    
    sap = lk.read(path, flux_column="sap_flux")
    cleaned = clean(lc)
    median = np.median(cleaned.flux.value)
    print(f"after cleaning: {len(cleaned)} measurements, median flux {median:.4f}")
    
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    sap.normalize().scatter(ax=axes[0], label=None)
    axes[0].set_title("SAP flux: simples aperture photometry")
    axes[0].set_xlabel("")
    cleaned.scatter(ax=axes[1], label=None)
    axes[1].set_title("PDCSAP flux: corrected for the spacecraft, then cleaned")
    fig.suptitle("WASP-121, TESS sector 7")
    
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/02-wasp121-flux.png", dpi=150)
    print("Saved plots/02-wasp121-flux.png")