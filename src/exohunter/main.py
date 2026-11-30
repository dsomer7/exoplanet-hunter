from pathlib import Path

import lightkurve as lk
import matplotlib.pyplot as plt

def main() -> None:
    print("Searching the TESS archive for WASP-121...")
    results = lk.search_lightcurve("WASP-121", mission="TESS", author="SPOC", exptime=120)
    print(results)
    
    print("Downloading sector 7...")
    lc = results[results.mission == "TESS Sector 07"][0].download()
    print(lc)
    
    print(f"{len(lc)} measurements, from day {lc.time[0].value:.2f} to day {lc.time[-1].value:.2f}")
    
    ax = lc.plot()
    ax.set_title("WASP-121, TESS sector 7")
    
    Path("plots").mkdir(exist_ok=True)
    ax.figure.savefig("plots/01-wasp121.png", dpi=150)
    print("Saved plots/01-wasp121.png")