"""Sky map of the Ha candidates: red = no spectrum taken, blue = has a spectrum / published.

    ./venv/bin/python plot_sky.py --name pilot_g20_c10

Reads DATA/<name>_lines.csv (needs the `known` flag written by get_photometry.py); plots the
`candidate` tier if that column exists, otherwise all Ha_like sources.  The parent sample
DATA/<name>.csv is drawn in grey as the footprint when present.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paths import DATA, PLOTS, plot_stem

RED, BLUE = "#d62728", "#1f77b4"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    name = ap.parse_args().name
    t = pd.read_csv(os.path.join(DATA, name + "_lines.csv"))
    if "known" not in t:
        sys.exit(f"{name}_lines.csv has no `known` column: run get_photometry.py --name {name} first")
    c = t[t.candidate.astype(bool)] if "candidate" in t else t[t.klass == "Ha_like"]
    c = c[c.known.notna()]
    known = c.known.astype(bool).to_numpy()
    # searched area = the parent sample of the run ("dec26_cand" -> DATA/dec26.csv)
    parent = os.path.join(DATA, (name[:-5] if name.endswith("_cand") else name) + ".csv")
    par = pd.read_csv(parent, usecols=["ra", "dec"]) if os.path.exists(parent) else None
    n_par = 0 if par is None else len(par)
    if par is not None and len(par) > 80000:
        par = par.sample(80000, random_state=1)
    lab_new, lab_known = f"no spectrum taken ({(~known).sum()})", f"has spectrum / published ({known.sum()})"

    allsky = np.ptp(c.dec) > 60 or np.ptp(c.ra) > 90
    if allsky:   # Mollweide, RA increasing to the left, centred on RA 90 deg
        fig = plt.figure(figsize=(12, 6.5))
        ax = fig.add_subplot(111, projection="mollweide")
        x = lambda ra: -np.radians((np.asarray(ra) - 90 + 180) % 360 - 180)  # noqa: E731
        y = np.radians
        ax.set_xticks(np.radians(np.arange(-150, 151, 30)))
        ax.set_xticklabels([f"{int((90 - d) % 360 / 15)}h" for d in np.arange(-150, 151, 30)], fontsize=8)
        ax.grid(alpha=0.3)
    else:
        fig, ax = plt.subplots(figsize=(7.5, 7))
        x = y = np.asarray
        ax.set_xlabel("RA [deg]")
        ax.set_ylabel("Dec [deg]")
        ax.set_aspect(1 / np.cos(np.radians(c.dec.mean())))
    if par is not None:
        ax.scatter(x(par.ra), y(par.dec), s=3 if n_par < 5000 else 0.6, color="0.78", lw=0, rasterized=True, zorder=1)
        ax.scatter([], [], s=40, marker="s", color="0.78", label=f"searched area ({n_par:,} parent sources)")
    ax.scatter(x(c.ra[known]), y(c.dec[known]), s=28, color=BLUE, edgecolor="w", lw=0.5, label=lab_known, zorder=3)
    ax.scatter(x(c.ra[~known]), y(c.dec[~known]), s=42, color=RED, edgecolor="k", lw=0.6, label=lab_new, zorder=4)
    if not allsky:
        ax.invert_xaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=9, frameon=False)
    ax.set_title(f"{name}: Gaia XP H$\\alpha$ candidates", fontsize=11)
    out = os.path.join(PLOTS, plot_stem(name) + "_sky.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
