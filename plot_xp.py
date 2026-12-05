"""Contact sheets of calibrated XP spectra, reddest first.

    ./venv/bin/python plot_xp.py --name cone159_11_r18
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paths import DATA, PLOTS

NCOL, NROW = 7, 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pilot70")
    name = ap.parse_args().name

    d = np.load(os.path.join(DATA, name + "_xp_sampled.npz"))
    cat = pd.read_csv(os.path.join(DATA, name + ".csv")).set_index("source_id")
    w = d["wave_nm"] * 10.0  # Angstrom
    f = d["flux"] * 1e2 / 1e-17  # W m^-2 nm^-1 -> 1e-17 erg s^-1 cm^-2 A^-1
    e = d["flux_error"] * 1e2 / 1e-17
    ids = d["source_id"]
    order = np.argsort(-cat.loc[ids, "bp_rp"].to_numpy())
    good = (w > 4000) & (w < 10000)
    per = NCOL * NROW
    for page in range(int(np.ceil(len(order) / per))):
        fig, axs = plt.subplots(NROW, NCOL, figsize=(3 * NCOL, 2.4 * NROW))
        for ax in axs.ravel():
            ax.axis("off")
        for ax, j in zip(axs.ravel(), order[page * per:(page + 1) * per]):
            ax.axis("on")
            sid = ids[j]
            r = cat.loc[sid]
            ax.fill_between(w[good], (f[j] - e[j])[good], (f[j] + e[j])[good], color="0.8", lw=0)
            ax.plot(w[good], f[j][good], color="k", lw=0.9)
            ax.set_ylim(min(0, np.percentile(f[j][good], 1)), np.percentile(f[j][good], 99.5) * 1.25)
            ratio = f" ratio={r.bprp_over_g:.2f}" if "bprp_over_g" in cat else ""
            ax.set_title(f"{sid}\nG={r.phot_g_mean_mag:.2f} BP-RP={r.bp_rp:.2f}{ratio} "
                         f"pq={r.classprob_dsc_combmod_quasar:.2f}", fontsize=7)
            ax.tick_params(labelsize=6)
        fig.tight_layout()
        out = os.path.join(PLOTS, f"{name}_sheet{page + 1}.png")
        fig.savefig(out, dpi=70)
        plt.close(fig)
        print("wrote", out)


if __name__ == "__main__":
    main()
