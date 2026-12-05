"""One panel per Ha_like source, with Ha and Hb/[OIII] marked at the Ha-derived redshift.

    ./venv/bin/python plot_ha_candidates.py --name cone159_11_r18
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paths import DATA, PLOTS

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="cone159_11_r18")
name = ap.parse_args().name
d = np.load(os.path.join(DATA, name + "_xp_sampled.npz"))
t = pd.read_csv(os.path.join(DATA, name + "_lines.csv"))
t = t[t.klass == "Ha_like"].sort_values("line_wave")
w = d["wave_nm"] * 10.0
good = (w > 4000) & (w < 10000)
n = len(t)
fig, axs = plt.subplots(int(np.ceil(n / 2)), 2, figsize=(13, 3.0 * np.ceil(n / 2)), squeeze=False)
for ax in axs.ravel()[n:]:
    ax.axis("off")
for ax, (_, r) in zip(axs.ravel(), t.iterrows()):
    j = int(np.where(d["source_id"] == r.source_id)[0][0])
    f, e = d["flux"][j] * 1e19, d["flux_error"][j] * 1e19
    ax.fill_between(w[good], (f - e)[good], (f + e)[good], color="0.82", lw=0)
    ax.plot(w[good], f[good], color="k", lw=1)
    z = r.z_if_Ha
    top = np.max(f[good]) * 1.15
    ax.set_ylim(min(0, np.min((f - e)[good])), top)
    for lab, lam in [("Ha", 6563), ("[OIII]", 5007), ("Hb", 4861)]:
        ax.axvline(lam * (1 + z), color="C3", ls=":", lw=1)
        ax.text(lam * (1 + z) + 25, top * 0.97, lab, color="C3", fontsize=8, va="top")
    zs = "no DR16Q match" if np.isnan(r.z_dr16q) else f"DR16Q z={r.z_dr16q:.3f}"
    ax.set_title(f"{int(r.source_id)}   G={r.phot_g_mean_mag:.2f}  BP-RP={r.bp_rp:.2f}   z(Ha)={z:.3f}   {zs}", fontsize=9)
    ax.set_xlabel("observed wavelength [A]", fontsize=8)
    ax.set_ylabel("f_lambda [1e-17 cgs/A]", fontsize=8)
    ax.tick_params(labelsize=7)
fig.tight_layout()
out = os.path.join(PLOTS, name + "_ha_candidates.png")
fig.savefig(out, dpi=110)
print("wrote", out)
