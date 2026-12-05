"""Test the spectroscopic part of the Lin et al. (arXiv:2507.10659) local-LRD selection
on Ha_like sources that have an SDSS DR16Q spectrum.  Needs h5py (pypeit-env on igm):

    conda run -n pypeit-env python sdss_lrd_check.py --name cone159_11_r18

Criteria tested (their Sec. II.1 steps c, d):  EW([OIII]5008) > 10 A,  [OIII]5008/[OII]3728 > 10,
f_lambda continuum:  under Ha > under [OIII]  and  under [OIII] > under [OII].
Not tested here: GALEX+SDSS template match, Petrosian radius < 1.8", visual type-1 rejection.
"""
import argparse
import os

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u

from paths import DATA, PLOTS

DR16Q = "/data2/SDSSDR16/DR16Q_v4.fits"
SPEC = "/data2/SDSSDR16/Full_SDSS_chunked.hdf5"


def cont(w, f, lo, hi):
    m = (w > lo) & (w < hi) & np.isfinite(f)
    return np.median(f[m]) if m.sum() > 3 else np.nan


def line(w, f, lo, hi, blo, bhi, rlo, rhi):
    """Line flux and continuum from two sidebands (rest-frame A)."""
    c = 0.5 * (cont(w, f, blo, bhi) + cont(w, f, rlo, rhi))
    m = (w > lo) & (w < hi)
    return float(np.sum((f[m] - c)[:-1] * np.diff(w[m]))), c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="cone159_11_r18")
    name = ap.parse_args().name
    t = pd.read_csv(os.path.join(DATA, name + "_lines.csv"))
    t = t[(t.klass == "Ha_like") & t.z_dr16q.notna()].sort_values("line_wave")
    q = fits.open(DR16Q, memmap=True)[1].data
    i, sep, _ = SkyCoord(t.ra.to_numpy() * u.deg, t.dec.to_numpy() * u.deg).match_to_catalog_sky(
        SkyCoord(q["RA"] * u.deg, q["DEC"] * u.deg))
    h = h5py.File(SPEC, "r")
    names = h["name"][:]
    rows = []
    fig, axs = plt.subplots(len(t), 1, figsize=(12, 3.2 * len(t)), squeeze=False)
    for ax, (_, r), k in zip(axs.ravel(), t.iterrows(), i):
        pmf = (int(q["PLATE"][k]), int(q["MJD"][k]), int(q["FIBERID"][k]))
        hit = np.where((names == pmf).all(axis=1))[0]
        if not len(hit):
            print("no spectrum in HDF5 for", int(r.source_id), pmf)
            continue
        wl, fl, iv = h["data"][hit[0]]
        ok = (wl > 0) & (iv > 0)
        z = float(q["Z"][k])
        w, f = wl[ok] / (1 + z), fl[ok] * (1 + z)
        o3, c_o3 = line(w, f, 4995, 5020, 5030, 5090, 5030, 5090)   # red side only: Hb/4959 on the blue
        o2, c_o2 = line(w, f, 3718, 3738, 3650, 3710, 3745, 3800)
        c_ha = 0.5 * (cont(w, f, 6320, 6420) + cont(w, f, 6780, 6880))
        ha, _ = line(w, f, 6450, 6680, 6320, 6420, 6780, 6880)
        res = dict(source_id=int(r.source_id), sdss_name=str(q["SDSS_NAME"][k]), z=z, plate_mjd_fiber=pmf,
                   ew_o3=o3 / c_o3, o32=o3 / o2, c_ha_over_c_o3=c_ha / c_o3, c_o3_over_c_o2=c_o3 / c_o2,
                   ew_ha_total=ha / c_ha)
        res["pass_ew_o3"] = res["ew_o3"] > 10
        res["pass_o32"] = (res["o32"] > 10) or (o2 <= 0)
        res["pass_red_optical"] = res["c_ha_over_c_o3"] > 1
        res["pass_cont_o3_gt_o2"] = res["c_o3_over_c_o2"] > 1
        res["pass_all_tested"] = all(res[c] for c in ("pass_ew_o3", "pass_o32", "pass_red_optical", "pass_cont_o3_gt_o2"))
        rows.append(res)
        sm = np.convolve(f, np.ones(7) / 7, mode="same")
        ax.plot(w, sm, color="k", lw=0.6)
        ax.set_xlim(max(w.min(), 2800), min(w.max(), 7200))
        mm = (w > ax.get_xlim()[0]) & (w < ax.get_xlim()[1])
        ax.set_ylim(0, np.nanpercentile(sm[mm], 99.7) * 1.1)
        for lab, lam in [("MgII", 2798), ("[OII]", 3728), ("Hb", 4861), ("[OIII]", 5008), ("Ha", 6563)]:
            ax.axvline(lam, color="C3", ls=":", lw=0.8)
            ax.text(lam + 8, ax.get_ylim()[1] * 0.95, lab, color="C3", fontsize=8, va="top")
        ax.set_title(f"{res['sdss_name']}  Gaia {res['source_id']}  z={z:.3f}  EW[OIII]={res['ew_o3']:.0f}A  "
                     f"O32={res['o32']:.1f}  cHa/cOIII={res['c_ha_over_c_o3']:.2f}  cOIII/cOII={res['c_o3_over_c_o2']:.2f}",
                     fontsize=9)
        ax.set_xlabel("rest wavelength [A]", fontsize=8)
        ax.set_ylabel("f_lambda [1e-17 cgs/A]", fontsize=8)
    fig.tight_layout()
    png = os.path.join(PLOTS, name + "_sdss_spectra.png")
    fig.savefig(png, dpi=110)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DATA, name + "_sdss_lrd_check.csv"), index=False)
    pd.set_option("display.width", 250)
    print(out.round(2).to_string(index=False))
    print("wrote", png)


if __name__ == "__main__":
    main()
