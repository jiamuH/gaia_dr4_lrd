"""For Ha_like sources that already have an SDSS/BOSS or DESI spectrum, overplot that
spectrum on the Gaia XP spectrum (observed frame).  Run get_photometry.py first (it sets
has_sdss_spec / has_desi_spec).  Spectra come from NOIRLab SPARCL.

    ./venv/bin/python plot_with_spectra.py --name pilot_g20_c10
"""
import argparse
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sparcl.client import SparclClient

from paths import DATA, PLOTS

# newest release of each survey family first; one spectrum per family is plotted
FAMILY = {"SDSS-DR17": "SDSS", "BOSS-DR17": "SDSS", "SDSS-DR16": "SDSS", "BOSS-DR16": "SDSS",
          "DESI-DR1": "DESI", "DESI-EDR": "DESI"}
COLOR = {"SDSS": "C0", "DESI": "C1"}


def to_fnu(wave_a, flam17):
    """f_lambda [1e-17 erg/s/cm2/A] -> f_nu [microJy]."""
    return flam17 * wave_a ** 2 * 3.336e-7


LINES = [("Ha", 6563), ("[OIII]", 5007), ("Hb", 4861), ("[OII]", 3728), ("MgII", 2798)]


def smooth(y, n):
    return np.convolve(np.nan_to_num(y), np.ones(n) / n, mode="same")


def fetch(client, ra, dec, half=0.0006):
    dra = half / np.cos(np.radians(dec))
    f = client.find(outfields=["sparcl_id", "ra", "dec", "data_release", "redshift", "spectype"],
                    constraints={"ra": [ra - dra, ra + dra], "dec": [dec - half, dec + half]}, limit=50)
    best = {}
    for r in f.records:
        fam = FAMILY.get(r.data_release)
        if fam and (fam not in best or list(FAMILY).index(r.data_release) < list(FAMILY).index(best[fam].data_release)):
            best[fam] = r
    if not best:
        return {}
    res = client.retrieve(uuid_list=[r.sparcl_id for r in best.values()],
                          include=["sparcl_id", "data_release", "wavelength", "flux", "ivar", "redshift", "spectype"])
    return {FAMILY[r.data_release]: dict(release=r.data_release, z=float(r.redshift), spectype=r.spectype,
                                         wave=np.asarray(r.wavelength, float), flux=np.asarray(r.flux, float),
                                         ivar=np.asarray(r.ivar, float)) for r in res.records}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--flam", action="store_true", help="plot f_lambda instead of f_nu")
    ap.add_argument("--max-sources", type=int, default=None, help="smoke test")
    args = ap.parse_args()
    name = args.name
    t = pd.read_csv(os.path.join(DATA, name + "_lines.csv"))
    t = t[(t.klass == "Ha_like") & ((t.has_sdss_spec == True) | (t.has_desi_spec == True))]  # noqa: E712
    t = t.sort_values("line_wave")[: args.max_sources]
    d = np.load(os.path.join(DATA, name + "_xp_sampled.npz"))
    wx = d["wave_nm"] * 10.0
    good = (wx > 3900) & (wx < 10000)

    cache = os.path.join(DATA, name + "_extspec.pkl")
    spectra = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
    client = SparclClient()
    for k, (_, r) in enumerate(t.iterrows()):
        sid = int(r.source_id)
        if sid not in spectra:
            spectra[sid] = fetch(client, r.ra, r.dec)
        print(f"[{k + 1}/{len(t)}] {sid}: " + ", ".join(f"{v['release']} z={v['z']:.3f}" for v in spectra[sid].values()), flush=True)
    pickle.dump(spectra, open(cache, "wb"))

    n = len(t)
    fig, axs = plt.subplots(int(np.ceil(n / 2)), 2, figsize=(16, 3.4 * np.ceil(n / 2)), squeeze=False)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    for ax, (_, r) in zip(axs.ravel(), t.iterrows()):
        sid = int(r.source_id)
        j = int(np.where(d["source_id"] == sid)[0][0])
        fx = d["flux"][j] * 1e19
        if not args.flam:
            fx = to_fnu(wx, fx)
        top = np.nanmax(fx[good])
        zs = []
        for fam, s in spectra[sid].items():
            ok = s["ivar"] > 0
            nsm = 5 if fam == "SDSS" else 9
            y = np.where(ok, smooth(np.where(ok, s["flux"], 0), nsm) / np.clip(smooth(ok.astype(float), nsm), 1e-3, None), np.nan)
            if not args.flam:
                y = to_fnu(s["wave"], y)
            ax.plot(s["wave"], y, color=COLOR[fam], lw=0.5, alpha=0.9, label=f"{s['release']} ({s['spectype']}, z={s['z']:.3f})")
            top = max(top, np.nanpercentile(y, 99.8))
            zs.append(s["z"])
        ax.plot(wx[good], fx[good], color="k", lw=1.6, label="Gaia XP")
        z = zs[0] if zs else r.z_if_Ha
        ax.set_xlim(3500, 10000)
        ax.set_ylim(min(0, np.nanmin(fx[good])), top * 1.12)
        for lab, lam in LINES:
            if 3500 < lam * (1 + z) < 10000:
                ax.axvline(lam * (1 + z), color="0.5", ls=":", lw=0.8)
                ax.text(lam * (1 + z) + 20, ax.get_ylim()[1] * 0.97, lab, color="0.35", fontsize=7, va="top")
        tag = f"  known LRD {r.known_lrd}" if isinstance(r.known_lrd, str) and r.known_lrd else ""
        bad = "" if abs(z - r.z_if_Ha) < 0.02 else "   ** Gaia line is not Ha **"
        ax.set_title(f"{sid}  G={r.phot_g_mean_mag:.2f}  BP-RP={r.bp_rp:.2f}  z(Gaia Ha)={r.z_if_Ha:.3f}{tag}{bad}",
                     fontsize=9, color="C3" if bad else "k")
        ax.set_xlabel("observed wavelength [A]", fontsize=8)
        ax.set_ylabel("f_lambda [1e-17 erg/s/cm2/A]" if args.flam else "f_nu [microJy]", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    out = os.path.join(PLOTS, name + ("_known_spectra_flam.png" if args.flam else "_known_spectra.png"))
    fig.savefig(out, dpi=100)
    print("wrote", out)


if __name__ == "__main__":
    main()
