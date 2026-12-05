"""SED plots (photometry + Gaia XP spectrum) of the Ha_like sources, split in two figures:

  PLOTS/<name>_sed_new.png    sources with NO existing spectrum (the candidates to check)
  PLOTS/<name>_sed_known.png  sources that already have an SDSS/DESI/LAMOST spectrum or are
                              published LRDs, with the SDSS/DESI spectrum overplotted

Run get_photometry.py first.  f_lambda by default, --fnu for f_nu.

    ./venv/bin/python plot_sed.py --name pilot_g20_c10
"""
import argparse
import glob
import os
import pickle
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paths import DATA, PLOTS, plot_stem
from spherex_phot import bin_spectrum, ujy_to_flam

SURVEY_COLOR = {"GALEX": "C4", "SDSS": "C0", "LS-DR10": "C2", "2MASS": "C1", "UKIDSS": "C5", "AllWISE": "C3"}
SPEC_COLOR = {"SDSS": "tab:cyan", "DESI": "gold"}


CUT_ARCSEC, CUT_PIX = 30.0, 160
CUT_LAYERS = (("ls-dr10", "LS DR10"), ("ps1", "PS1"))


def cutout(sid, ra, dec):
    """Colour image (Legacy Survey DR10, else Pan-STARRS) from the Legacy viewer, cached in DATA/cutouts/."""
    import requests
    os.makedirs(os.path.join(DATA, "cutouts"), exist_ok=True)
    for layer, label in CUT_LAYERS:
        f = os.path.join(DATA, "cutouts", f"{sid}_{layer}.jpg")
        if not os.path.exists(f):
            try:
                r = requests.get("https://www.legacysurvey.org/viewer/cutout.jpg", timeout=30,
                                 params=dict(ra=ra, dec=dec, layer=layer, pixscale=CUT_ARCSEC / CUT_PIX, size=CUT_PIX))
                r.raise_for_status()
            except requests.RequestException as ex:
                print(f"cutout {sid} {layer} failed: {ex!r}")
                continue
            open(f, "wb").write(r.content)
        img = plt.imread(f)
        if img.std() > 2:   # outside the footprint the viewer returns a blank image
            return img, label
    return None, None


def flam17_to_fnu(wave_um, flam17):
    """f_lambda [1e-17 erg/s/cm2/A] -> f_nu [microJy]."""
    return flam17 * (wave_um * 1e4) ** 2 * 3.336e-7


def mag_to_fnu(mag_ab):
    return 3631e6 * 10 ** (-0.4 * mag_ab)


def rebin(w, f, ivar, n):
    """Median-rebin by n pixels, ignoring masked pixels."""
    m = len(w) // n * n
    f = np.where(ivar[:m] > 0, f[:m], np.nan).reshape(-1, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # fully masked bins
        return w[:m].reshape(-1, n).mean(axis=1), np.nanmedian(f, axis=1)


def load_ext_spectra(name, t):
    """SDSS/DESI spectra for the known sources, cached in DATA/<name>_extspec.pkl."""
    cache = os.path.join(DATA, name + "_extspec.pkl")
    spectra = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
    todo = [r for _, r in t.iterrows() if int(r.source_id) not in spectra]
    if todo:
        from sparcl.client import SparclClient
        from plot_with_spectra import fetch
        client = SparclClient()
        for r in todo:
            spectra[int(r.source_id)] = fetch(client, r.ra, r.dec)
            print("fetched spectra for", int(r.source_id), list(spectra[int(r.source_id)]), flush=True)
        pickle.dump(spectra, open(cache, "wb"))
    return spectra


def draw(name, t, phot, d, spectra, flam, out, ncol, cutouts=False):
    if not len(t):
        print("nothing to plot for", out)
        return
    w = d["wave_nm"] / 1000.0
    good = (w > 0.40) & (w < 1.0)
    conv = (lambda wl, f: f) if flam else flam17_to_fnu
    nrow = int(np.ceil(len(t) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(6.4 * ncol, 4.0 * nrow), squeeze=False)
    for ax in axs.ravel()[len(t):]:
        ax.axis("off")
    nbox = []
    for ax, (_, r) in zip(axs.ravel(), t.iterrows()):
        sid = int(r.source_id)
        j = int(np.where(d["source_id"] == sid)[0][0])
        ys = []
        for fam, s in (spectra or {}).get(sid, {}).items():
            ws, fs = rebin(s["wave"] / 1e4, s["flux"], s["ivar"], 9 if fam == "SDSS" else 17)
            y = conv(ws, fs)
            ax.plot(ws, np.where(y > 0, y, np.nan), color=SPEC_COLOR[fam], lw=0.7, zorder=1,
                    label=f"{s['release']} spec ({s['spectype']}, z={s['z']:.3f})")
        fx = conv(w, d["flux"][j] * 1e19)
        ax.plot(w[good], np.where(fx[good] > 0, fx[good], np.nan), color="k", lw=1.1, zorder=2, label="Gaia XP")
        ys.append(np.nanmedian(fx[good]))
        sx = os.path.join(DATA, "spherex", f"{sid}.csv")
        if os.path.exists(sx):   # SPHEREx forced photometry (spherex_phot.py), binned
            m = pd.read_csv(sx)
            m = m[m.status == "ok"]
            b = bin_spectrum(m) if len(m) >= 5 else []
            if len(b):
                b = b[b.flux_ujy > 2 * b.err_ujy]
                yb, eb = ujy_to_flam(b.wave_um, b.flux_ujy), ujy_to_flam(b.wave_um, b.err_ujy)
                if not flam:
                    yb, eb = b.flux_ujy, b.err_ujy
                ax.errorbar(b.wave_um, yb, yerr=eb, fmt="s", ms=3, color="darkorange", mec="k", mew=0.3, elinewidth=0.6,
                            zorder=3, label=f"SPHEREx ({len(m)} images)")
                ys += list(yb)
        p = phot[phot.source_id == sid]
        for survey, g in p.groupby("survey"):
            m, lam = g.mag_ab.to_numpy(), g.wave_um.to_numpy()
            y = mag_to_fnu(m) if not flam else 2.998e-5 * 3631.0 * 10 ** (-0.4 * m) / (lam * 1e4) ** 2 / 1e-17
            ul = g.upper_limit.to_numpy(bool)
            yerr = y * np.nan_to_num(g.mag_err.to_numpy(), nan=0.0) / 1.0857
            c = SURVEY_COLOR[survey]
            ax.errorbar(lam[~ul], y[~ul], yerr=yerr[~ul], fmt="o", ms=6, color=c, mec="k", mew=0.5, label=survey, zorder=4)
            ax.plot(lam[ul], y[ul], "v", ms=7, mfc="none", color=c, zorder=4)
            ys += list(y)
        ys = np.array(ys)
        ys = ys[np.isfinite(ys) & (ys > 0)]
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.12, 30)
        ax.set_ylim(ys.min() / 3, max(ys.max(), np.nanmax(fx[good])) * 2.5)
        # expected line positions at the Gaia H-alpha redshift
        for lab, lam0, col in (("H$\\alpha$", 0.6563, "crimson"), ("H$\\beta$", 0.4861, "royalblue")):
            lo = lam0 * (1 + r.z_if_Ha)
            ax.axvline(lo, color=col, ls="--", lw=0.9, alpha=0.8, zorder=0)
            ax.text(lo, 0.985, lab, color=col, fontsize=8, ha="center", va="top", transform=ax.get_xaxis_transform(),
                    bbox=dict(fc="w", ec="none", pad=0.5, alpha=0.8))
        ax.set_xticks([0.15, 0.3, 0.5, 1, 2, 5, 10, 20])
        ax.set_xticklabels(["0.15", "0.3", "0.5", "1", "2", "5", "10", "20"], fontsize=8)
        have = [s for s, k in (("SDSS", "has_sdss_spec"), ("DESI", "has_desi_spec"), ("LAMOST", "has_lamost_spec")) if r[k] == True]  # noqa: E712
        lrd = f"   known LRD {r.known_lrd}" if isinstance(r.known_lrd, str) and r.known_lrd else ""
        buv = beta_uv(r.z_if_Ha, p, w, d["flux"][j] * 1e19)
        is_v = r.beta_opt > BETA_OPT_MIN   # red frame: red optical continuum (UV slope is shown but not required)
        if is_v:
            for sp in ax.spines.values():
                sp.set_edgecolor("red")
                sp.set_linewidth(3)
        ax.set_title((f"#{int(r['rank'])}  " if "rank" in t.columns else "") + f"{sid}  G={r.phot_g_mean_mag:.2f}  z(Gaia Ha)={r.z_if_Ha:.3f}  Ha/cont={r.peak_over_cont:.1f}\n"
                     f"$\\beta_{{opt}}$={r.beta_opt:.2f}  $\\beta_{{UV}}$={'n/a' if np.isnan(buv) else f'{buv:.2f}'}   "
                     f"spectrum: {'+'.join(have) if have else 'none'}{lrd}", fontsize=9, color="red" if is_v else "k")
        nbox.append(is_v)
        if cutouts:
            img, layer = cutout(sid, r.ra, r.dec)
            if img is not None:
                ia = ax.inset_axes([0.73, 0.60, 0.26, 0.39])
                ia.imshow(img)
                ia.plot([0.5], [0.5], "+", color="lime", ms=14, mew=0.8, transform=ia.transAxes, alpha=0.6)
                ia.set_xticks([])
                ia.set_yticks([])
                ia.text(0.03, 0.04, f"{layer}  {CUT_ARCSEC:.0f}\"", color="w", fontsize=7, transform=ia.transAxes)
        ax.set_xlabel("observed wavelength [um]", fontsize=9)
        ax.set_ylabel("f_lambda [1e-17 erg/s/cm2/A]" if flam else "f_nu [microJy]", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=6.5, ncol=2, loc="lower left" if flam else "upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"wrote {out}  ({len(t)} sources, {sum(nbox)} with red optical colour)")


PER_PAGE, NCOL = 15, 3
BETA_OPT_MIN, BETA_UV_MAX = 0.0, -0.37   # V-shaped "LRD colour" (Kocevski et al. 2024 slopes)


def beta_uv(z, p, w_um, flux):
    """UV slope f_lambda ~ lambda^beta from everything blueward of the Balmer limit (rest < 3645 A):
    detected photometry bands plus the Gaia XP flux between 4000 A and the redshifted limit.
    NaN when fewer than two points or too short a wavelength baseline."""
    lim = 0.3645 * (1 + z)
    q = p[~p.upper_limit.astype(bool) & (p.wave_um < lim) & (p.wave_um / (1 + z) > 0.12)]
    lam = list(q.wave_um)
    f = list(2.998e-5 * 3631.0 * 10 ** (-0.4 * q.mag_ab) / (q.wave_um * 1e4) ** 2 / 1e-17)
    xp = (w_um > 0.40) & (w_um < lim)
    if xp.sum() >= 10 and np.median(flux[xp]) > 0:
        lam.append(float(np.mean(w_um[xp])))
        f.append(float(np.median(flux[xp])))
    lam, f = np.array(lam), np.array(f)
    if len(lam) < 2 or lam.max() / lam.min() < 1.25:
        return np.nan
    return float(np.polyfit(np.log(lam), np.log(f), 1)[0])


def draw_pages(name, t, phot, d, spectra, flam, stem):
    """draw() in pages of PER_PAGE sources: <stem>.png, or <stem>_p1.png, _p2.png ... when more than one."""
    n = int(np.ceil(len(t) / PER_PAGE))
    for f in glob.glob(stem + "_p*.png") + glob.glob(stem + ".png"):   # drop pages of an earlier, longer list
        os.remove(f)
    cuts = [(p * PER_PAGE, (p + 1) * PER_PAGE) for p in range(max(n, 1))]
    if n > 1 and len(t) - cuts[-1][0] <= NCOL:   # a last page of one row or less joins the page before
        cuts = cuts[:-2] + [(cuts[-2][0], len(t))]
    for p, (lo, hi) in enumerate(cuts):
        out = f"{stem}.png" if len(cuts) == 1 else f"{stem}_p{p + 1}.png"
        draw(name, t.iloc[lo:hi], phot, d, spectra, flam, out, ncol=NCOL)

def make_plots(name, flam=True, which="both", gmax=None):
    t = pd.read_csv(os.path.join(DATA, name + "_lines.csv"))
    t = t[t.klass == "Ha_like"].sort_values("phot_g_mean_mag")   # brightest first
    if gmax is not None:   # gallery only: the candidate files are not changed
        t = t[t.phot_g_mean_mag <= gmax]
    phot = pd.read_csv(os.path.join(DATA, name + "_phot.csv"))
    d = np.load(os.path.join(DATA, name + "_xp_sampled.npz"))
    known = t.known == True  # noqa: E712
    sfx = "" if flam else "_fnu"
    if which in ("both", "new"):
        draw_pages(name, t[~known], phot, d, None, flam, os.path.join(PLOTS, f"{plot_stem(name)}_sed_new{sfx}"))
    if which in ("both", "known"):
        draw_pages(name, t[known], phot, d, load_ext_spectra(name, t[known]), flam, os.path.join(PLOTS, f"{plot_stem(name)}_sed_known{sfx}"))


def make_priority(name, flam=True):
    """Gallery of the ranked target list DATA/<name>_priority.csv (columns rank, source_id)."""
    pr = pd.read_csv(os.path.join(DATA, name + "_priority.csv"))[["rank", "source_id"]]
    t = pr.merge(pd.read_csv(os.path.join(DATA, name + "_lines.csv")), on="source_id").sort_values("rank")
    phot = pd.read_csv(os.path.join(DATA, name + "_phot.csv"))
    d = np.load(os.path.join(DATA, name + "_xp_sampled.npz"))
    draw(name, t, phot, d, None, flam, os.path.join(PLOTS, f"{plot_stem(name)}_sed_priority.png"), ncol=NCOL, cutouts=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--fnu", action="store_true", help="plot f_nu instead of f_lambda")
    ap.add_argument("--which", default="both", choices=["both", "new", "known"],
                    help="new = no spectrum taken; known = with SDSS/DESI spectra overplotted")
    ap.add_argument("--gmax", type=float, default=None, help="only plot sources with G <= this")
    ap.add_argument("--priority", action="store_true", help="one gallery of DATA/<name>_priority.csv, in rank order")
    a = ap.parse_args()
    if a.priority:
        make_priority(a.name, not a.fnu)
    else:
        make_plots(a.name, not a.fnu, a.which, a.gmax)
