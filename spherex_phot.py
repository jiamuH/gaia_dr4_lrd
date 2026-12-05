"""SPHEREx 0.75-5 um spectrophotometry by forced PSF photometry on IRSA level-2 cutouts.

SPHEREx has no public source-spectrum table yet; each calibrated image samples a sky
position at one wavelength, so the spectrum is built from every image covering the source.

    ./venv/bin/python spherex_phot.py --name lin3 --source-id 3887237082699390080

Without --source-id it runs every Ha_like source of DATA/<name>_lines.csv.
Writes DATA/spherex/<source_id>.csv (one row per image) and PLOTS/<name>_spherex_<source_id>.png.
"""
import argparse
import csv
import io
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from astropy import log as astropy_log
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from scipy.ndimage import map_coordinates

from paths import DATA, PLOTS

TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
IRSA = "https://irsa.ipac.caltech.edu/"
CUT = "90arcsec"          # 15 x 15 pixels of 6.15"
SOURCE_BIT = 1 << 21      # FLAGS bit set on pixels belonging to catalogued sources: not a defect
R_FIT, R_BKG = 3, 4.5     # pixels: PSF-fit footprint half-width, inner radius of background region
OUT = os.path.join(DATA, "spherex")
os.makedirs(OUT, exist_ok=True)
warnings.simplefilter("ignore", FITSFixedWarning)
astropy_log.setLevel("ERROR")  # silence per-image SIP notices


def image_list(ra, dec):
    q = ("SELECT a.uri FROM spherex.plane p JOIN spherex.artifact a ON a.planeid = p.planeid "
         f"WHERE 1=CONTAINS(POINT('ICRS',{ra},{dec}), p.poly) AND a.producttype='science'")
    r = requests.post(TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}, timeout=120)
    rows = list(csv.DictReader(io.StringIO(r.text)))
    if not r.ok or (rows and "uri" not in rows[0]):
        raise RuntimeError(r.text[:500])
    return sorted(x["uri"] for x in rows if "/level2/" in x["uri"])


def measure(uri, ra, dec):
    """Forced PSF photometry on one cutout. Returns a dict, or None if the source is off the image."""
    for attempt in range(3):
        try:
            r = requests.get(IRSA + uri, params={"center": f"{ra},{dec}", "size": CUT}, timeout=90)
            if r.status_code == 200 and r.content[:6] == b"SIMPLE":
                break
            if r.status_code in (400, 404):      # position not on this detector image
                return None
        except requests.RequestException:
            pass
        time.sleep(2)
    else:
        return dict(uri=uri, status="download_failed")
    with fits.open(io.BytesIO(r.content)) as h:
        hd = h["IMAGE"].header
        img, var = h["IMAGE"].data.astype(float), h["VARIANCE"].data.astype(float)
        zodi, flg = h["ZODI"].data.astype(float), h["FLAGS"].data
        ny, nx = img.shape
        xs, ys = WCS(hd).all_world2pix([[ra, dec]], 0)[0]
        if not (R_FIT <= xs <= nx - 1 - R_FIT and R_FIT <= ys <= ny - 1 - R_FIT):
            return None
        wave, band = WCS(hd, fobj=h, key="W").all_pix2world([[xs, ys]], 0)[0]
        # ePSF of the detector zone containing the source (oversampled, centred on its middle sample)
        ep = h["EPSF"]
        ov = int(ep.header["OVSMPX"])
        xd, yd = xs + 1 - hd["CRPIX1A"], ys + 1 - hd["CRPIX2A"]       # 0-based detector pixels
        k = np.argmin((ep.data["XCENTER"] - xd) ** 2 + (ep.data["YCENTER"] - yd) ** 2)
        epsf = ep.data["EPSF"][k]
        c = (epsf.shape[0] - 1) / 2
        yy, xx = np.mgrid[0:ny, 0:nx]
        psf = map_coordinates(epsf, [c + ov * (yy - ys), c + ov * (xx - xs)], order=1, mode="constant", cval=0.0)
        fit = (np.abs(xx - xs) <= R_FIT + 0.5) & (np.abs(yy - ys) <= R_FIT + 0.5)
        psf = np.where(fit, psf, 0.0)
        psf /= psf.sum()
        bad = ~np.isfinite(img) | ~np.isfinite(var) | (var <= 0) | ((flg & ~SOURCE_BIT) != 0)
        rr = np.hypot(xx - xs, yy - ys)
        sky = (rr > R_BKG) & ~bad & (flg == 0)
        if sky.sum() < 20:
            return dict(uri=uri, status="no_background", wave_um=wave)
        d = img - zodi
        bkg = np.median(d[sky])
        bkg_rms = 1.4826 * np.median(np.abs(d[sky] - bkg))
        use = fit & ~bad
        core = psf > 0.5 * psf.max()
        if (core & bad).any() or psf[use].sum() < 0.7:
            return dict(uri=uri, status="core_flagged", wave_um=wave)
        wgt = psf[use] / var[use]
        norm = np.sum(psf[use] * wgt)
        omega = hd["OMEGA_MEDIAN"] * (np.pi / 180 / 3600) ** 2      # sr per pixel
        to_ujy = omega * 1e12                                        # MJy/sr per pixel -> microJy
        return dict(uri=uri, status="ok", wave_um=wave, band_um=band, mjd=hd["MJD-AVG"], detector=hd["DETECTOR"],
                    flux_ujy=np.sum((d[use] - bkg) * wgt) / norm * to_ujy, err_ujy=norm ** -0.5 * to_ujy,
                    bkg_mjysr=bkg, bkg_rms_mjysr=bkg_rms, psf_frac_used=psf[use].sum(), x_det=xd, y_det=yd)


def bin_spectrum(t, nbin=70):
    """Inverse-variance mean in log-wavelength bins, with 4-sigma clipping about the bin median."""
    edges = np.geomspace(0.74, 5.05, nbin + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        g = t[(t.wave_um >= lo) & (t.wave_um < hi)]
        if len(g) == 0:
            continue
        med = np.median(g.flux_ujy)
        g = g[np.abs(g.flux_ujy - med) < 4 * np.maximum(g.err_ujy, 1.4826 * np.median(np.abs(g.flux_ujy - med)) + 1e-9)]
        if len(g) == 0:
            continue
        w = 1 / g.err_ujy ** 2
        out.append(dict(wave_um=np.sum(g.wave_um * w) / w.sum(), flux_ujy=np.sum(g.flux_ujy * w) / w.sum(),
                        err_ujy=w.sum() ** -0.5, n=len(g)))
    return pd.DataFrame(out)


def ujy_to_flam(wave_um, f):
    """microJy -> 1e-17 erg/s/cm2/A."""
    return 2.998e-5 * f * 1e-6 / (wave_um * 1e4) ** 2 / 1e-17


def plot(name, sid, row, t, b):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(t.wave_um, ujy_to_flam(t.wave_um, t.flux_ujy), ".", ms=3, color="0.75", zorder=1, label=f"SPHEREx single images ({len(t)})")
    ax.errorbar(b.wave_um, ujy_to_flam(b.wave_um, b.flux_ujy), yerr=ujy_to_flam(b.wave_um, b.err_ujy), fmt="s", ms=4,
                color="C3", mec="k", mew=0.4, zorder=3, label="SPHEREx binned")
    pf = os.path.join(DATA, name + "_phot.csv")
    if os.path.exists(pf):
        p = pd.read_csv(pf)
        p = p[(p.source_id == sid) & ~p.upper_limit.astype(bool)]
        y = 2.998e-5 * 3631.0 * 10 ** (-0.4 * p.mag_ab) / (p.wave_um * 1e4) ** 2 / 1e-17
        ax.errorbar(p.wave_um, y, yerr=y * p.mag_err.fillna(0) / 1.0857, fmt="o", ms=7, color="C0", mec="k", zorder=4,
                    label="broad-band photometry")
    xf = os.path.join(DATA, name + "_xp_sampled.npz")
    if os.path.exists(xf):
        d = np.load(xf)
        j = np.where(d["source_id"] == sid)[0]
        if len(j):
            w = d["wave_nm"] / 1000.0
            g = (w > 0.40) & (w < 1.0)
            f = d["flux"][j[0]] * 1e19
            ax.plot(w[g], np.where(f[g] > 0, f[g], np.nan), color="k", lw=1, zorder=2, label="Gaia XP")
    z = row.z_if_Ha if row is not None else None
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.12, 30)
    pos = ujy_to_flam(b.wave_um, b.flux_ujy)
    pos = pos[pos > 0]
    ax.set_ylim(pos.min() / 8, max(pos.max() * 30, ax.get_ylim()[1]))
    if z is not None:
        for lab, lam in [("Ha", 0.6563), ("HeI", 1.0830), ("Pab", 1.2818), ("Paa", 1.8751), ("3.3 PAH", 3.29)]:
            ax.axvline(lam * (1 + z), color="0.6", ls=":", lw=0.8)
            ax.text(lam * (1 + z) * 1.01, ax.get_ylim()[1] * 0.7, lab, fontsize=7, color="0.4", rotation=90, va="top")
    ax.set_xticks([0.15, 0.3, 0.5, 1, 2, 3, 5, 10, 20])
    ax.set_xticklabels(["0.15", "0.3", "0.5", "1", "2", "3", "5", "10", "20"])
    ax.set_xlabel("observed wavelength [um]")
    ax.set_ylabel("f_lambda [1e-17 erg/s/cm2/A]")
    ax.set_title(f"Gaia DR4 {sid}" + (f"   z(Gaia Ha)={z:.3f}" if z is not None else ""), fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    out = os.path.join(PLOTS, f"{name}_spherex_{sid}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("wrote", out)


def run(name, sid, ra, dec, row, threads, max_images, make_plot=True):
    uris = image_list(ra, dec)[:max_images]
    print(f"{sid}: {len(uris)} SPHEREx images cover the position", flush=True)
    res, t0 = [], time.time()
    with ThreadPoolExecutor(threads) as ex:
        for i, m in enumerate(ex.map(lambda u: measure(u, ra, dec), uris)):
            if m is not None:
                res.append(m)
            if (i + 1) % 25 == 0 or i + 1 == len(uris):
                print(f"  [{i + 1}/{len(uris)}] measured {sum(x['status'] == 'ok' for x in res)}  {time.time() - t0:.0f}s", flush=True)
    t = pd.DataFrame(res)
    if max_images is None:
        t.to_csv(os.path.join(OUT, f"{sid}.csv"), index=False)
    print(t.status.value_counts().to_string())
    ok = t[t.status == "ok"].sort_values("wave_um")
    if len(ok) < 5:
        print("too few measurements to plot")
        return
    b = bin_spectrum(ok)
    print(f"binned: {len(b)} points, median S/N {np.median(b.flux_ujy / b.err_ujy):.1f}, "
          f"median flux {np.median(b.flux_ujy):.0f} microJy")
    if max_images is None and make_plot:
        plot(name, sid, row, ok, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--source-id", type=int, nargs="*", default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-images", type=int, default=None, help="smoke test: no files written")
    ap.add_argument("--no-spec", action="store_true", help="only sources without an existing spectrum (known == False)")
    ap.add_argument("--plot", action="store_true", help="also write one plot per source (plot_sed.py shows them anyway)")
    args = ap.parse_args()
    t = pd.read_csv(os.path.join(DATA, args.name + "_lines.csv"))
    t = t[t.source_id.isin(args.source_id)] if args.source_id else t[t.klass == "Ha_like"]
    if args.no_spec:
        t = t[t.known == False]  # noqa: E712
    todo = [r for _, r in t.iterrows() if args.max_images or not os.path.exists(os.path.join(OUT, f"{int(r.source_id)}.csv"))]
    print(f"{len(t)} sources, {len(t) - len(todo)} already done, {len(todo)} to do", flush=True)
    t0 = time.time()
    for k, r in enumerate(todo):
        try:
            run(args.name, int(r.source_id), float(r.ra), float(r.dec), r, args.threads, args.max_images, args.plot)
        except Exception as ex:   # archive hiccup: leave it for a rerun
            print(f"{int(r.source_id)} FAILED: {ex!r}", flush=True)
        el = time.time() - t0
        print(f"== {k + 1}/{len(todo)} sources, {el / 60:.0f} min elapsed, ~{el / (k + 1) * (len(todo) - k - 1) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
