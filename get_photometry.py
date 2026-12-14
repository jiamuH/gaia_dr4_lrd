"""Collect public photometry and existing-spectrum flags for the Ha_like sources,
then make the split SED plots (see plot_sed.py).

    ./venv/bin/python get_photometry.py --name pilot_g20_c10

Photometry: GALEX FUV/NUV, SDSS ugriz (PSF), 2MASS JHK, UKIDSS LAS YJHK, AllWISE W1-W4
(VizieR mirror at CfA), Legacy Survey DR10 griz + forced W1-W4 (NOIRLab Data Lab).
Spectrum flags ("known" = has a spectrum): SDSS DR18 SpecObjAll (SkyServer), DESI DR1 redshift
catalogue and LAMOST DR7 LRS (VizieR).  Sources are flagged, never removed.

Writes DATA/<name>_phot.csv (one row per source and band), adds has_sdss_spec /
has_desi_spec / has_lamost_spec / known_lrd / known to DATA/<name>_lines.csv, then
calls plot_sed.make_plots.
"""
import argparse
import csv
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from paths import DATA, PLOTS

VIZ = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
DL = "https://datalab.noirlab.edu/tap/sync"
SKY = "https://skyserver.sdss.org/dr18/SkyServerWS/SearchTools/SqlSearch"
R_MATCH = 2.0  # arcsec
KNOWN_LRD = {"J1025+1402": (156.37622, 14.03586), "J1047+0739": (161.98302, 7.66423),
             "J1022+0841": (155.53552, 8.69892)}

# band: (survey, wavelength [um], Vega->AB offset)
VIZ_TABLES = {
    "II/335/galex_ais": dict(pos=("RAJ2000", "DEJ2000"), bands={"FUVmag": ("GALEX", 0.1539, 0), "NUVmag": ("GALEX", 0.2316, 0)}),
    "V/154/sdss16": dict(pos=("RA_ICRS", "DE_ICRS"), bands={"upmag": ("SDSS", 0.3557, 0), "gpmag": ("SDSS", 0.4702, 0),
                         "rpmag": ("SDSS", 0.6176, 0), "ipmag": ("SDSS", 0.7490, 0), "zpmag": ("SDSS", 0.8947, 0)}),
    "II/246/out": dict(pos=("RAJ2000", "DEJ2000"), bands={"Jmag": ("2MASS", 1.235, 0.91), "Hmag": ("2MASS", 1.662, 1.39),
                       "Kmag": ("2MASS", 2.159, 1.85)}),
    "II/319/las9": dict(pos=("RAJ2000", "DEJ2000"), bands={"Ymag": ("UKIDSS", 1.031, 0.634), "Jmag1": ("UKIDSS", 1.248, 0.938),
                        "Hmag": ("UKIDSS", 1.631, 1.379), "Kmag": ("UKIDSS", 2.201, 1.900)}),
    "II/328/allwise": dict(pos=("RAJ2000", "DEJ2000"), bands={"W1mag": ("AllWISE", 3.368, 2.699), "W2mag": ("AllWISE", 4.618, 3.339),
                           "W3mag": ("AllWISE", 12.082, 5.174), "W4mag": ("AllWISE", 22.194, 6.620)}),
}
LS_BANDS = {"g": 0.4770, "r": 0.6371, "i": 0.7774, "z": 0.9157, "w1": 3.368, "w2": 4.618, "w3": 12.082, "w4": 22.194}


def sep_arcsec(ra1, dec1, ra2, dec2):
    return np.hypot((ra1 - ra2) * np.cos(np.radians(dec1)), dec1 - dec2) * 3600


def viz(table, ra, dec, cols, radius=R_MATCH):
    """Return rows (list of dict) from a VizieR table within radius arcsec."""
    p = {"-source": table, "-c": f"{ra:.6f} {dec:+.6f}", "-c.rs": str(radius), "-out.max": "20", "-out": ",".join(cols)}
    r = None
    for attempt in range(4):
        try:
            r = requests.get(VIZ, params=p, timeout=40)
            if r.ok and "#RESOURCE=" in r.text:   # a complete answer, with or without rows
                break
        except requests.RequestException:
            pass
        r = None   # an incomplete answer (server busy) must not count as "no match"
        time.sleep(2 * (attempt + 1))
    if r is None:
        return None
    lines = [x for x in r.text.splitlines() if x and not x.startswith("#")]
    if len(lines) < 4:
        return []
    head = lines[0].split("\t")
    return [dict(zip(head, [v.strip() for v in x.split("\t")])) for x in lines[3:]]


DL_DOWN = False   # set after the first Data Lab timeout so the remaining sources do not wait on it


def datalab(query):
    """Legacy Survey photometry only (optional): gives up for the whole run if Data Lab does not answer."""
    global DL_DOWN
    if DL_DOWN:
        return None
    for _ in range(2):
        try:
            r = requests.post(DL, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}, timeout=20)
            if r.ok and "," in r.text.splitlines()[0]:
                return list(csv.DictReader(io.StringIO(r.text)))
        except (requests.RequestException, IndexError):
            pass
    DL_DOWN = True
    print("Data Lab is not answering: Legacy Survey photometry skipped", flush=True)
    return None


def skyserver(ra, dec):
    """SDSS spectra (SpecObjAll, DR18) within R_MATCH of a position; None if the service fails."""
    cmd = ("SELECT s.ra, s.dec, s.class, s.z FROM dbo.fGetNearbySpecObjAllEq(%.6f,%.6f,%.4f) n "
           "JOIN SpecObjAll s ON s.specObjID=n.specObjID" % (ra, dec, R_MATCH / 60))
    for _ in range(3):
        try:
            r = requests.get(SKY, params={"cmd": cmd, "format": "csv"}, timeout=30)
            lines = [x for x in r.text.splitlines() if x and not x.startswith("#")]
            if r.ok and lines and lines[0].startswith("ra,"):
                return list(csv.DictReader(io.StringIO("\n".join(lines))))
            if r.ok and "No rows" in r.text:
                return []
        except requests.RequestException:
            pass
    return None


def box(ra, dec, racol="ra", deccol="dec", half=0.0008):
    dra = half / np.cos(np.radians(dec))
    return f"{racol} BETWEEN {ra - dra:.6f} AND {ra + dra:.6f} AND {deccol} BETWEEN {dec - half:.6f} AND {dec + half:.6f}"


def nearest(rows, ra, dec, racol, deccol):
    best, bs = None, R_MATCH
    for r in rows or []:
        try:
            s = sep_arcsec(ra, dec, float(r[racol]), float(r[deccol]))
        except ValueError:
            continue
        if s < bs:
            best, bs = r, s
    return best


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def one_source(src):
    sid, ra, dec = int(src.source_id), float(src.ra), float(src.dec)
    phot, flag, failed = [], {}, []
    for table, spec in VIZ_TABLES.items():
        cols = list(spec["pos"]) + [c for b in spec["bands"] for c in (b, "e_" + b)]
        rows = viz(table, ra, dec, cols)
        if rows is None:
            failed.append(table)
        r = nearest(rows, ra, dec, *spec["pos"])
        if r is None:
            continue
        for b, (survey, lam, off) in spec["bands"].items():
            m, e = fnum(r.get(b)), fnum(r.get("e_" + b))
            if np.isfinite(m) and m > 0:
                phot.append(dict(source_id=sid, survey=survey, band=b, wave_um=lam, mag_ab=m + off,
                                 mag_err=e, upper_limit=not np.isfinite(e)))
    # Legacy Survey DR10: fluxes in nanomaggies (AB zero point 22.5)
    fl = ", ".join(f"flux_{b}, flux_ivar_{b}" for b in LS_BANDS)
    rows = datalab(f"SELECT ra, dec, type, {fl} FROM ls_dr10.tractor WHERE {box(ra, dec)}")
    if rows is None:
        failed.append("ls_dr10")
    r = nearest(rows, ra, dec, "ra", "dec")
    if r is not None:
        flag["ls_type"] = r["type"]
        for b, lam in LS_BANDS.items():
            f, iv = fnum(r[f"flux_{b}"]), fnum(r[f"flux_ivar_{b}"])
            if not (np.isfinite(f) and iv > 0):
                continue
            sig = iv ** -0.5
            det = f > 3 * sig
            m = 22.5 - 2.5 * np.log10(f if det else 3 * sig)
            phot.append(dict(source_id=sid, survey="LS-DR10", band=b, wave_um=lam, mag_ab=m,
                             mag_err=1.0857 * sig / f if det else np.nan, upper_limit=not det))
    # existing spectra
    rows = skyserver(ra, dec)
    if rows is None:
        failed.append("sdss_spec")
    r = nearest(rows, ra, dec, "ra", "dec")
    flag.update(has_sdss_spec=r is not None, sdss_class=r["class"] if r else "", sdss_z=fnum(r["z"]) if r else np.nan)
    rows = viz("V/161/zcatdr1", ra, dec, ["RAICRS", "DEICRS", "z", "OType"])
    if rows is None:
        failed.append("desi_spec")
    r = nearest(rows, ra, dec, "RAICRS", "DEICRS")
    flag.update(has_desi_spec=r is not None, desi_spectype=r.get("OType", "") if r else "", desi_z=fnum(r["z"]) if r else np.nan)
    rows = viz("V/156/dr7lrs", ra, dec, ["RAJ2000", "DEJ2000", "Class", "z"], radius=3.0)
    if rows is None:
        failed.append("lamost")
    r = nearest(rows, ra, dec, "RAJ2000", "DEJ2000")
    flag.update(has_lamost_spec=r is not None, lamost_class=r.get("Class", "") if r else "")
    hit = [n for n, (a, d) in KNOWN_LRD.items() if sep_arcsec(ra, dec, a, d) < R_MATCH]
    flag["known_lrd"] = hit[0] if hit else ""
    flag["known"] = bool(flag["has_sdss_spec"] or flag["has_desi_spec"] or flag["has_lamost_spec"] or hit)
    flag["lookup_failed"] = " ".join(failed)
    return sid, phot, flag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-sources", type=int, default=None, help="smoke test")
    ap.add_argument("--no-plots", action="store_true", help="only write photometry and flags")
    args = ap.parse_args()
    path = os.path.join(DATA, args.name + "_lines.csv")
    t = pd.read_csv(path)
    ha = t[t.klass == "Ha_like"].sort_values("line_wave")[: args.max_sources]
    phot, flags = [], {}
    with ThreadPoolExecutor(args.threads) as ex:
        for i, (sid, p, f) in enumerate(ex.map(one_source, [r for _, r in ha.iterrows()])):
            phot += p
            flags[sid] = f
            print(f"[{i + 1}/{len(ha)}] {sid}  bands {len(p)}  known {f['known']}  {f['lookup_failed']}", flush=True)
    phot = pd.DataFrame(phot)
    fl = pd.DataFrame.from_dict(flags, orient="index")
    if args.max_sources is None:
        phot.to_csv(os.path.join(DATA, args.name + "_phot.csv"), index=False)
        for c in list(fl.columns) + ["n_agn_cat", "agn_cat_ids", "sdss_name"]:
            if c in t:
                del t[c]
        t = t.merge(fl, left_on="source_id", right_index=True, how="left")
        t.to_csv(path, index=False)
    ha = ha[[c for c in ha.columns if c not in fl.columns]].merge(fl, left_on="source_id", right_index=True)
    pd.set_option("display.width", 250)
    print(ha[["source_id", "phot_g_mean_mag", "bp_rp", "peak_over_cont", "z_if_Ha", "has_sdss_spec", "sdss_class",
              "sdss_z", "has_desi_spec", "desi_z", "has_lamost_spec", "known_lrd", "known"]].round(3).to_string(index=False))
    print(f"Ha_like {len(ha)}: with a spectrum or published {int(ha.known.sum())}, without {int((~ha.known).sum())}")
    if args.max_sources is None and not args.no_plots:
        from plot_sed import make_plots
        make_plots(args.name)


if __name__ == "__main__":
    main()
