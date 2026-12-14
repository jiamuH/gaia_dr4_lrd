"""Select point-like, zero-motion Gaia DR4 sources (the parent sample for the XP Ha search).

Cone:        ./venv/bin/python select_red_points.py --name pilot --ra 159 --dec 11 --radius 6
High-|b| sky: ./venv/bin/python select_red_points.py --name full --sky
RA window:    ./venv/bin/python select_red_points.py --name dec26 --sky --ra-min 345 --ra-max 180

The Gaia archive aborts anonymous queries after 60 s and truncates them at 2000 rows, so the
area is split into small cone tiles (split further when a tile is too dense).  Finished tiles
are cached in DATA/tiles_<name>/, so an interrupted run resumes where it stopped.

--bulk makes the same selection without the archive, from the bulk-download GaiaSource parquet
files (only the needed columns of the files that overlap the area are read over HTTP).  Use it
when the archive is down.  Finished files are cached in DATA/tiles_<name>/bulk/.
"""
import argparse
import csv
import io
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from paths import DATA

TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
ROW_LIMIT = 2000
MAX_SPLIT = 2   # tile radius 2.1 deg -> 0.54 deg
COLS = ("g.source_id, g.ra, g.dec, g.l, g.b, g.phot_g_mean_mag, g.phot_bp_mean_mag, g.phot_rp_mean_mag, g.bp_rp, "
        "(g.phot_bp_mean_flux+g.phot_rp_mean_flux)/g.phot_g_mean_flux AS bprp_over_g, "
        "g.pm, g.pmra_error, g.pmdec_error, g.parallax_over_error, g.ruwe, g.phot_variable_flag, "
        "g.phot_variable_best_class, g.classprob_dsc_combmod_quasar, g.classprob_dsc_combmod_galaxy, "
        "g.classprob_dsc_combmod_star")


def build_query(ra, dec, radius, gmax, bprp_min, ratio_max, star_max):
    return (f"SELECT {COLS} FROM gaiadr4.gaia_source g "
            f"WHERE 1=CONTAINS(POINT(g.ra,g.dec),CIRCLE({ra:.5f},{dec:.5f},{radius:.5f})) "
            f"AND g.phot_g_mean_mag<{gmax} "
            + (f"AND g.bp_rp>{bprp_min} " if bprp_min > -5 else "") +
            # astrometry consistent with an extragalactic source
            "AND g.pm<3*SQRT(g.pmra_error*g.pmra_error+g.pmdec_error*g.pmdec_error) "
            "AND g.parallax_over_error<3 "
            + (f"AND g.classprob_dsc_combmod_star<{star_max} " if star_max < 1 else "") +
            # point-like: BP+RP flux not in excess of G (extended galaxies have ratio > 4)
            f"AND (g.phot_bp_mean_flux+g.phot_rp_mean_flux)<{ratio_max}*g.phot_g_mean_flux")


def sep_deg(ra1, dec1, ra2, dec2):
    a1, d1, a2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    c = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(a1 - a2)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def gal_b(ra, dec):
    """Galactic latitude [deg] of an ICRS position."""
    a, d = math.radians(ra), math.radians(dec)
    ap, dp = math.radians(192.85948), math.radians(27.12825)   # north Galactic pole
    return math.degrees(math.asin(math.sin(d) * math.sin(dp) + math.cos(d) * math.cos(dp) * math.cos(a - ap)))


def grid(dec_lo, dec_hi, step):
    """Cone tiles (ra, dec, radius) on a dec-band grid covering dec_lo..dec_hi."""
    out = []
    n = int(math.ceil((dec_hi - dec_lo) / step))
    for i in range(n):
        dec = dec_lo + (i + 0.5) * step
        cosd = math.cos(math.radians(max(abs(dec) - step / 2, 0)))   # widest edge of the band
        m = max(1, int(math.ceil(360.0 * cosd / step)))
        dra = 360.0 / m
        r = 0.5 * math.hypot(step, dra * math.cos(math.radians(max(abs(dec) - step / 2, 0)))) * 1.02
        out += [((j + 0.5) * dra, dec, r) for j in range(m)]
    return out


def tiles_cone(ra0, dec0, radius, step):
    return [t for t in grid(max(dec0 - radius, -90), min(dec0 + radius, 90), step)
            if sep_deg(t[0], t[1], ra0, dec0) < radius + t[2]]


def in_ra(ra, ra_min, ra_max):
    """True if ra lies in [ra_min, ra_max], a range that may wrap through 0 (e.g. 345 -> 180)."""
    return ra_min <= ra <= ra_max if ra_min <= ra_max else (ra >= ra_min or ra <= ra_max)


def tiles_sky(dec_min, bmin, step, dec_max=90.0, ra_min=0.0, ra_max=360.0):
    keep = []
    for t in grid(max(dec_min - step, -90), min(dec_max + step, 90), step):
        # keep a tile if any point of it can be inside the region (centre test with margin)
        pad = t[2] / max(math.cos(math.radians(min(abs(t[1]) + t[2], 89.0))), 1e-3)
        ra_ok = (ra_min, ra_max) == (0.0, 360.0) or pad >= 180 or in_ra(t[0], (ra_min - pad) % 360, (ra_max + pad) % 360)
        if t[1] + t[2] > dec_min and t[1] - t[2] < dec_max and abs(gal_b(t[0], t[1])) + t[2] > bmin and ra_ok:
            keep.append(t)
    return keep


BULK = "https://cdn.gea.esac.esa.int/Gaia/gdr4/GaiaSource"
BULK_INDEX = os.path.join(DATA, "gaia_source_file_sizes.txt")
OUT_COLS = [c.split(" AS ")[-1].replace("g.", "").strip() for c in COLS.split(", ")]
HP_LEVEL = 6   # footprint resolution for choosing bulk files: nested HEALPix nside 64 (0.9 deg)


def footprint_pixels(inside, dec_lo, dec_hi):
    """Level-HP_LEVEL nested HEALPix pixels that contain a point of the selection area."""
    import numpy as np
    from astropy import units as u
    from astropy_healpix import HEALPix
    ra, dec = np.meshgrid(np.arange(0.05, 360, 0.1), np.arange(dec_lo + 0.05, dec_hi, 0.1))
    ok = inside(ra.ravel(), dec.ravel())
    hp = HEALPix(nside=2 ** HP_LEVEL, order="nested")
    return np.unique(hp.lonlat_to_healpix(ra.ravel()[ok] * u.deg, dec.ravel()[ok] * u.deg))


def region_range(region):
    """[lo, hi) level-HP_LEVEL pixel range of a bulk region name (base pixel 0-9AB, then base-4 digits)."""
    p, k = "0123456789AB".index(region[0]), len(region) - 1
    for c in region[1:]:
        p = p * 4 + int(c)
    if k <= HP_LEVEL:
        return p << (2 * (HP_LEVEL - k)), (p + 1) << (2 * (HP_LEVEL - k))
    return p >> (2 * (k - HP_LEVEL)), (p >> (2 * (k - HP_LEVEL))) + 1


def bulk_file(args, cache, f, pix, inside):
    """Selected rows of one bulk GaiaSource file (cached as csv)."""
    import fsspec
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    out = os.path.join(cache, os.path.basename(f).replace(".parquet", ".csv"))
    if os.path.exists(out):
        return pd.read_csv(out, dtype=str, keep_default_na=False)
    cols = [c for c in OUT_COLS if c != "bprp_over_g"] + ["phot_g_mean_flux", "phot_bp_mean_flux", "phot_rp_mean_flux"]
    sh = 35 + 2 * (12 - HP_LEVEL)   # source_id -> level-HP_LEVEL pixel
    err = ""
    for attempt in range(4):
        try:
            with fsspec.filesystem("https").open(f"{BULK}/{f}", block_size=2 ** 22, cache_type="readahead") as fh:
                pf = pq.ParquetFile(fh)
                md, k = pf.metadata, pf.schema_arrow.names.index("source_id")
                rgs = []
                for g in range(md.num_row_groups):   # skip row groups that lie outside the area
                    st = md.row_group(g).column(k).statistics
                    if st is None or not st.has_min_max or np.any((pix >= st.min >> sh) & (pix <= st.max >> sh)):
                        rgs.append(g)
                t = pf.read_row_groups(rgs, columns=cols).to_pandas() if rgs else pd.DataFrame(columns=cols)
            break
        except Exception as ex:   # network errors: retry
            err = repr(ex)
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"bulk file {f} failed: {err}")
    t["bprp_over_g"] = (t.phot_bp_mean_flux + t.phot_rp_mean_flux) / t.phot_g_mean_flux
    # the cuts of build_query (comparisons with a missing value are False, as in ADQL)
    keep = ((t.phot_g_mean_mag < args.gmax) & (t.pm < 3 * np.hypot(t.pmra_error, t.pmdec_error))
            & (t.parallax_over_error < 3) & (t.bprp_over_g < args.ratio_max))
    if args.bprp_min > -5:
        keep &= t.bp_rp > args.bprp_min
    if args.star_max < 1:
        keep &= t.classprob_dsc_combmod_star < args.star_max
    t = t[keep.to_numpy(bool)]
    t = t[inside(t.ra.to_numpy(float), t.dec.to_numpy(float))][OUT_COLS]
    t.to_csv(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)
    return pd.read_csv(out, dtype=str, keep_default_na=False)


def run_bulk(args, inside, dec_lo, dec_hi):
    import re
    import numpy as np
    import pandas as pd
    if not os.path.exists(BULK_INDEX):
        r = requests.get(f"{BULK}/_data_file_sizes.txt", timeout=60)
        r.raise_for_status()
        open(BULK_INDEX, "w").write(r.text)
    pix = footprint_pixels(inside, dec_lo, dec_hi)
    files = []
    for line in open(BULK_INDEX):
        m = re.search(r"region=([^/]+)/", line)
        if m:
            lo, hi = region_range(m.group(1))
            if np.any((pix >= lo) & (pix < hi)):
                files.append((line.split("\t")[0].lstrip("./"), int(line.split("\t")[1])))
    files = files[: args.max_tiles]
    files, size = [f for f, _ in files], sum(b for _, b in files)
    cache = os.path.join(DATA, f"tiles_{args.name}", "bulk")
    os.makedirs(cache, exist_ok=True)
    print(f"{len(files)} bulk files overlap the area ({size / 1e9:.1f} GB on the server; about a third is read)"
          f"  (cache: {cache})", flush=True)
    parts, n, t0 = [], 0, time.time()
    with ThreadPoolExecutor(args.threads) as ex:
        for i, t in enumerate(ex.map(lambda f: bulk_file(args, cache, f, pix, inside), files)):
            parts.append(t)
            n += len(t)
            if (i + 1) % 10 == 0 or i + 1 == len(files):
                print(f"[{i + 1}/{len(files)}] kept {n}  {time.time() - t0:.0f}s", flush=True)
    t = pd.concat(parts, ignore_index=True).drop_duplicates("source_id") if parts else pd.DataFrame()
    if not len(t):
        sys.exit("no sources selected")
    t = t.iloc[np.argsort(t.source_id.astype("int64").to_numpy())]
    out = os.path.join(DATA, args.name + ".csv")
    t.to_csv(out, index=False)
    print(f"wrote {len(t)} sources -> {out}")


def query(args, t):
    q = build_query(*t, args.gmax, args.bprp_min, args.ratio_max, args.star_max)
    err = ""
    for attempt in range(4):
        try:
            r = requests.post(TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}, timeout=90)
            if r.ok and r.text.startswith("source_id"):
                return list(csv.DictReader(io.StringIO(r.text)))
            err = r.text[-300:]
        except requests.RequestException as ex:
            err = repr(ex)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"tile {t} failed: {err}")


def run_tile(args, t, depth=0):
    """Rows of one tile; a tile that hits the row limit (or times out) is split into 7 smaller cones.
    A cone still over the limit after MAX_SPLIT splits (> ~2000 sources per deg2: a nearby galaxy
    such as M31/M33, or a cluster) is skipped and logged in DATA/tiles_<name>/skipped.txt."""
    try:
        rows = query(args, t)
    except RuntimeError:
        if depth >= MAX_SPLIT:
            raise
        rows = None
    if rows is not None and len(rows) < ROW_LIMIT:
        return rows
    if depth >= MAX_SPLIT:
        print(f"  crowded field skipped: ra={t[0]:.3f} dec={t[1]:.3f} radius={t[2]:.3f} deg", flush=True)
        with open(args.skiplog, "a") as fh:
            fh.write(f"{t[0]:.5f} {t[1]:.5f} {t[2]:.5f}\n")
        return []
    ra, dec, r = t
    sub = [(ra, dec, 0.5 * r)]
    for k in range(6):   # hexagon of half-radius cones: covers the parent cone
        ang = math.radians(60 * k)
        sub.append(((ra + 0.75 * r * math.sin(ang) / max(math.cos(math.radians(dec)), 1e-3)) % 360,
                    max(min(dec + 0.75 * r * math.cos(ang), 89.99), -89.99), 0.5 * r))
    out = {}
    for s in sub:
        for row in run_tile(args, s, depth + 1):
            out[row["source_id"]] = row
    return list(out.values())


def cached_tile(args, cache, k, t):
    f = os.path.join(cache, f"{k:05d}.csv")
    if os.path.exists(f):
        return list(csv.DictReader(open(f)))
    rows = run_tile(args, t)
    tmp = f + ".tmp"
    with open(tmp, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=OUT_COLS)
        wr.writeheader()
        wr.writerows(rows)
    os.replace(tmp, f)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="output basename, written to DATA/<name>.csv")
    ap.add_argument("--sky", action="store_true", help="whole sky with dec > --dec-min and |b| > --bmin")
    ap.add_argument("--dec-min", type=float, default=-30.0)
    ap.add_argument("--dec-max", type=float, default=90.0)
    ap.add_argument("--bmin", type=float, default=20.0)
    ap.add_argument("--ra-min", type=float, default=0.0, help="with --sky: RA range in deg, may wrap (345 -> 180)")
    ap.add_argument("--ra-max", type=float, default=360.0)
    ap.add_argument("--ra", type=float)
    ap.add_argument("--dec", type=float)
    ap.add_argument("--radius", type=float, help="deg")
    ap.add_argument("--gmax", type=float, default=20.0)
    ap.add_argument("--bprp-min", type=float, default=-99.0, help="BP-RP colour cut; default none")
    ap.add_argument("--ratio-max", type=float, default=2.0)
    ap.add_argument("--star-max", type=float, default=1.0,
                    help="max Gaia star probability; 1 = no cut (J1022+0841 has 0.89)")
    ap.add_argument("--step", type=float, default=3.0, help="tile size in deg")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--max-tiles", type=int, default=None, help="smoke test (with --bulk: number of files)")
    ap.add_argument("--bulk", action="store_true",
                    help="read the bulk-download GaiaSource files instead of querying the archive")
    args = ap.parse_args()

    if args.sky:
        tl = tiles_sky(args.dec_min, args.bmin, args.step, args.dec_max, args.ra_min, args.ra_max)
        inside = lambda r: (args.dec_min < float(r["dec"]) < args.dec_max and abs(float(r["b"])) > args.bmin  # noqa: E731
                            and in_ra(float(r["ra"]), args.ra_min, args.ra_max))
    else:
        if None in (args.ra, args.dec, args.radius):
            sys.exit("give --sky, or --ra --dec --radius")
        tl = tiles_cone(args.ra, args.dec, args.radius, args.step)
        inside = lambda r: sep_deg(float(r["ra"]), float(r["dec"]), args.ra, args.dec) <= args.radius  # noqa: E731
    if args.bulk:
        import numpy as np
        d2r = np.pi / 180
        if args.sky:
            def inside_np(ra, dec):
                sb = (np.sin(dec * d2r) * np.sin(27.12825 * d2r)
                      + np.cos(dec * d2r) * np.cos(27.12825 * d2r) * np.cos((ra - 192.85948) * d2r))
                ra_ok = ((ra >= args.ra_min) & (ra <= args.ra_max) if args.ra_min <= args.ra_max
                         else (ra >= args.ra_min) | (ra <= args.ra_max))
                return (dec > args.dec_min) & (dec < args.dec_max) & (np.abs(sb) > np.sin(args.bmin * d2r)) & ra_ok
            return run_bulk(args, inside_np, max(args.dec_min, -90), min(args.dec_max, 90))

        def inside_np(ra, dec):
            c = (np.sin(dec * d2r) * np.sin(args.dec * d2r)
                 + np.cos(dec * d2r) * np.cos(args.dec * d2r) * np.cos((ra - args.ra) * d2r))
            return c >= np.cos(args.radius * d2r)
        return run_bulk(args, inside_np, max(args.dec - args.radius, -90), min(args.dec + args.radius, 90))
    tl = tl[: args.max_tiles]
    cache = os.path.join(DATA, f"tiles_{args.name}")
    os.makedirs(cache, exist_ok=True)
    args.skiplog = os.path.join(cache, "skipped.txt")
    print(f"{len(tl)} tiles (cache: {cache})", flush=True)
    rows, t0 = {}, time.time()
    with ThreadPoolExecutor(args.threads) as ex:
        for i, res in enumerate(ex.map(lambda kt: cached_tile(args, cache, *kt), enumerate(tl))):
            for r in res:
                if inside(r):
                    rows[r["source_id"]] = r
            if (i + 1) % 20 == 0 or i + 1 == len(tl):
                print(f"[{i + 1}/{len(tl)}] kept {len(rows)}  {time.time() - t0:.0f}s", flush=True)
    if not rows:
        sys.exit("no sources selected")
    out = os.path.join(DATA, args.name + ".csv")
    srt = sorted(rows.values(), key=lambda r: int(r["source_id"]))
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(srt[0]))
        wr.writeheader()
        wr.writerows(srt)
    print(f"wrote {len(srt)} sources -> {out}")
    if os.path.exists(args.skiplog):
        sk = sorted(set(open(args.skiplog).read().split("\n")) - {""})
        area = sum(math.pi * float(x.split()[2]) ** 2 for x in sk)
        print(f"{len(sk)} crowded cones skipped (< {area:.1f} deg2 in total), listed in {args.skiplog}")


if __name__ == "__main__":
    main()
