"""Full-sky step 2: read Gaia XP spectra for a selection from the bulk parquet files, one
bulk region at a time, calibrate them and measure the Ha line.  Resumable.

    ./venv/bin/python run_xp_regions.py --name full

Input : DATA/<name>.csv (from select_red_points.py)
Per region (DATA/<name>_regions/): <region>.csv with measurements of every source that has an
        XP spectrum, <region>.npz with the sampled spectra of the Ha_like sources.
At the end: DATA/<name>_lines.csv (all strong-line sources), DATA/<name>_cand_lines.csv and
        DATA/<name>_cand_xp_sampled.npz + DATA/<name>_cand.csv (candidate tiers only), so that
        get_photometry.py / plot_sed.py can be run with --name <name>_cand.
"""
import argparse
import glob
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import fsspec
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from gaiaxpy import calibrate

from fetch_xp import BASE, INDEX, region_of
from linefit import classify, measure_one
from paths import DATA

WAVE_NM = np.arange(336.0, 1021.0, 2.0)
FS = fsspec.filesystem("https")
FULL_COV = False


def read_file(f, ids, id_arr):
    """Rows of one bulk file that belong to the wanted ids (only matching row groups are downloaded)."""
    for attempt in range(4):
        try:
            with FS.open(f"{BASE}/{f}", block_size=2 ** 20, cache_type="readahead") as fh:
                pf = pq.ParquetFile(fh)
                md = pf.metadata
                col = pf.schema_arrow.names.index("source_id")
                rgs = []
                for g in range(md.num_row_groups):
                    st = md.row_group(g).column(col).statistics
                    if st is None or not st.has_min_max:
                        rgs.append(g)
                    else:   # ids is sorted: any wanted id inside [min, max]?
                        k = np.searchsorted(ids, st.min)
                        if k < len(ids) and ids[k] <= st.max:
                            rgs.append(g)
                if not rgs:
                    return None
                # the coefficient correlation matrices are 89% of each file and only affect the flux errors
                t = pf.read_row_groups(rgs, columns=[c for c in pf.schema_arrow.names if FULL_COV or "correlations" not in c])
                return t.filter(pc.is_in(t["source_id"], value_set=id_arr))
        except Exception as ex:  # network hiccup: retry
            err = ex
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{f}: {err!r}")


def process_region(reg, sel, files, outdir, threads, max_files=None):
    ids = np.sort(sel.source_id.to_numpy())
    id_arr = pa.array(ids, pa.int64())
    fl = files[reg][:max_files]
    with ThreadPoolExecutor(threads) as ex:
        tabs = [t for t in ex.map(lambda f: read_file(f, ids, id_arr), fl) if t is not None and t.num_rows]
    cols = ["source_id", "n_xp"]
    if not tabs:
        return pd.DataFrame(columns=cols), 0
    df = pa.concat_tables(tabs).to_pandas()
    df = df[df.bp_coefficients.notna() & df.rp_coefficients.notna()].reset_index(drop=True)   # need both BP and RP
    if not len(df):
        return pd.DataFrame(columns=cols), len(fl)
    if not FULL_COV:   # uncorrelated coefficients: fluxes identical, flux errors ~5% off
        for x in ("bp", "rp"):
            df[x + "_coefficient_correlations"] = [np.zeros(len(c) * (len(c) - 1) // 2, np.float32) for c in df[x + "_coefficients"]]
    del tabs
    spec, _ = calibrate(df, sampling=WAVE_NM, save_file=False)
    sid = spec["source_id"].to_numpy()
    flux = np.vstack(spec["flux"].to_numpy()).astype(np.float32)
    ferr = np.vstack(spec["flux_error"].to_numpy()).astype(np.float32)
    w = WAVE_NM * 10.0
    m = pd.DataFrame([measure_one(w, flux[j].astype(float)) for j in range(len(sid))])
    m.insert(0, "source_id", sid)
    classify(m)
    out = sel.merge(m, on="source_id", how="inner")
    ha = np.isin(sid, m.source_id[m.klass == "Ha_like"])
    np.savez(os.path.join(outdir, reg + ".npz"), source_id=sid[ha], wave_nm=WAVE_NM, flux=flux[ha], flux_error=ferr[ha])
    return out, len(fl)


def merge(name, outdir):
    parts = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(outdir, "*.csv")))]
    parts = [p for p in parts if len(p)]
    if not parts:
        print("nothing to merge")
        return
    t = pd.concat(parts, ignore_index=True)
    classify(t)   # re-apply the current thresholds (linefit.py) without re-reading spectra
    print(f"sources with an XP spectrum: {len(t)}")
    print(t.klass.value_counts().to_string())
    print(f"candidates: {int(t.candidate.sum())}  (red tier {int(t.tier_red.sum())}, strong-line tier {int(t.tier_strong.sum())})")
    t[t.klass != "no_strong_line"].to_csv(os.path.join(DATA, name + "_lines.csv"), index=False)
    c = t[t.candidate].sort_values("line_wave")
    old = os.path.join(DATA, name + "_cand_lines.csv")
    if os.path.exists(old):   # keep spectrum flags already looked up by get_photometry.py
        o = pd.read_csv(old)
        keep = [x for x in o.columns if x not in c.columns]
        if "known" in keep:
            c = c.merge(o[["source_id"] + keep], on="source_id", how="left")
    c.to_csv(old, index=False)
    c.to_csv(os.path.join(DATA, name + "_cand.csv"), index=False)
    want = set(c.source_id)
    sid, flux, ferr = [], [], []
    for f in sorted(glob.glob(os.path.join(outdir, "*.npz"))):
        d = np.load(f)
        k = np.isin(d["source_id"], list(want))
        sid.append(d["source_id"][k]); flux.append(d["flux"][k]); ferr.append(d["flux_error"][k])
    np.savez(os.path.join(DATA, name + "_cand_xp_sampled.npz"), source_id=np.concatenate(sid), wave_nm=WAVE_NM,
             flux=np.vstack(flux), flux_error=np.vstack(ferr))
    print(f"wrote {name}_lines.csv, {name}_cand_lines.csv, {name}_cand.csv, {name}_cand_xp_sampled.npz in {DATA}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--max-regions", type=int, default=None, help="smoke test")
    ap.add_argument("--max-files", type=int, default=None, help="smoke test: files per region")
    ap.add_argument("--full-covariance", action="store_true",
                    help="also download the coefficient correlations (9x more data; exact flux errors)")
    args = ap.parse_args()
    global FULL_COV
    FULL_COV = args.full_covariance
    smoke = args.max_regions is not None or args.max_files is not None
    outdir = os.path.join(DATA, args.name + ("_regions_smoke" if smoke else "_regions"))
    os.makedirs(outdir, exist_ok=True)
    if not args.merge_only:
        files, size = {}, {}
        for line in open(INDEX):
            m = re.search(r"region=([^/]+)/", line)
            if m:
                files.setdefault(m.group(1), []).append(line.split("\t")[0].lstrip("./"))
                size[m.group(1)] = size.get(m.group(1), 0) + int(line.split("\t")[1])
        sel = pd.read_csv(os.path.join(DATA, args.name + ".csv"))
        sel["region"] = [region_of(s, files) for s in sel.source_id]
        regs = sorted(sel.region.unique())[: args.max_regions]
        todo = [r for r in regs if not os.path.exists(os.path.join(outdir, r + ".csv"))]
        gb = sum(size[r] for r in todo) / 1e9
        print(f"{len(sel)} sources in {len(regs)} regions; {len(regs) - len(todo)} done, {len(todo)} to do "
              f"({sum(len(files[r]) for r in todo)} files, up to {gb * (1 if FULL_COV else 0.11):.0f} GB to read)", flush=True)
        t0, done_gb, failed = time.time(), 0.0, []
        for i, reg in enumerate(todo):
            s = sel[sel.region == reg].drop(columns="region")
            try:
                out, nf = process_region(reg, s, files, outdir, args.threads, args.max_files)
            except Exception as ex:
                failed.append(reg)
                print(f"[{i + 1}/{len(todo)}] region {reg} FAILED: {ex!r}", flush=True)
                continue
            tmp = os.path.join(outdir, reg + ".csv.tmp")
            out.to_csv(tmp, index=False)
            os.replace(tmp, os.path.join(outdir, reg + ".csv"))
            done_gb += size[reg] / 1e9
            el = time.time() - t0
            eta = el / done_gb * (gb - done_gb) / 3600 if done_gb else float("nan")
            nha = int((out.klass == "Ha_like").sum()) if len(out) else 0
            ncand = int(out.candidate.sum()) if len(out) else 0
            print(f"[{i + 1}/{len(todo)}] region {reg}: {len(s)} selected, {len(out)} with XP, {nha} Ha_like, {ncand} candidates"
                  f"  | {el / 60:.0f} min elapsed, ~{eta:.1f} h left", flush=True)
        if failed:
            print(f"{len(failed)} regions failed (rerun the same command to retry them): {failed}")
    merge(args.name + ("_smoke" if smoke else ""), outdir)


if __name__ == "__main__":
    main()
