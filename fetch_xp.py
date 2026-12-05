"""Fetch Gaia DR4 mean BP/RP (XP continuous) spectra for a source list.

Reads only the needed row groups from the bulk-download parquet files via HTTP
range requests (the per-source data server was resetting connections on
2026-12-04).  Run with the project venv:

    ./venv/bin/python fetch_xp.py --name pilot70
"""
import argparse
import csv
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import fsspec
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from paths import DATA as HERE, PLOTS
BASE = "https://cdn.gea.esac.esa.int/Gaia/gdr4/Spectroscopy/XpContinuousMeanSpectrum"
INDEX = os.path.join(HERE, "xp_file_sizes.txt")


def region_of(source_id, regions):
    """Bulk files are partitioned by an adaptive nested-HEALPix tree: first
    character = base pixel (0-9, A, B), then base-4 digits."""
    hp = int(source_id) >> 35  # nested HEALPix level 12
    name = "0123456789AB"[hp >> 24]
    if name in regions:
        return name
    for k in range(11, -1, -1):
        name += str((hp >> (2 * k)) & 3)
        if name in regions:
            return name
    raise KeyError(f"no region for {source_id}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pilot70", help="reads DATA/<name>.csv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-files", type=int, default=None, help="stop after N files (smoke test)")
    args = ap.parse_args()
    args.list = os.path.join(HERE, args.name + ".csv")
    out = args.out or os.path.join(HERE, args.name + "_xp_continuous.parquet")

    files = {}
    for line in open(INDEX):
        m = re.search(r"region=([^/]+)/", line)
        if m:
            files.setdefault(m.group(1), []).append(line.split("\t")[0].lstrip("./"))

    want = {}
    for r in csv.DictReader(open(args.list)):
        sid = int(r["source_id"])
        want.setdefault(region_of(sid, files), set()).add(sid)
    n_want = sum(len(v) for v in want.values())
    todo = [(reg, f) for reg in want for f in files[reg]]
    if args.max_files:
        todo = todo[: args.max_files]
    print(f"{n_want} sources in regions {sorted(want)}; scanning {len(todo)} file footers", flush=True)

    fs = fsspec.filesystem("https")

    def one(job):
        reg, f = job
        ids = want[reg]
        with fs.open(f"{BASE}/{f}", block_size=2 ** 20, cache_type="readahead") as fh:
            pf = pq.ParquetFile(fh)
            md = pf.metadata
            col = pf.schema_arrow.names.index("source_id")
            rgs = []
            for g in range(md.num_row_groups):
                st = md.row_group(g).column(col).statistics
                if st is None or not st.has_min_max or any(st.min <= s <= st.max for s in ids):
                    rgs.append(g)
            if not rgs:
                return None
            t = pf.read_row_groups(rgs)
            return t.filter(pc.is_in(t["source_id"], value_set=pa.array(sorted(ids), pa.int64())))

    tables, found, t0 = [], set(), time.time()
    with ThreadPoolExecutor(args.threads) as ex:
        for i, t in enumerate(ex.map(one, todo)):
            if t is not None and t.num_rows:
                tables.append(t)
                found.update(t["source_id"].to_pylist())
            if t is not None or (i + 1) % 200 == 0 or i + 1 == len(todo):
                print(f"[{i + 1}/{len(todo)}] spectra {len(found)}/{n_want}  {time.time() - t0:.0f}s", flush=True)

    if not tables:
        sys.exit("no spectra found")
    tab = pa.concat_tables(tables)
    pq.write_table(tab, out)
    print(f"wrote {tab.num_rows} spectra -> {out}")
    missing = set().union(*want.values()) - found
    if missing:
        print(f"{len(missing)} sources have no XP spectrum in the scanned files: {sorted(missing)}")


if __name__ == "__main__":
    main()
