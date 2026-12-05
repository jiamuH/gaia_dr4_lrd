"""Flag Ha_like sources that are already catalogued, without removing them.

    ./venv/bin/python flag_known.py --name pilot_g20_c10

Adds to DATA/<name>_lines.csv (Ha_like rows only):
  n_agn_cat     number of external AGN catalogues listing the source (gaiadr4.gaia_crf4_external_names)
  agn_cat_ids   their catalogue ids
  sdss_name     SDSS designation if any of those catalogues gives one
  known_lrd     name if it is one of the published local LRDs (Lin et al., arXiv:2507.10659)
  known         True if any of the above, or a DR16Q redshift, is set
"""
import argparse
import csv
import io
import os

import numpy as np
import pandas as pd
import requests

from paths import DATA

TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
KNOWN_LRD = {"J1025+1402": (156.37622, 14.03586), "J1047+0739": (161.98302, 7.66423),
             "J1022+0841": (155.53552, 8.69892)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    name = ap.parse_args().name
    path = os.path.join(DATA, name + "_lines.csv")
    t = pd.read_csv(path)
    for c in ("n_agn_cat", "agn_cat_ids", "sdss_name", "known_lrd", "known"):
        if c in t:
            del t[c]
    ha = t[t.klass == "Ha_like"]
    cats = {}
    ids = [str(int(s)) for s in ha.source_id]
    for k in range(0, len(ids), 200):
        q = ("SELECT source_id, catalogue_id, source_name_in_catalogue FROM gaiadr4.gaia_crf4_external_names "
             f"WHERE source_id IN ({','.join(ids[k:k + 200])})")
        r = requests.post(TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}, timeout=90)
        if not r.text.startswith("source_id"):
            raise RuntimeError(r.text[-400:])
        for row in csv.DictReader(io.StringIO(r.text)):
            cats.setdefault(int(row["source_id"]), []).append((int(row["catalogue_id"]), row["source_name_in_catalogue"]))
    t["n_agn_cat"] = [len(cats.get(int(s), [])) if k == "Ha_like" else np.nan for s, k in zip(t.source_id, t.klass)]
    t["agn_cat_ids"] = [" ".join(str(c) for c, _ in sorted(cats.get(int(s), []))) for s in t.source_id]
    t["sdss_name"] = [next((n for _, n in cats.get(int(s), []) if n.startswith("SDSS J")), "") for s in t.source_id]
    lrd = []
    for ra, dec in zip(t.ra, t.dec):
        hit = [n for n, (a, d) in KNOWN_LRD.items()
               if np.hypot((ra - a) * np.cos(np.radians(d)), dec - d) * 3600 < 1.5]
        lrd.append(hit[0] if hit else "")
    t["known_lrd"] = lrd
    t["known"] = (t.n_agn_cat.fillna(0) > 0) | t.z_dr16q.notna() | (t.known_lrd != "")
    t.to_csv(path, index=False)
    ha = t[t.klass == "Ha_like"].sort_values("line_wave")
    pd.set_option("display.width", 250)
    print(ha[["source_id", "ra", "dec", "phot_g_mean_mag", "bp_rp", "peak_over_cont", "z_if_Ha", "z_dr16q",
              "n_agn_cat", "sdss_name", "known_lrd", "known"]].round(3).to_string(index=False))
    print(f"Ha_like: {len(ha)}   known: {int(ha.known.sum())}   not in any catalogue: {int((~ha.known).sum())}")


if __name__ == "__main__":
    main()
