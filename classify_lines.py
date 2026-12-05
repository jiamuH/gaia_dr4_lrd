"""Rough line classification of XP spectra: strongest line, its contrast, and
whether it can be Ha: observed beyond 6600 A and with far-blue (4300-4900 A) flux
still present.  A Lya line there would need z > 4.4, where that flux is absorbed.

    ./venv/bin/python classify_lines.py --name cone159_11_r18
"""
import argparse
import os

import numpy as np
import pandas as pd

from linefit import classify, measure_one
from paths import DATA

DR16Q = "/data2/SDSSDR16/DR16Q_v4.fits"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pilot70")
    name = ap.parse_args().name
    d = np.load(os.path.join(DATA, name + "_xp_sampled.npz"))
    cat = pd.read_csv(os.path.join(DATA, name + ".csv")).set_index("source_id").loc[d["source_id"]]
    w = d["wave_nm"] * 10.0
    f, e = d["flux"], d["flux_error"]
    rows = [measure_one(w, f[j]) for j in range(len(f))]
    out = pd.concat([cat.reset_index(), pd.DataFrame(rows)], axis=1)

    try:
        from astropy.coordinates import SkyCoord
        from astropy.io import fits
        import astropy.units as u
        q = fits.open(DR16Q, memmap=True)[1].data
        c = SkyCoord(out.ra.to_numpy() * u.deg, out.dec.to_numpy() * u.deg)
        i, sep, _ = c.match_to_catalog_sky(SkyCoord(q["RA"] * u.deg, q["DEC"] * u.deg))
        out["z_dr16q"] = np.where(sep.arcsec < 1.5, q["Z"][i], np.nan)
    except Exception as ex:  # catalogue only exists on the igm server
        print("DR16Q match skipped:", ex)
        out["z_dr16q"] = np.nan

    classify(out)
    strong = out.klass != "no_strong_line"
    path = os.path.join(DATA, name + "_lines.csv")
    out.to_csv(path, index=False)
    print(out.klass.value_counts().to_string())
    cols = ["source_id", "ra", "dec", "phot_g_mean_mag", "bp_rp", "line_wave", "peak_over_cont", "line_snr",
            "uv_over_red", "beta_opt", "z_if_Ha", "z_dr16q", "klass", "tier_red", "tier_strong"]
    pd.set_option("display.width", 250)
    print(out[strong].sort_values(["klass", "line_wave"])[cols].round(3).to_string(index=False))
    print("DR16Q matches among no_strong_line:", out[~strong].z_dr16q.round(2).dropna().tolist())
    print("wrote", path)


if __name__ == "__main__":
    main()
