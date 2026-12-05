"""Convert XP continuous coefficients to calibrated sampled spectra with GaiaXPy."""
import argparse
import os
import numpy as np
import pandas as pd
from gaiaxpy import calibrate

from paths import DATA as HERE, PLOTS
ap = argparse.ArgumentParser()
ap.add_argument("--name", default="pilot70")
NAME = ap.parse_args().name
src = os.path.join(HERE, NAME + "_xp_continuous.parquet")
df = pd.read_parquet(src)
print(df.shape)
wl = np.arange(336.0, 1021.0, 2.0)  # nm
spec, sampling = calibrate(df, sampling=wl, save_file=False)
print(spec.columns.tolist(), len(spec))
out = os.path.join(HERE, NAME + "_xp_sampled.npz")
np.savez(out, source_id=spec["source_id"].to_numpy(), wave_nm=np.asarray(sampling),
         flux=np.vstack(spec["flux"].to_numpy()), flux_error=np.vstack(spec["flux_error"].to_numpy()))
print("wrote", out, "units W m^-2 nm^-1")
