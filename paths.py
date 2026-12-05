"""Data location for this project (code lives in repos/, data in data/)."""
import os

DATA = os.environ.get("GAIA_DR4_LRD_DATA", "/data2/jhuang/data/gaia_dr4_lrd")
PLOTS = os.path.join(DATA, "plots")
os.makedirs(PLOTS, exist_ok=True)


def plot_stem(name):
    """Plot file prefix for a dataset: the run tag is dropped from candidate lists
    ("dec26_cand" -> "cand"), so plot names stay short.  Other names are unchanged."""
    return "cand" if name.endswith("_cand") else name
