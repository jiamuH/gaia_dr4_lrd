"""Data location for this project (code lives in repos/, data in data/)."""
import os

DATA = os.environ.get("GAIA_DR4_LRD_DATA", "/data2/jhuang/data/gaia_dr4_lrd")
PLOTS = os.path.join(DATA, "plots")
os.makedirs(PLOTS, exist_ok=True)


def plot_stem(name):
    """Plot file prefix for a dataset.  Candidate lists get "cand" plus the run tag
    ("ra12_14_cand" -> "cand_ra12_14"); the December run keeps the bare "cand" its plots
    were first written with ("dec26_cand" -> "cand").  Other names are unchanged."""
    if not name.endswith("_cand"):
        return name
    tag = name[: -len("_cand")]
    return "cand" if tag == "dec26" else "cand_" + tag
