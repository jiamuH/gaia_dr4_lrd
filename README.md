# gaia_dr4_lrd

Search for low-redshift "little red dot" (LRD) candidates in Gaia DR4 BP/RP (XP) spectra,
aimed at sources that SDSS, DESI and LAMOST have no spectrum of, for follow-up spectroscopy.

The idea: Gaia DR4 has a low-resolution 330-1050 nm spectrum for nearly every source down to
G ~ 20. A compact source with zero proper motion, a strong emission line that can only be
H-alpha, and a red optical continuum is a candidate. The H-alpha search window limits the
redshift to z < 0.43.

## Selection

1. **Parent sample** (`select_red_points.py`, Gaia archive TAP): G < 20, proper motion < 3 sigma,
   parallax/error < 3, (BP+RP flux) < 2 x G flux (compact), |b| > 20 deg, Dec > -30 deg.
   No colour or star-probability cut.
2. **H-alpha-like line** (`run_xp_regions.py`, `linefit.py`): strongest peak at 5400-9400 A with
   peak/continuum > 2, line S/N > 4, observed beyond 6600 A, and blue flux still present
   (4300-4900 A over red continuum > 0.25, which rules out Ly-alpha).
3. **Candidate tiers**
   - red: optical slope beta_opt > 0.5 (f_lambda ~ lambda^beta, rest 4150-6250 A) and peak/continuum > 3
   - strong-line: peak/continuum > 6
4. **Flags, not cuts** (`get_photometry.py`): sources with an SDSS, DESI or LAMOST spectrum, or
   published as local LRDs (Lin et al., arXiv:2507.10659), are marked `known` and kept.

## Setup

Python 3 with numpy, pandas, pyarrow, astropy, matplotlib, requests, GaiaXPy and sparclclient:

    python3 -m venv venv
    ./venv/bin/pip install numpy pandas pyarrow astropy matplotlib requests GaiaXPy sparclclient

Data and plots are written outside the repository, to the directory in the environment
variable `GAIA_DR4_LRD_DATA` (see `paths.py` for the default). Plots go to `plots/` inside it.

## Running

Each run has a name, used as the file prefix. Every step is resumable.

| Step | Command | Output |
|---|---|---|
| 1. parent sample | `./venv/bin/python select_red_points.py --name full --sky` | `<name>.csv` |
| 2. XP spectra, line fit, tiers | `./venv/bin/python run_xp_regions.py --name full` | `<name>_lines.csv`, `<name>_cand_lines.csv`, `<name>_cand_xp_sampled.npz` |
| 3. photometry and spectrum flags | `./venv/bin/python get_photometry.py --name full_cand` | `<name>_cand_phot.csv`, `known` flags, SED galleries |
| 4. SPHEREx (optional, slow) | `./venv/bin/python spherex_phot.py --name full_cand --no-spec` | `spherex/<source_id>.csv` |
| 5. plots | `./venv/bin/python plot_sed.py --name full_cand --gmax 19.5` and `./venv/bin/python plot_sky.py --name full_cand` | `plots/cand_full_sed_nospec_p*.png`, `cand_full_sed_known_p*.png`, `cand_full_sky.png` |

Step 1 also takes a cone (`--ra --dec --radius`) or an RA window (`--sky --ra-min 345 --ra-max 180`).
Step 2 reads the Gaia bulk parquet files over HTTP and skips the coefficient correlation columns
(89% of the volume; they only affect the flux errors). Steps 1, 2 and 4 take from tens of minutes
to hours.

If the Gaia archive is down, add `--bulk` to step 1: the same selection is then made from the
bulk-download GaiaSource files (crowded fields are not skipped in this mode).

Candidate plots are named `cand_<run>_...`; the December run `dec26` keeps the bare `cand_...`.

More `plot_sed.py` galleries (all with `--name <name>_cand`):

| Option | Gallery |
|---|---|
| `--ra-hours H0 H1` | all candidates in an RA range; `--which nospec` only those without a spectrum, `--uv` only those with a GALEX detection, `--red-only` only beta_opt > 0, `--cutouts` adds image cutouts, `--no-zoom` skips the zoomed copy |
| `--also <other>_cand` | combine a second run with `--name` (with `--ra-hours` or `--list`) |
| `--all` | every source of the run, with spectra and cutouts |
| `--list TAG` | the sources in `<name>_cand_TAG.csv` (column `source_id`) |

Optional hand-made lists next to the tables: `<name>_cand_observed.csv` (`source_id, obs_name, z_spec`;
targets already observed, drawn in their own gallery and left out of the no-spectrum ones) and
`<name>_cand_exclude.csv` (`source_id, reason`; left out of every gallery, kept in the tables).

`plot_sed.py --name <name>_cand --priority` draws one gallery, with image cutouts, of a ranked
target list `<name>_cand_priority.csv` (columns `rank`, `source_id`).

## Files

| File | Purpose |
|---|---|
| `select_red_points.py` | parent sample from the Gaia archive, tiled cone queries |
| `run_xp_regions.py` | bulk XP spectra -> calibrated spectra -> line measurements -> candidates |
| `linefit.py` | line/continuum measurements and tier thresholds |
| `get_photometry.py` | GALEX, SDSS, Legacy Survey, 2MASS, UKIDSS, AllWISE photometry; spectrum flags |
| `spherex_phot.py` | SPHEREx 0.75-5 um forced photometry on IRSA cutouts |
| `plot_sed.py` | SED galleries (XP spectrum, photometry, SPHEREx, existing spectra) |
| `plot_sky.py` | sky map of candidates and searched area |
| `paths.py` | data and plot locations |
| `fetch_xp.py`, `calibrate_xp.py`, `classify_lines.py`, `flag_known.py`, `plot_xp.py`, `plot_ha_candidates.py`, `plot_with_spectra.py`, `sdss_lrd_check.py` | earlier small-field pilot scripts |

## Caveats

- Redshifts come from the XP H-alpha peak only and are approximate.
- The Gaia compactness cut is loose: a bright nucleus in a visible host galaxy can pass.
- Crowded fields (M31, M33) exceed the archive row limit and are skipped; they are listed in
  `tiles_<name>/skipped.txt`.
- SPHEREx pixels are 6 arcsec, so faint sources can be contaminated by neighbours.
