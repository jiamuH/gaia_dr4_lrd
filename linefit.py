"""Line and continuum measurements on calibrated Gaia XP spectra (shared by the scripts).

Thresholds were set on three published local LRDs (Lin et al., arXiv:2507.10659) and one
113 deg2 pilot field, so they are deliberately loose.
"""
import warnings

import numpy as np

HA = 6563.0
MIN_CONTRAST, MIN_SNR = 2.0, 4.0     # strong line: peak/continuum and peak above continuum scatter
HA_MIN_WAVE, UV_MIN = 6600.0, 0.25   # Ha_like: line redward of 6600 A and far-blue flux present
BETA_RED, CONTRAST_RED, CONTRAST_STRONG = 0.5, 3.0, 6.0  # candidate tiers


def measure_one(w, f):
    """w [A], f [any linear f_lambda unit] -> dict of measurements for one spectrum."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)   # empty windows give NaN, which fails the cuts
        return _measure(w, f)


def _measure(w, f):
    win = (w > 5400) & (w < 9400)
    k = int(np.argmax(np.where(win, f, -np.inf)))
    lam = w[k]
    blue = (w > lam - 1500) & (w < lam - 400) & (w > 4200)
    red = (w > lam + 400) & (w < lam + 1500) & (w < 9800)
    cb, cr = np.median(f[blue]), np.median(f[red])
    cont = 0.5 * (max(cb, 0) + cr)
    scatter = np.std(np.r_[f[blue] - cb, f[red] - cr])  # includes XP ringing
    uv = (w > 4300) & (w < 4900)
    z = lam / HA - 1
    # line-free optical slope f_lambda ~ lambda^beta between rest 4150-4750 and 5300-6250 A
    wr = w / (1 + z)
    b1, b2 = (wr > 4150) & (wr < 4750) & (w > 4000), (wr > 5300) & (wr < 6250)
    beta = np.nan
    if b1.sum() > 3 and b2.sum() > 3:
        fb, fr = np.mean(f[b1]), np.mean(f[b2])
        if fb > 0 and fr > 0:
            beta = np.log(fr / fb) / np.log(np.mean(wr[b2]) / np.mean(wr[b1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(line_wave=lam, peak_over_cont=f[k] / cont, line_snr=(f[k] - cont) / scatter,
                    uv_over_red=f[uv].mean() / cr, blue_over_red=cb / cr, z_if_Ha=z, z_if_Lya=lam / 1216 - 1,
                    beta_opt=beta)


def classify(df):
    """Add klass and candidate-tier columns to a DataFrame of measure_one() results (in place)."""
    strong = (df.peak_over_cont > MIN_CONTRAST) & (df.line_snr > MIN_SNR)
    ha = strong & (df.line_wave > HA_MIN_WAVE) & (df.uv_over_red > UV_MIN)
    df["klass"] = np.where(~strong, "no_strong_line", np.where(ha, "Ha_like", "Lya_like"))
    df["tier_red"] = ha & (df.beta_opt > BETA_RED) & (df.peak_over_cont > CONTRAST_RED)                 # red optical continuum (J1025, J1022 type)
    df["tier_strong"] = ha & (df.peak_over_cont > CONTRAST_STRONG)  # very strong line, any slope (J1047 type)
    df["candidate"] = df.tier_red | df.tier_strong
    return df
