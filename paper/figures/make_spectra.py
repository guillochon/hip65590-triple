"""Gaia RVS spectra near the two extremes of the third star's velocity, the three disentangled spectra, and the evidence for the smaller star
of the pair. Needs triple_spec_spectra.npz and triple_spec_scan.json."""
import json
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import style
from common_fig import RES, ROOT

style.apply(); fig, ax = plt.subplots(3, 1, figsize=(style.COLUMN, 1.3*style.COLUMN), constrained_layout=True)
z = zipfile.ZipFile(ROOT/"data"/"gaia"/"epoch_spectrum_rvs.zip"); rv = pd.read_csv(RES/"rv_third.csv").sort_values("rv")
for k, (r, c) in enumerate(((rv.iloc[0], "black"), (rv.iloc[-1], "0.5"))):
    n = [m for m in z.namelist() if m.endswith(f"-{int(r.tid)}.csv")][0]; s = pd.read_csv(z.open(n)); ax[0].plot(s.wavelength, s.flux - .25*k, color=c, lw=.6, label=f"JD {r.t:.1f}: ${r.rv:.0f}$ km s$^{{-1}}$")
d = np.load(RES/"triple_spec_spectra.npz"); m = slice(20, -20)
for k, (c, lab) in enumerate(((style.PALETTE[0], "larger star"), (style.PALETTE[2], "smaller star"), (style.PALETTE[1], "third star"))):
    y = d[f"star{k + 1}"][m]; ax[1].plot(d["x"][m], y - np.percentile(y, 97) + 1 - (0, .35, .6)[k], color=c, lw=.8, label=lab)
S = json.load(open(RES/"triple_spec_scan.json")); K = np.array(S["K"]); C = np.array(S["C"]); C = C - np.median(C, 1)[:, None]
ax[2].fill_between(K, C[9:].min(0), C[9:].max(0), color="0.8", lw=0, label="simulated, no lines"); ax[2].plot(K, C[1:9].mean(0), "--", color="0.45", lw=1, label="simulated, with lines")
ax[2].plot(K, C[0], "-o", color=style.PALETTE[2], ms=2.5, lw=1, label="data")
ax[1].set_ylim(-.85, 1.1); ax[2].set_xlim(-600, 600); ax[2].set_xlabel("Trial velocity amplitude $K_2$ (km s$^{-1}$)"); ax[2].set_ylabel(r"$-2\,\Delta \ln \mathcal{L}$")
for a in ax: a.legend(**style.LEGEND, loc="lower left")
ax[0].set_ylim(.2, 1.2); ax[0].text(.97, .06, "all three stars", transform=ax[0].transAxes, ha="right")
for lam in (849.80, 854.21, 866.21):          # Ca II triplet, air to vacuum, at the mean velocity of the two spectra
    x = lam*1.000275*(1 - 10/299792.458); ax[0].plot([x, x], [1.08, 1.13], color=style.PALETTE[1], lw=1.2)
ax[0].text(860.3, 1.1, "third star", color=style.PALETTE[1], ha="center", va="center")
ax[0].set_ylabel("Flux + offset"); ax[1].set_ylabel("Flux + offset"); ax[1].set_xlabel("Wavelength (nm)"); ax[0].tick_params(labelbottom=False); ax[0].set_xlim(845.5, 870.5); ax[1].set_xlim(845.5, 870.5)
style.save(fig, "spectra")
