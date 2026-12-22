"""TESS light curves of the inner pair with the contact models. Needs data/results/lc_contact_s{91,46}_sp1.npz."""
import matplotlib.pyplot as plt
import numpy as np
import style
from common_fig import RES

style.apply(); fig, ax = plt.subplots(2, 1, figsize=(style.COLUMN, .95*style.COLUMN), sharex=True, height_ratios=[3, 1], constrained_layout=True)
for s, off, c in ((91, 0, style.PALETTE[0]), (46, -.08, style.PALETTE[1])):
    d = np.load(RES/f"lc_contact_s{s}_sp1.npz"); x, y, m = d["xb"], d["yb"], d["model"]; a = (y*m).sum()/(m*m).sum(); o = np.argsort(np.r_[x - 1, x]); X = np.r_[x - 1, x][o]
    ax[0].plot(X, (np.r_[y, y][o])/a + off, "o", ms=2, color=c, label=f"sector {s}"); ax[0].plot(X, np.r_[m, m][o] + off, color=style.INK, lw=.8)
    ax[1].plot(X, np.r_[y/a - m, y/a - m][o]*1e3, "o", ms=2, color=c)
ax[0].legend(**style.LEGEND, loc="upper right"); ax[1].axhline(0, color=style.MUTED, lw=.6); ax[0].set_ylabel("Relative flux"); ax[1].set_ylabel("Residual ($10^{-3}$)")
ax[1].set_xlabel("Phase of the inner pair"); ax[1].set_xlim(-.25, .85); style.save(fig, "lightcurve")
