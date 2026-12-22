"""Gaia astrometry. (a) Relative orbit of the third star about the pair on the sky, with the transits. (b) Displacement of
the photocenter along the orbit direction against the pair's flux: the slope is the variability-induced motion."""
import matplotlib.pyplot as plt
import numpy as np
import style
from common_fig import joint
import joint_fit as j  # noqa: E402, I001
from common import kepler

style.apply(); D = joint(); b = D["best"]; q = dict(zip(j.NAMES, b, strict=True)); _, _, al, _, ecc, om, a, frac = j.model(b[None]); ecc, om, a, frac = (float(v.squeeze()) for v in (ecc, om, a, frac))
ci, O, plx, beta = q["cosi"], q["Omega"], q["plx"], q["beta"]


def sky(t):
    E = kepler(2*np.pi*((t - j.TREF)/q["P3"] - q["phi"]), ecc); r = 1 - ecc*np.cos(E); u = 2*np.arctan2(np.sqrt(1 + ecc)*np.sin(E/2), np.sqrt(1 - ecc)*np.cos(E/2)) + om
    return a*plx*r*(np.sin(O)*np.cos(u) + np.cos(O)*np.sin(u)*ci), a*plx*r*(np.cos(O)*np.cos(u) - np.sin(O)*np.sin(u)*ci)      # pair relative to third star: east, north


fig, ax = plt.subplots(1, 2, figsize=(style.PAGE, .46*style.PAGE), constrained_layout=True, width_ratios=[1, 1.15])
T = np.linspace(0, q["P3"], 1500) + j.ta.min(); e, n = sky(T); f = beta
ax[0].plot(-e*(1 - frac), -n*(1 - frac), color=style.PALETTE[1], lw=1, label="third star"); ax[0].plot(e*frac, n*frac, color=style.PALETTE[0], lw=1, label="pair")
k = frac - beta/j.y; e, n = sky(j.ta); ax[0].scatter(k*e, k*n, c=j.y, s=9, cmap="viridis", lw=.3, edgecolor="k", zorder=5, label="photocenter at the transits"); ax[0].plot(0, 0, "+", color=style.INK, ms=5)
ax[0].set_aspect("equal"); ax[0].set_xlim(6.5, -14.5); ax[0].set_xlabel("East offset (mas)"); fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(j.y.min(), j.y.max()), "viridis"), ax=ax[0], label="$G$ flux relative to the mean"); ax[0].set_ylabel("North offset (mas)"); ax[0].legend(**style.LEGEND, loc="upper right")
# (b): residual after removing the constant-light photocenter, projected per transit, divided by the along-scan separation
res = j.parts(b[None])[3][0]; sep = -(e*j.sp + n*j.cp); vim = (beta/j.y - beta)*sep; ok = np.abs(sep) > 6; y = (vim + res)[ok]/sep[ok]; ey = np.hypot(j.ea, np.exp(q["ln_ja"]))[ok]/np.abs(sep[ok])
ax[1].errorbar(j.y[ok], y, ey, fmt="o", ms=2.8, lw=.7, color=style.PALETTE[0]); x = np.linspace(j.y.min() - .01, j.y.max() + .01, 50); ax[1].plot(x, beta/x - beta, color=style.INK, lw=1); ax[1].axhline(0, color=style.MUTED, lw=.6)
ax[1].set_xlabel("$G$ flux relative to the mean"); ax[1].set_ylabel("Shift of the photocenter toward\nthe third star / separation"); style.save(fig, "astrometry")
print("transits used in (b):", ok.sum(), "of", len(ok)); s = np.polyfit(j.y[ok], y, 1, w=1/ey); print("slope", s, "sigma of VIM:", np.sqrt((y**2/ey**2).sum() - ((y - (beta/j.y[ok] - beta))**2/ey**2).sum()))
